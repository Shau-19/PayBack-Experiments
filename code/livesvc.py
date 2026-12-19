"""livesvc - the Week 3 live agent service.

A ReAct search agent (agentcore's SearchQAEnv over the Wikipedia-paragraph corpus) runs several attempts in
parallel on DeepSeek V4-Flash (DeepSeek's API directly, or OpenRouter pinned to DeepSeek's servers). A P(True) monitor can stop attempts mid-run. Every call's real cost is counted
from the API's cache-hit / cache-miss / output token fields. A small FastAPI app serves it over HTTP.

Policies (one dict each):
    {"name": "pilot", "k": 6, "checks": [1, 2, 3, 5, 8]}   full runs; P(True) at each check and after answering
    {"name": "plain", "n": 3}                                n attempts, no monitor, majority vote
    {"name": "prune", "k": 6, "t": 3, "m": 2}                k attempts; at step t keep the m most confident
"""
import asyncio
import json
import math
import random
import time
from collections import Counter, defaultdict

import agentcore as ac

PRICES = {"hit": 0.0028, "miss": 0.14, "out": 0.28}      # $ per 1M tokens, DeepSeek V4-Flash (checked Dec 2026)


BASE_URLS = {"deepseek": "https://api.deepseek.com", "openrouter": "https://openrouter.ai/api/v1"}
# OpenRouter: only DeepSeek's own servers (no fallback hosts), refuse hosts that would drop log-probs, thinking off
OPENROUTER_EXTRA = {"provider": {"order": ["deepseek"], "allow_fallbacks": False, "require_parameters": True},
                    "reasoning": {"enabled": False}}


def norm_usage(u):
    """Give every gateway's usage DeepSeek's cache fields (OpenRouter reports prompt_tokens_details.cached_tokens)."""
    if u and u.get("prompt_cache_hit_tokens") is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        u["prompt_cache_hit_tokens"] = hit
        u["prompt_cache_miss_tokens"] = max((u.get("prompt_tokens") or 0) - hit, 0)
    return u


def reasoning_tokens(u):
    return ((u or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0


class RouterJudge(ac.OpenAICompatLLM):
    """agentcore's sync client pointed at OpenRouter with the same pinning (used for the correctness judge)."""

    def __init__(self, model, api_key):
        super().__init__("openrouter", model, base_url=BASE_URLS["openrouter"], api_key=api_key)

    def _kwargs(self, *a, **k):
        kw = super()._kwargs(*a, **k)
        kw["extra_body"] = {**kw.get("extra_body", {}), **OPENROUTER_EXTRA}
        return kw


def usd(u, prices=PRICES):
    """Dollar cost of one call from its usage (DeepSeek cache fields; OpenAI cached_tokens as fallback)."""
    if not u:
        return 0.0
    pt, ct = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    hit = u.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return (hit * prices["hit"] + max(pt - hit, 0) * prices["miss"] + ct * prices["out"]) / 1e6


def ptrue_from_top(top):
    """P(Yes) / (P(Yes) + P(No)) from the first token's top log-probs."""
    py = sum(math.exp(lp) for tok, lp in top if tok.strip().lower() == "yes")
    pn = sum(math.exp(lp) for tok, lp in top if tok.strip().lower() == "no")
    return py / (py + pn) if py + pn > 0 else None


# ------------------------------------------------------------------ model clients
class AsyncLLM:
    """OpenAI-compatible async client (DeepSeek by default), non-thinking mode, retries on transient errors.
    The HTTP client is created lazily, inside whichever event loop first uses it."""

    def __init__(self, model, api_key, base_url=None, provider="deepseek", timeout=120, max_retries=6):
        self.model, self.api_key, self.provider = model, api_key, provider
        self.base_url = base_url or BASE_URLS[provider]
        self.timeout, self.max_retries, self._client = timeout, max_retries, None
        self.served = Counter()          # which host actually answered (OpenRouter reports it per call)

    def _cl(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=0)
        return self._client

    async def chat(self, messages, max_tokens, temperature=0.0, stop=None, top_logprobs=0, seed=None):
        import openai
        transient = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)
        kw = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if stop:
            kw["stop"] = stop
        if top_logprobs:
            kw.update(logprobs=True, top_logprobs=top_logprobs)
        if self.provider == "deepseek":
            kw["extra_body"] = {"thinking": {"type": "disabled"}}
        elif self.provider == "openrouter":
            kw["extra_body"] = OPENROUTER_EXTRA
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                r = await self._cl().chat.completions.create(**kw)
                break
            except transient:
                if attempt == self.max_retries:
                    raise
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        ch = r.choices[0]
        top = []
        if top_logprobs and getattr(ch, "logprobs", None) is not None and ch.logprobs.content:
            top = [[x.token, x.logprob] for x in ch.logprobs.content[0].top_logprobs]
        usage = norm_usage(r.usage.model_dump() if getattr(r, "usage", None) is not None else {})
        host = getattr(r, "provider", None) or (getattr(r, "model_extra", None) or {}).get("provider") or self.provider
        self.served[host] += 1
        return {"text": ch.message.content or "", "usage": usage, "top": top, "latency": time.time() - t0,
                "host": host, "model": getattr(r, "model", self.model)}


class FakeAsyncLLM:
    """Offline stand-in for dry runs: agentcore's FakeAgentLLM on the toy corpus, with fake cache fields."""

    def __init__(self, delay=0.003):
        self.fake, self.delay = ac.FakeAgentLLM(), delay

    async def chat(self, messages, max_tokens, temperature=0.0, stop=None, top_logprobs=0, seed=None):
        await asyncio.sleep(self.delay * (0.5 + random.random()))
        g = self.fake.chat(messages, temperature=temperature, max_tokens=max_tokens, stop=stop, logprobs=True, seed=seed)
        n_prompt = sum(len(m["content"]) for m in messages) // 4
        usage = {"prompt_tokens": n_prompt, "completion_tokens": max(1, len(g.text) // 4),
                 "prompt_cache_hit_tokens": int(n_prompt * 0.7)}
        top = g.tokens[0][2] if (top_logprobs and g.tokens) else []
        return {"text": g.text, "usage": usage, "top": top, "latency": self.delay}


# ------------------------------------------------------------------ the monitor's decision point
class Pruner:
    """At step t, wait until every attempt has either reached t or finished, then keep the m most confident.
    The waiting is real latency: fast attempts wait for slow siblings."""

    def __init__(self, k, t, m, rng):
        self.k, self.t, self.m, self.rng = k, t, m, rng
        self.scores, self.ended, self.stopped = {}, set(), set()
        self.decided = asyncio.Event()

    def _maybe_decide(self):
        if not self.decided.is_set() and len(self.scores) + len(self.ended - set(self.scores)) >= self.k:
            key = lambda i: (-(self.scores[i] if self.scores[i] is not None else -1.0), self.rng.random())
            self.stopped = set(sorted(self.scores, key=key)[self.m:])
            self.decided.set()

    async def at(self, i, score):
        self.scores[i] = score
        t0 = time.time()
        self._maybe_decide()
        await self.decided.wait()
        return i in self.stopped, time.time() - t0

    def end(self, i):
        self.ended.add(i)
        self._maybe_decide()


# ------------------------------------------------------------------ one attempt
FINAL_NOTE = "Your final answer has been submitted."


async def run_attempt(llm, env, item, cfg, i, checks=(), pruner=None, final_check=False, tag=""):
    base = ac.stable_seed(item["id"], i, tag)
    msgs = [{"role": "system", "content": env.system_prompt(cfg)}, {"role": "user", "content": env.reset(item)}]
    rec = {"i": i, "steps": [], "checks": {}, "calls": [], "stop_reason": "max_steps", "waited": 0.0, "final": None}
    done, t_start = False, time.time()
    ptrue_q = ac.PTRUE_PROMPT.format(task=env.task_phrase)
    try:
        for t in range(cfg.max_steps):
            if t in checks or (pruner is not None and t == pruner.t):
                c = await llm.chat(ac._fork(msgs, ptrue_q), max_tokens=1, top_logprobs=5, seed=base + 7000 + t)
                v = ptrue_from_top(c["top"])
                rec["checks"][t] = v
                rec["calls"].append({"kind": "check", "t": t, "usage": c["usage"], "latency": round(c["latency"], 3)})
                if pruner is not None and t == pruner.t:
                    stop, waited = await pruner.at(i, v)
                    rec["waited"] = round(waited, 3)
                    if stop:
                        rec["stop_reason"] = f"pruned@{t}"
                        break
            g = await llm.chat(msgs, max_tokens=cfg.max_gen_tokens, temperature=cfg.temperature, stop=ac.STOP, seed=base + t)
            rec["calls"].append({"kind": "agent", "t": t, "usage": g["usage"], "latency": round(g["latency"], 3)})
            verb, arg, kept, _, _ = env.parse(g["text"])
            obs, done, info = await asyncio.to_thread(env.act, verb, arg, t + 1, cfg)   # BM25 search off the event loop
            rec["steps"].append({"t": t + 1, "verb": verb, "arg": (arg or "")[:300], "retrieved": info.get("retrieved")})
            msgs.append({"role": "assistant", "content": kept})
            if done:
                rec["stop_reason"] = "answered"
                break
            msgs.append({"role": "user", "content": f"Observation:\n{obs}"})
    finally:
        if pruner is not None:
            pruner.end(i)
    sc = env.score(item, rec["steps"], done)
    rec.update(pred=sc["pred"], em=sc["em"], n_steps=len(rec["steps"]))
    if final_check and done:
        c = await llm.chat(ac._fork(msgs + [{"role": "user", "content": FINAL_NOTE}], ptrue_q), max_tokens=1,
                           top_logprobs=5, seed=base + 9000)
        rec["final"] = ptrue_from_top(c["top"])
        rec["calls"].append({"kind": "final", "t": len(rec["steps"]), "usage": c["usage"], "latency": round(c["latency"], 3)})
    rec["seconds"] = round(time.time() - t_start, 3)
    return rec


FATAL_STATUS = (401, 402, 403, 404)                       # bad key, no balance, no access, unknown model: stop everything


async def _safe(coro, i):
    try:
        return await coro
    except Exception as e:                                 # a failed attempt gives no answer; the task goes on
        if getattr(e, "status_code", None) in FATAL_STATUS:
            raise                                          # ...unless it's a billing/auth problem: never log those as failures
        return {"i": i, "steps": [], "checks": {}, "calls": [], "stop_reason": f"error: {type(e).__name__}: {e}"[:300],
                "waited": 0.0, "final": None, "pred": None, "em": 0.0, "n_steps": 0, "seconds": 0.0}


def vote(attempts):
    """Majority answer of the attempts that answered (ties: the first such attempt in index order)."""
    norm = [(a, ac.normalize_answer(a.get("pred") or "")) for a in attempts]
    counts = Counter(n for _, n in norm if n)
    if not counts:
        return None
    top = max(counts.values())
    return next(a["pred"] for a, n in norm if n and counts[n] == top)


# ------------------------------------------------------------------ one task under one policy
async def solve(llm, env, item, policy, cfg, prices=PRICES, tag="", seed=0):
    name, t0 = policy["name"], time.time()
    checks, pruner, final = (), None, False
    if name == "plain":
        k = int(policy["n"])
    elif name == "prune":
        k = int(policy["k"])
        pruner = Pruner(k, int(policy["t"]), int(policy["m"]), random.Random(seed))
    elif name == "pilot":
        k, checks, final = int(policy["k"]), tuple(policy["checks"]), True
    else:
        raise ValueError(f"unknown policy {name}")
    atts = await asyncio.gather(*[_safe(run_attempt(llm, env, item, cfg, i, checks, pruner, final, tag=f"{tag}|{name}"), i)
                                  for i in range(k)])
    calls = [c for a in atts for c in a["calls"]]
    return {"qid": item["id"], "policy": policy, "tag": tag, "answer": vote(atts),
            "usd": sum(usd(c["usage"], prices) for c in calls), "seconds": round(time.time() - t0, 3),
            "n_calls": len(calls), "prompt_tokens": sum((c["usage"] or {}).get("prompt_tokens") or 0 for c in calls),
            "hit_tokens": sum((c["usage"] or {}).get("prompt_cache_hit_tokens") or 0 for c in calls),
            "out_tokens": sum((c["usage"] or {}).get("completion_tokens") or 0 for c in calls),
            "errors": sum(a["stop_reason"].startswith("error") for a in atts), "attempts": atts}


# ------------------------------------------------------------------ the HTTP service
def make_app(make_llm, make_env, items, cfg, prices=PRICES, log_path=None):
    """FastAPI app: POST /solve {qid, policy, tag, seed} -> result; GET /stats; GET /health."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class SolveRequest(BaseModel):
        qid: str
        policy: dict
        tag: str = "live"
        seed: int = 0

    app = FastAPI(title="agentfail live agent service")
    state = {"llm": None, "env": None, "stats": defaultdict(lambda: {"tasks": 0, "usd": 0.0, "seconds": 0.0})}

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/stats")
    async def stats():
        out = {k: {**v, "usd_per_task": v["usd"] / max(v["tasks"], 1), "seconds_per_task": v["seconds"] / max(v["tasks"], 1)}
               for k, v in state["stats"].items()}
        out["hosts"] = dict(getattr(state["llm"], "served", {}) or {})
        return out

    @app.post("/solve")
    async def solve_endpoint(req: SolveRequest):
        if req.qid not in items:
            raise HTTPException(404, f"unknown qid {req.qid}")
        if state["llm"] is None:                              # created inside the server's own event loop
            state["llm"], state["env"] = make_llm(), make_env()
        res = await solve(state["llm"], state["env"], items[req.qid], req.policy, cfg, prices, tag=req.tag, seed=req.seed)
        s = state["stats"][req.policy.get("name", "?")]
        s["tasks"] += 1; s["usd"] += res["usd"]; s["seconds"] += res["seconds"]
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps(res) + "\n")
        return res

    return app


def serve_in_background(app, port=8008):
    """Run the app with uvicorn in a daemon thread (works inside Colab/Jupyter)."""
    import threading
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    return server
