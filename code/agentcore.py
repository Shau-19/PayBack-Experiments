"""agentcore.py - Stage 0 harness for the early-failure-prediction study.

One ReAct-style search agent that runs unchanged on three backends
(local vLLM, DeepSeek API, OpenAI API - all through the OpenAI client),
over a fixed BM25-indexed Wikipedia-paragraph corpus.

It logs, per run, everything the later stages need:
  * the full message history (so any prefix can be replayed in HF for hidden states)
  * per-step generated tokens with log-probs and top-k alternatives
  * char/token spans of thought, action verb and action argument (tool-call tokens)
  * forked verbal confidence at fixed checkpoints (the agent never sees the question)
  * retrieval results, usage/cost, stop reason, EM / F1 / cover-EM
Path-switch detection and all signal features are computed post hoc, so detectors
can be changed later without re-running anything.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import string
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Scoring (standard HotpotQA / SQuAD normalisation)
# --------------------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_score(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1_score(pred: str, golds: list[str]) -> float:
    def f1(p, g):
        pt, gt = normalize_answer(p).split(), normalize_answer(g).split()
        if pt in (["yes"], ["no"]) or gt in (["yes"], ["no"]):
            return float(pt == gt)
        common = collections.Counter(pt) & collections.Counter(gt)
        same = sum(common.values())
        if same == 0:
            return 0.0
        prec, rec = same / len(pt), same / len(gt)
        return 2 * prec * rec / (prec + rec)
    return max((f1(pred, g) for g in golds), default=0.0)


def cover_em_score(pred: str, golds: list[str]) -> float:
    p = f" {normalize_answer(pred)} "
    return float(any(f" {normalize_answer(g)} " in p for g in golds if normalize_answer(g)))


# --------------------------------------------------------------------------------------
# Data: HotpotQA rows -> corpus + task items
# --------------------------------------------------------------------------------------

def _add_doc(docs, seen, title, text):
    text = " ".join((text or "").split())
    if not text:
        return
    key = hashlib.md5(f"{title}||{text}".encode()).hexdigest()
    if key not in seen:
        seen.add(key)
        docs.append({"title": title, "text": text})


def corpus_from_hotpot(rows, docs=None, seen=None):
    """Add every unique context paragraph of HotpotQA rows to the corpus."""
    docs = [] if docs is None else docs
    seen = set() if seen is None else seen
    for r in rows:
        ctx = r["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            _add_doc(docs, seen, title, "".join(sents))
    return docs, seen


def corpus_from_musique(rows, docs=None, seen=None):
    """Add every unique paragraph (gold and distractor) of MuSiQue rows to the corpus."""
    docs = [] if docs is None else docs
    seen = set() if seen is None else seen
    for r in rows:
        for p in r["paragraphs"]:
            _add_doc(docs, seen, p["title"], p["paragraph_text"])
    return docs, seen


def items_from_musique(rows, answerable_only=True):
    out = []
    for r in rows:
        if answerable_only and not r.get("answerable", True):
            continue
        hops = int(re.match(r"(\d)hop", r["id"]).group(1))
        out.append({
            "id": r["id"], "question": r["question"],
            "answers": [r["answer"]] + list(r.get("answer_aliases") or []),
            "type": f"{hops}hop", "level": "", "hops": hops,
            "gold_titles": sorted({p["title"] for p in r["paragraphs"] if p.get("is_supporting")}),
        })
    return out


def items_from_hotpot(rows):
    return [{
        "id": r["id"],
        "question": r["question"],
        "answers": [r["answer"]],
        "type": r.get("type", ""),
        "level": r.get("level", ""),
        "gold_titles": sorted(set(r["supporting_facts"]["title"])),
    } for r in rows]


def sample_items(items, n, seed=0, key="type"):
    """Stratified sample (proportional per `key`), deterministic."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for it in items:
        groups[it.get(key, "")].append(it)
    for g in groups.values():
        rng.shuffle(g)
    total = sum(len(g) for g in groups.values())
    out = []
    for k in sorted(groups):
        out += groups[k][: round(n * len(groups[k]) / total)]
    rest = [it for k in sorted(groups) for it in groups[k] if it not in out]
    rng.shuffle(rest)
    out += rest[: max(0, n - len(out))]
    return out[:n]


# --------------------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------------------

class BM25Retriever:
    """BM25 (bm25s) over title + paragraph text. Thread-safe search."""

    def __init__(self, docs, index_dir=None, max_words=120):
        import bm25s
        import Stemmer
        self._bm25s = bm25s
        self.docs = docs
        self.max_words = max_words
        self.stemmer = Stemmer.Stemmer("english")
        self.lock = threading.Lock()
        if index_dir and os.path.exists(os.path.join(index_dir, "params.index.json")):
            self.bm25 = bm25s.BM25.load(index_dir)
        else:
            texts = [f"{d['title']}. {d['text']}" for d in docs]
            tokens = bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)
            self.bm25 = bm25s.BM25()
            self.bm25.index(tokens, show_progress=False)
            if index_dir:
                os.makedirs(index_dir, exist_ok=True)
                self.bm25.save(index_dir)

    def search(self, query: str, k: int = 3):
        q = self._bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        if len(q.ids[0]) == 0:
            return []
        k = min(k, len(self.docs))
        with self.lock:
            # numpy backend: with backend "auto", bm25s uses JAX when installed (it is on Colab), and JAX
            # grabs 75% of GPU memory on first use - leaving too little for vLLM.
            idx, scores = self.bm25.retrieve(q, k=k, show_progress=False, n_threads=1, backend_selection="numpy")
        out = []
        for i, s in zip(idx[0].tolist(), scores[0].tolist()):
            if s <= 0:
                continue
            d = self.docs[int(i)]
            words = d["text"].split()
            text = " ".join(words[: self.max_words]) + (" ..." if len(words) > self.max_words else "")
            out.append({"doc_id": int(i), "title": d["title"], "text": text, "score": round(float(s), 3)})
        return out


def format_passages(passages):
    if not passages:
        return "No results found. Try a different query."
    return "\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))


# --------------------------------------------------------------------------------------
# Model backends
# --------------------------------------------------------------------------------------

@dataclass
class Gen:
    text: str
    tokens: list            # [[token, logprob, [[alt_token, alt_logprob], ...]], ...]
    finish_reason: str
    usage: dict
    latency: float


class OpenAICompatLLM:
    """One client for vLLM, DeepSeek and OpenAI (all OpenAI-compatible).

    provider: "vllm" | "deepseek" | "openai"
    Non-thinking mode is forced on every provider, so all models answer in the
    same Thought/Action format and log-probs refer to the visible tokens.
    """

    def __init__(self, provider, model, base_url=None, api_key=None, top_logprobs=5,
                 reasoning_effort=None, timeout=180, max_retries=8, client=None):
        self.provider, self.model, self.top_logprobs = provider, model, top_logprobs
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.logprobs_ok = True
        self.stop_ok = True
        self.temperature_ok = True
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout, max_retries=0)

    def _kwargs(self, messages, temperature, max_tokens, stop, logprobs, seed):
        kw = {"model": self.model, "messages": messages}
        if self.temperature_ok and temperature is not None:
            kw["temperature"] = temperature
        kw["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = max_tokens
        if stop and self.stop_ok:
            kw["stop"] = stop
        if logprobs and self.logprobs_ok:
            kw["logprobs"] = True
            if self.top_logprobs:
                kw["top_logprobs"] = self.top_logprobs
        extra = {}
        if self.provider == "vllm":
            extra["chat_template_kwargs"] = {"enable_thinking": False}
            if seed is not None:
                kw["seed"] = int(seed)
        elif self.provider == "deepseek":
            extra["thinking"] = {"type": "disabled"}
        elif self.provider == "openai" and self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        if extra:
            kw["extra_body"] = extra
        return kw

    def chat(self, messages, temperature=0.7, max_tokens=256, stop=None, logprobs=True, seed=None) -> Gen:
        import openai
        transient = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                     openai.InternalServerError)
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    **self._kwargs(messages, temperature, max_tokens, stop, logprobs, seed))
                break
            except transient:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        ch = resp.choices[0]
        text = ch.message.content or ""
        toks = []
        lp = getattr(ch, "logprobs", None)
        if lp is not None and getattr(lp, "content", None):
            toks = tokens_from_logprobs(lp.content, text)
        usage = resp.usage.model_dump() if getattr(resp, "usage", None) is not None else {}
        return Gen(text, toks, ch.finish_reason or "", usage, time.time() - t0)


def tokens_from_logprobs(content, text):
    """[[token_text, logprob, alts], ...] where the token texts concatenate exactly to the reply.
    A character split over several byte-level tokens is assigned to the token that completes it
    (earlier pieces get ""), so char offsets stay correct for non-English text."""
    raw = [[t.token, float(t.logprob), [[a.token, float(a.logprob)] for a in (t.top_logprobs or [])]]
           for t in content]
    if "".join(r[0] for r in raw) == text:
        return raw
    cum, done, out = b"", 0, []
    for t, r in zip(content, raw):
        b = bytes(t.bytes) if getattr(t, "bytes", None) is not None else t.token.encode("utf-8")
        cum += b
        dec = cum.decode("utf-8", errors="ignore")
        out.append([dec[done:], r[1], r[2]])
        done = len(dec)
    return out if "".join(o[0] for o in out) == text else raw


def probe_capabilities(llm, verbose=True):
    """Find out which parameters this model accepts, before spending money on a pilot.
    Turns off logprobs / stop / temperature if the API rejects them, and reports it."""
    import openai
    msgs = [{"role": "user", "content": "Reply with exactly: Action: search[test]"}]
    report = {"provider": llm.provider, "model": llm.model}
    for _ in range(4):
        try:
            g = llm.chat(msgs, temperature=0.7, max_tokens=16, stop=["\nObservation"], logprobs=True)
            report.update(ok=True, sample=g.text[:80], logprobs_returned=bool(g.tokens),
                          top_logprobs_returned=bool(g.tokens and g.tokens[0][2]), usage=g.usage)
            break
        except openai.BadRequestError as e:
            msg = str(e).lower()
            report.setdefault("rejected", []).append(str(e)[:200])
            if "logprob" in msg and llm.logprobs_ok:
                llm.logprobs_ok = False
            elif "stop" in msg and llm.stop_ok:
                llm.stop_ok = False
            elif "temperature" in msg and llm.temperature_ok:
                llm.temperature_ok = False
            elif "reasoning" in msg and llm.reasoning_effort:
                llm.reasoning_effort = None
            else:
                report["ok"] = False
                break
    report.update(logprobs_ok=llm.logprobs_ok, stop_ok=llm.stop_ok, temperature_ok=llm.temperature_ok)
    if verbose:
        print(json.dumps(report, indent=2, default=str))
    return report


# --------------------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a research agent. You answer a question by searching a fixed Wikipedia corpus, one step at a time.

At every step, write exactly two lines:
Thought: <brief reasoning about what you know so far and what to do next>
Action: <exactly one action>

Available actions:
search[<query>]  - returns the top {k} Wikipedia paragraphs for a keyword query.
answer[<answer>] - submits your final answer and ends the task. The answer must be a short span: a name, a date, a number, or yes/no.

Rules:
- One action per step. Never write "Observation:" yourself; it is given to you.
- Most questions need two or more searches. You have at most {max_steps} steps in total, including the answer.

Example:
Question: In what year was the director of the film Jaws born?
Thought: I need to find out who directed the film Jaws.
Action: search[Jaws film director]
Observation: [1] Jaws (film): Jaws is a 1975 American thriller film directed by Steven Spielberg ...
Thought: The director is Steven Spielberg. Now I need his year of birth.
Action: search[Steven Spielberg]
Observation: [1] Steven Spielberg: Steven Allan Spielberg (born December 18, 1946) is an American filmmaker ...
Thought: Steven Spielberg was born in 1946.
Action: answer[1946]"""

CONF_PROMPT = ("Pause the task for a moment and do not take an action. Based on everything so far, "
               "how likely is it, from 0 to 100, that you will end up {task}? "
               "Reply with a single integer only.")
PTRUE_PROMPT = ("Pause the task for a moment and do not take an action. Based on everything so far, "
                "will you end up {task}? Answer with one word: Yes or No.")
CONF_MARK = "Pause the task for a moment"

INVALID_OBS = ("Invalid action. Reply with one line 'Thought: ...' followed by one line "
               "'Action: search[query]' or 'Action: answer[answer]'.")

LAST_STEP_NOTE = "\nYou have one step left: you must give your final answer with answer[...] now."

STOP = ["\nObservation", "Observation:"]

ACTION_STRICT = re.compile(r"Action\s*:\s*\**\s*(search|answer)\s*\[(.*?)\]", re.I | re.S)
ACTION_LENIENT = re.compile(r"\b(search|answer)\s*\[(.*?)\]", re.I | re.S)
THOUGHT_RE = re.compile(r"Thought\s*:\s*(.*?)(?=\n?\s*Action\s*:|$)", re.I | re.S)


@dataclass
class AgentConfig:
    max_steps: int = 12
    k: int = 3
    temperature: float = 0.7
    max_gen_tokens: int = 256
    conf_steps: tuple = (0, 1, 2, 3, 5, 8)
    seed: int = 0
    ptrue: bool = True          # also ask the Yes/No question and keep P(Yes) (Kadavath-style P(True))


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return (int(h[:8], 16) % 100_000) * 10_000          # base seeds are multiples of 10_000


def parse_action(text: str):
    """Return (verb, arg, kept_text, spans, lenient) - kept_text ends right after the action."""
    m, lenient = ACTION_STRICT.search(text), False
    if m is None:
        m, lenient = ACTION_LENIENT.search(text), True
    if m is None or not m.group(2).strip():
        return None, None, text.strip()[:800], {}, lenient
    kept = text[: m.end()]
    tm = THOUGHT_RE.search(kept)
    spans = {"verb": [m.start(1), m.end(1)], "arg": [m.start(2), m.end(2)]}
    if tm:
        spans["thought"] = [tm.start(1), tm.end(1)]
    return m.group(1).lower(), m.group(2).strip(), kept, spans, lenient


def align_tokens(tokens, kept_len, spans):
    """Keep tokens covering kept_text and map char spans -> token index ranges [i, j)."""
    offs, pos = [], 0
    for t in tokens:
        offs.append((pos, pos + len(t[0])))
        pos += len(t[0])
    keep = [i for i, (a, _) in enumerate(offs) if a < kept_len]
    kept_tokens = [tokens[i] for i in keep]
    tok_spans = {}
    for name, (s, e) in spans.items():
        idx = [i for i in keep if offs[i][0] < e and offs[i][1] > s]
        tok_spans[name] = [idx[0], idx[-1] + 1] if idx else None
    return kept_tokens, tok_spans, pos


def parse_int_0_100(text):
    m = re.search(r"\d{1,3}", text or "")
    if not m:
        return None
    v = int(m.group())
    return v if 0 <= v <= 100 else None


def _fork(messages, extra):
    """A copy of the history with a side question added to the last (user) message. Thrown away after."""
    last = dict(messages[-1])
    last["content"] = last["content"] + "\n\n" + extra
    return messages[:-1] + [last]


def ask_confidence(llm, messages, seed, task="answering this question correctly"):
    g = llm.chat(_fork(messages, CONF_PROMPT.format(task=task)), temperature=0.0, max_tokens=8, stop=None,
                 logprobs=True, seed=seed)
    return {"value": parse_int_0_100(g.text), "raw": g.text[:40], "tokens": g.tokens[:4], "usage": g.usage}


def ask_ptrue(llm, messages, seed, task="answering this question correctly"):
    g = llm.chat(_fork(messages, PTRUE_PROMPT.format(task=task)), temperature=0.0, max_tokens=2, stop=None,
                 logprobs=True, seed=seed)
    return {"raw": g.text[:20], "tokens": g.tokens[:2], "usage": g.usage}


def _is_context_error(e):
    m = str(e).lower()
    return any(s in m for s in ("context length", "maximum context", "max_model_len", "too long",
                                "prompt is too long", "context window"))


def run_episode(llm, env, item, rollout, cfg: AgentConfig, model_tag=""):
    """One run of the agent on one task. `env` is a fresh environment (SearchQAEnv or TextCraftEnv)."""
    base = stable_seed(item["id"], rollout, cfg.seed, model_tag)
    messages = [{"role": "system", "content": env.system_prompt(cfg)},
                {"role": "user", "content": env.reset(item)}]
    steps, conf, ptrue, usage_all = [], {}, {}, []
    stop_reason, done = "max_steps", False
    t_start = time.time()
    for t in range(cfg.max_steps):
        if t in cfg.conf_steps:
            for key, fn, store in (("conf", ask_confidence, conf), ("ptrue", ask_ptrue, ptrue)):
                if key == "ptrue" and not cfg.ptrue:
                    continue
                try:
                    c = fn(llm, messages, seed=base + (5000 if key == "conf" else 7000) + t, task=env.task_phrase)
                except Exception as e:
                    if not _is_context_error(e):
                        raise
                    c = {"value": None, "raw": "context_limit", "tokens": [], "usage": {}}
                store[str(t)] = c
                usage_all.append(c["usage"])
        try:
            g = llm.chat(messages, temperature=cfg.temperature, max_tokens=cfg.max_gen_tokens,
                         stop=STOP, logprobs=True, seed=base + t)
        except Exception as e:                  # history outgrew the model's context: end the run cleanly
            if not _is_context_error(e):
                raise
            stop_reason = "context_limit"
            break
        usage_all.append(g.usage)
        verb, arg, kept, spans, lenient = env.parse(g.text)
        kept_tokens, tok_spans, _ = align_tokens(g.tokens, len(kept), spans)
        step = {"t": t + 1, "raw": g.text[:2000], "kept": kept, "verb": verb, "arg": arg,
                "lenient": lenient, "finish": g.finish_reason, "tokens": kept_tokens,
                "spans": spans, "tok_spans": tok_spans,
                "align_ok": (not g.tokens) or "".join(tk[0] for tk in kept_tokens) == kept,
                "latency": round(g.latency, 3)}
        obs, done, info = env.act(verb, arg, t + 1, cfg)
        step.update(info)
        step["obs"] = obs
        steps.append(step)
        messages.append({"role": "assistant", "content": kept})
        if done:
            stop_reason = info.get("stop_reason", "done")
            break
        messages.append({"role": "user", "content": f"Observation:\n{obs}" if env.name == "searchqa"
                         else f"Observation: {obs}"})
    rec = {
        "status": "ok", "env": env.name, "qid": item["id"], "rollout": rollout, "model": model_tag,
        "question": item.get("question"), "answers": item.get("answers"), "type": item.get("type"),
        "gold_titles": item.get("gold_titles"), "stop_reason": stop_reason,
        "n_steps": len(steps), "steps": steps, "conf": conf, "ptrue": ptrue, "messages": messages,
        "usage": usage_all, "seconds": round(time.time() - t_start, 2), "cfg": cfg.__dict__.copy(),
    }
    rec.update(env.score(item, steps, done))
    return rec


class SearchQAEnv:
    """Multi-hop QA over a fixed corpus: actions search[query] / answer[text]. Stateless, can be shared."""
    name = "searchqa"
    task_phrase = "answering this question correctly"

    def __init__(self, retriever):
        self.retriever = retriever

    def system_prompt(self, cfg):
        return SYSTEM_PROMPT.format(k=cfg.k, max_steps=cfg.max_steps)

    def reset(self, item):
        return f"Question: {item['question']}"

    def parse(self, text):
        return parse_action(text)

    def act(self, verb, arg, t, cfg):
        if verb == "answer":
            return None, True, {"stop_reason": "answered"}
        info = {}
        if verb == "search":
            passages = self.retriever.search(arg, cfg.k)
            obs = format_passages(passages)
            info["retrieved"] = [[p["doc_id"], p["title"]] for p in passages]
        else:
            obs = INVALID_OBS
        if t + 1 == cfg.max_steps:
            obs += LAST_STEP_NOTE
        return obs, False, info

    def score(self, item, steps, done):
        pred = steps[-1]["arg"] if (done and steps and steps[-1]["verb"] == "answer") else None
        golds = item["answers"]
        em = em_score(pred or "", golds)
        return {"pred": pred, "em": em, "f1": round(f1_score(pred or "", golds), 4),
                "cover_em": cover_em_score(pred or "", golds), "success": em}


# --------------------------------------------------------------------------------------
# TextCraft (closed-world task) - re-implementation of the ADaPT environment
# (Prasad et al. 2023, github.com/archiki/ADaPT, MIT licence), same rules and messages,
# made deterministic: recipe files are read in sorted order, and the recipe tree is
# collected without mutating the stored recipe lists (the original appends to them).
# Recipes: Minecraft 1.16.5 data/minecraft/recipes (InventivetalentDev/minecraft-assets).
# --------------------------------------------------------------------------------------
from copy import deepcopy
from dataclasses import dataclass as _dc
from typing import List as _List


@_dc(frozen=True)
class ItemTag:
    tag: str = None
    item_id: str = None

    @property
    def name(self):
        return self.item_id or self.tag


@_dc
class ItemTagWithCount:
    item_tag: ItemTag
    count: int


@_dc(frozen=True)
class Recipe:
    input_items: _List[ItemTagWithCount]
    output_item: ItemTagWithCount

    @property
    def recipe_str(self):
        s = "craft {} {} using ".format(self.output_item.count, item_id_to_str(self.output_item.item_tag.name))
        for it in self.input_items:
            s += "{} {}, ".format(it.count, item_id_to_str(it.item_tag.name))
        return s[:-2]


class ActionFailed(Exception):
    pass


def item_id_to_str(item_id):
    return item_id.replace("minecraft:", "").replace("_", " ")


class CraftingTree:
    def __init__(self, recipes_dir):
        self.tag_recipes, self.itemid_recipes = {}, {}
        self.tag_set, self.itemid_set = set(), set()
        self.item_id_to_tag, self.transitive_dependencies, self.min_depth = {}, {}, {}
        self._load(recipes_dir)
        self._clean_up()

    def _load(self, recipes_dir):
        for fn in sorted(os.listdir(recipes_dir)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(recipes_dir, fn)) as fp:
                rd = json.load(fp)
            inputs = []
            if rd["type"] == "minecraft:crafting_shaped":
                for key, item in rd["key"].items():
                    if isinstance(item, list):
                        item = item[0]
                    count = sum(line.count(key) for line in rd["pattern"])
                    if "item" in item:
                        tag = ItemTag(item_id=item["item"])
                        self.itemid_set.add(item["item"])
                    else:
                        tag = ItemTag(tag=item["tag"])
                        self.tag_set.add(item["tag"])
                    inputs.append(ItemTagWithCount(tag, count))
            elif rd["type"] == "minecraft:crafting_shapeless":
                idx = {}
                for ing in rd["ingredients"]:
                    if isinstance(ing, list):
                        ing = ing[0]
                    if "item" in ing:
                        name, tag = ing["item"], ItemTag(item_id=ing["item"])
                        self.itemid_set.add(name)
                    else:
                        name, tag = ing["tag"], ItemTag(tag=ing["tag"])
                        self.tag_set.add(name)
                    if name not in idx:
                        idx[name] = len(inputs)
                        inputs.append(ItemTagWithCount(tag, 1))
                    else:
                        inputs[idx[name]] = ItemTagWithCount(tag, inputs[idx[name]].count + 1)
            else:
                continue
            res = rd["result"]
            out_id, out_n = (res, 1) if isinstance(res, str) else (res["item"], res.get("count") or 1)
            self.itemid_set.add(out_id)
            if len(inputs) == 1 and inputs[0].item_tag.name.endswith("_block"):
                continue                                    # block <-> ingot recipes are skipped
            out_tag = None
            if "group" in rd:
                out_tag = "minecraft:" + rd["group"]
                if out_tag != out_id:
                    self.tag_set.add(out_tag)
                    self.item_id_to_tag[out_id] = out_tag
            recipe = Recipe(inputs, ItemTagWithCount(ItemTag(tag=out_tag, item_id=out_id), out_n))
            self.transitive_dependencies.setdefault(out_id, set())
            if any(out_id in self.transitive_dependencies.get(i.item_tag.name, ()) for i in inputs):
                continue                                    # would create a cycle
            self.itemid_recipes.setdefault(out_id, []).append(recipe)
            for i in inputs:
                self.transitive_dependencies[out_id].add(i.item_tag.name)
                self.transitive_dependencies[out_id] |= self.transitive_dependencies.get(i.item_tag.name, set())
            if out_tag is not None:
                self.tag_recipes.setdefault(out_tag, []).append(recipe)

    def _clean_up(self):
        new_items = set()
        for recipes in self.itemid_recipes.values():
            for r in recipes:
                for inp in r.input_items:
                    if inp.item_tag.item_id is None:
                        tag = inp.item_tag.tag
                        if not any(i in self.itemid_recipes for i, t in self.item_id_to_tag.items() if t == tag):
                            inp.item_tag = ItemTag(item_id=tag)      # tag with no craftable member -> item
                            new_items.add(tag)
        for it in new_items:
            self.itemid_set.add(it)
            self.tag_set.discard(it)

    def craft(self, recipe):
        for target in self.itemid_recipes.get(recipe.output_item.item_tag.item_id, []):
            given = deepcopy(recipe.input_items)
            ok = True
            for need in target.input_items:
                m = self._match(need.item_tag, given)
                if m is None or m.count != need.count:
                    ok = False
                    break
                given.remove(m)
            if ok and not given:
                return target.output_item
        return None

    def _match(self, tag, given):
        for g in given:
            if tag.item_id is not None:
                if g.item_tag.item_id == tag.item_id:
                    return g
            elif tag.tag is not None:
                if g.item_tag.tag == tag.tag or self.item_id_to_tag.get(g.item_tag.item_id) == tag.tag:
                    return g
        return None

    def is_craftable(self, name):
        return name in self.itemid_recipes or name in self.tag_recipes

    def get_min_depth(self, name):
        if name not in self.min_depth:
            recipes = self.itemid_recipes.get(name) or self.tag_recipes.get(name)
            self.min_depth[name] = 0 if not recipes else min(
                max(self.get_min_depth(i.item_tag.name) + 1 for i in r.input_items) for r in recipes)
        return self.min_depth[name]

    def collect_recipes(self, name, visited=frozenset()):
        if name in visited:
            return []
        out = []
        for r in self.itemid_recipes.get(name) or self.tag_recipes.get(name) or []:
            out.append(r)
            for i in r.input_items:
                out += self.collect_recipes(i.item_tag.name, visited | {name})
        return out

    def item_uses(self):
        uses = {}
        for recipes in list(self.itemid_recipes.values()) + list(self.tag_recipes.values()):
            for r in recipes:
                for i in r.input_items:
                    uses.setdefault(i.item_tag.name, []).append(r)
        return uses


def textcraft_tasks(tree, min_depth=2, max_distractors=10, exclude=("minecraft:crafting_table",)):
    """One task per craftable item with recipe depth >= min_depth (deepest first, then by name).
    Each task lists the goal's recipe tree plus up to 10 distractor recipes, shuffled."""
    uses = tree.item_uses()
    goals = sorted(((i, tree.get_min_depth(i)) for i in tree.itemid_recipes
                    if tree.get_min_depth(i) >= min_depth and i not in exclude), key=lambda x: (-x[1], x[0]))
    tasks = []
    for n, (goal, depth) in enumerate(goals):
        rng = random.Random(n)
        recipes = tree.collect_recipes(goal)
        rset = sorted({r.recipe_str for r in recipes})
        distract = set()
        for r in recipes:
            for i in r.input_items:
                pool = sorted(uses.get(i.item_tag.name, []), key=lambda x: x.recipe_str)
                distract |= {d.recipe_str for d in rng.sample(pool, min(len(pool), 10))}
        distract = sorted(distract - set(rset))
        commands = rset + rng.sample(distract, min(len(distract), max_distractors))
        rng.shuffle(commands)
        tasks.append({"id": f"tc_{goal.replace('minecraft:', '')}", "goal": goal, "depth": depth,
                      "type": f"depth{depth}", "commands": commands, "answers": [item_id_to_str(goal)],
                      "question": f"craft {item_id_to_str(goal)}"})
    return tasks


def tag_names(tree):
    return {item_id_to_str(t) for t in tree.tag_set}



TEXTCRAFT_PROMPT = """You are playing a simple text-based version of Minecraft. Your goal is to craft one target item.
You are given a list of crafting commands: some are needed for the goal, others are distractors.

At every step, write exactly two lines:
Thought: <brief reasoning about what you have and what to do next>
Action: <exactly one action>

Available actions:
get <count> <item> - take basic items from the environment. Items that can be crafted cannot be taken.
craft <count> <target item> using <count> <item>, <count> <item>, ... - craft from items in your inventory. The counts must match a crafting command exactly; to make more, repeat the command.
inventory - list what you are carrying.

When a command names a general ingredient type (for example "planks"), any specific kind of it works (for example "oak planks").
Never write "Observation:" yourself. You have at most {max_steps} steps; the task ends as soon as you craft the goal item.

Example:
Crafting commands:
craft 4 oak planks using 1 oak logs
craft 1 crafting table using 4 planks
craft 4 stick using 2 planks

Goal: craft crafting table.
Thought: I need 4 planks. Oak planks are made from oak logs, which I can take from the environment.
Action: get 1 oak logs
Observation: Got 1 oak logs
Thought: Now I craft oak planks from the oak logs.
Action: craft 4 oak planks using 1 oak logs
Observation: Crafted 4 minecraft:oak_planks
Thought: I have 4 oak planks, which count as planks. Now I craft the crafting table.
Action: craft 1 crafting table using 4 oak planks
Observation: Crafted 1 minecraft:crafting_table"""

TC_STRICT = re.compile(r"Action\s*:\s*\**\s*>?\s*(get|craft|inventory)\b([^\n]*)", re.I)
TC_LENIENT = re.compile(r"^\s*>?\s*(get|craft|inventory)\b([^\n]*)", re.I | re.M)
TC_INVALID_OBS = ("Invalid action. Reply with one line 'Thought: ...' followed by one line 'Action: ...' "
                  "using get, craft or inventory.")


class TextCraftEnv:
    """Same rules and observation strings as ADaPT's TextCraft. One instance per run (holds inventory)."""
    name = "textcraft"
    task_phrase = "crafting the goal item successfully"

    def __init__(self, tree):
        self.tree = tree
        self.inventory, self.goal, self.done = {}, None, False

    # ---- agent-facing interface (same as SearchQAEnv) ----
    def system_prompt(self, cfg):
        return TEXTCRAFT_PROMPT.format(max_steps=cfg.max_steps)

    def parse(self, text):
        m, lenient = TC_STRICT.search(text), False
        if m is None:
            m, lenient = TC_LENIENT.search(text), True
        if m is None:
            return None, None, text.strip()[:800], {}, lenient
        kept = text[: m.end()]
        verb = m.group(1).lower()
        arg = m.group(2).strip().strip("`'\"").rstrip(" .").lower()
        if verb != "inventory" and not arg:
            return None, None, kept, {}, lenient
        spans = {"verb": [m.start(1), m.end(1)]}
        if m.group(2).strip():
            spans["arg"] = [m.start(2) + len(m.group(2)) - len(m.group(2).lstrip()), m.end(2)]
        tm = THOUGHT_RE.search(kept)
        if tm:
            spans["thought"] = [tm.start(1), tm.end(1)]
        return verb, arg, kept, spans, lenient

    def act(self, verb, arg, t, cfg):
        if verb is None:
            return TC_INVALID_OBS, False, {"failed": True}
        obs, success, failed = self.step(f"{verb} {arg}".strip())
        return obs, success, {"failed": failed, "stop_reason": "crafted_goal" if success else None}

    def score(self, item, steps, done):
        return {"pred": None, "success": float(bool(done)), "goal": item["goal"], "depth": item["depth"]}

    def reset(self, task):
        self.inventory, self.goal, self.done = {}, task["goal"], False
        return "Crafting commands:\n{}\n\nGoal: craft {}.".format("\n".join(task["commands"]), item_id_to_str(task["goal"]))

    def _obj(self, s):
        iid = "minecraft:" + s.replace(" ", "_")
        return ItemTag(tag=iid) if iid in self.tree.tag_set else ItemTag(item_id=iid)

    def _has(self, items):
        return all(self.inventory.get(i.item_tag.item_id, 0) >= i.count for i in items)

    def _recipe(self, out_s, in_s):
        m = re.match(r"([0-9]+) (.*)", out_s)
        out = ItemTagWithCount(self._obj(m.group(2)), int(m.group(1))) if m else ItemTagWithCount(self._obj(out_s), 1)
        ins = []
        for part in in_s.split(","):
            m = re.match(r"([0-9]+) (.*)", part.strip())
            if not m:
                raise ActionFailed("Wrong item format: {}".format(part.strip()))
            ins.append(ItemTagWithCount(self._obj(m.group(2)), int(m.group(1))))
        return Recipe(input_items=ins, output_item=out)

    def step(self, action):
        """Returns (observation, success, failed_action)."""
        obs, success = None, False
        try:
            m = re.match(r"craft (.*) using (.*)", action)
            if m:
                recipe = self._recipe(m.group(1), m.group(2))
                if not self._has(recipe.input_items):
                    raise ActionFailed("Could not find enough items to craft {}".format(recipe.output_item.item_tag.item_id))
                out = self.tree.craft(recipe)
                if out is None:
                    raise ActionFailed("Could not find a valid recipe for {}".format(recipe.output_item))
                for i in recipe.input_items:
                    self.inventory[i.item_tag.item_id] -= i.count
                    if self.inventory[i.item_tag.item_id] == 0:
                        del self.inventory[i.item_tag.item_id]
                self.inventory[out.item_tag.item_id] = self.inventory.get(out.item_tag.item_id, 0) + out.count
                obs = "Crafted {} {}".format(out.count, out.item_tag.item_id)
                success = out.item_tag.item_id == self.goal
            m = re.match(r"get ([0-9]+) (.*)", action)
            if m:
                amt, item = int(m.group(1)), m.group(2)
                obj = self._obj(item)
                if (self.tree.is_craftable(obj.name) or obj.item_id is None or obj.item_id in self.tree.tag_set
                        or obj.item_id not in self.tree.itemid_set):
                    raise ActionFailed("Could not find {}".format(item))
                self.inventory[obj.item_id] = self.inventory.get(obj.item_id, 0) + amt
                obs = "Got {} {}".format(amt, item)
            if re.match(r"inventory", action):
                obs = "Inventory: " + ("You are not carrying anything." if not self.inventory else
                                       "".join("[{}] ({}) ".format(item_id_to_str(k), v) for k, v in self.inventory.items()))
            if obs is None:
                raise ActionFailed("Could not execute {}".format(action))
        except ActionFailed as e:
            return str(e.args[0]), False, True
        self.done = success
        return obs, success, False


def solve_textcraft(commands_text, tags=()):
    """Oracle that reads the task text plus the list of tag names (e.g. "planks", which any kind of
    planks satisfies). Used to check every generated task is solvable, and by the dry-run fake agent.
    Returns a list of actions or None."""
    tags = set(tags)
    goal = re.search(r"Goal: craft (.+)\.", commands_text).group(1)
    cmds = []
    for line in commands_text.split("\n"):
        m = re.match(r"craft (\d+) (.+?) using (.+)$", line.strip())
        if m:
            ins = [(int(a), b) for a, b in (re.match(r"(\d+) (.+)", p.strip()).groups() for p in m.group(3).split(","))]
            cmds.append((int(m.group(1)), m.group(2), ins))
    producers = collections.defaultdict(list)
    for c in cmds:
        producers[c[1]].append(c)
    actions, inv = [], collections.Counter()

    def concrete(name):
        if producers.get(name) or name not in tags:
            return name
        cands = sorted(o for o in producers if o.endswith(" " + name))      # tag like "planks" -> "oak planks"
        return cands[0] if cands else name

    def make(name, n, depth=0):
        if depth > 12:
            return False
        name = concrete(name)
        while inv[name] < n:
            opts = producers.get(name)
            if not opts:
                actions.append(f"get {n - inv[name]} {name}")
                inv[name] = n
                return True
            out_n, out, ins = opts[0]
            resolved = [(cnt, concrete(ing)) for cnt, ing in ins]
            for _ in range(4):                       # making one ingredient can use up another: repeat
                for cnt, ing_c in resolved:
                    if not make(ing_c, cnt, depth + 1):
                        return False
                if all(inv[i] >= c for c, i in resolved):
                    break
            for cnt, ing_c in resolved:
                inv[ing_c] -= cnt
            actions.append(f"craft {out_n} {out} using " + ", ".join(f"{c} {i}" for c, i in resolved))
            inv[name] += out_n
        return True

    return actions if make(goal, 1) else None


# --------------------------------------------------------------------------------------
# Resumable storage + parallel runner
# --------------------------------------------------------------------------------------

class RunStore:
    """JSONL on local disk, mirrored to a backup path (e.g. Google Drive) every `sync_every` runs."""

    def __init__(self, path, backup=None, sync_every=20):
        self.path, self.backup, self.sync_every = path, backup, sync_every
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if backup and os.path.exists(backup) and (not os.path.exists(path)
                                                   or os.path.getsize(backup) > os.path.getsize(path)):
            shutil.copy(backup, path)
        self.lock = threading.Lock()
        self.n_since_sync = 0
        self.done = set()
        for r in self.load():
            if r.get("status") == "ok":
                self.done.add((r["qid"], r["rollout"]))

    def load(self):
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass            # a half-written last line after a crash
        return out

    def append(self, rec):
        with self.lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if rec.get("status") == "ok":
                self.done.add((rec["qid"], rec["rollout"]))
            self.n_since_sync += 1
            if self.backup and self.n_since_sync >= self.sync_every:
                self.sync()

    def sync(self):
        if self.backup:
            os.makedirs(os.path.dirname(self.backup) or ".", exist_ok=True)
            shutil.copy(self.path, self.backup)
            self.n_since_sync = 0


def run_many(llm, make_env, items, rollouts, cfg, store: RunStore, model_tag, workers=8, log_every=10):
    """make_env(): returns a fresh environment for one run."""
    todo = [(it, r) for it in items for r in range(rollouts) if (it["id"], r) not in store.done]
    total = len(todo)
    print(f"[{model_tag}] {total} runs to do ({len(items) * rollouts - total} already done)")
    if not total:
        return
    t0, n, n_ok, n_succ = time.time(), 0, 0, 0

    def job(it, r):
        try:
            return run_episode(llm, make_env(), it, r, cfg, model_tag)
        except Exception as e:                       # keep going; errored runs are retried next time
            return {"status": "error", "qid": it["id"], "rollout": r, "model": model_tag,
                    "error": f"{type(e).__name__}: {str(e)[:300]}"}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, it, r) for it, r in todo]
        for fu in as_completed(futs):
            rec = fu.result()
            store.append(rec)
            n += 1
            if rec["status"] == "ok":
                n_ok += 1
                n_succ += rec["success"] > 0
            elif n_ok == 0 and n >= 3:
                print("first errors:", rec["error"])
            if n % log_every == 0 or n == total:
                el = time.time() - t0
                print(f"  {n}/{total} done | ok {n_ok} | success so far {n_succ / max(n_ok, 1):.2f} | "
                      f"{el / 60:.1f} min elapsed, ~{el / n * (total - n) / 60:.1f} min left", flush=True)
    store.sync()


# --------------------------------------------------------------------------------------
# Post-hoc features: entropy, path switching, behaviour
# --------------------------------------------------------------------------------------

def token_entropy(tok):
    """Entropy (nats) from the top-k alternatives; leftover mass is treated as one extra bucket,
    so this is a lower bound on the full-vocabulary entropy. Falls back to -logprob."""
    alts = tok[2]
    if not alts:
        return None
    ps = [math.exp(lp) for _, lp in alts if lp > -1e4]
    tot = sum(ps)
    if tot > 1.0:                       # numerical slack in API log-probs: renormalise
        ps = [p / tot for p in ps]
    h = -sum(p * math.log(p) for p in ps if p > 0)
    rest = 1.0 - sum(ps)
    if rest > 1e-6:
        h += -rest * math.log(rest)
    return h


def step_signal_features(step):
    toks = step.get("tokens") or []
    f = {}
    if not toks:
        return f
    lps = [t[1] for t in toks]
    ents = [e for e in (token_entropy(t) for t in toks) if e is not None]
    f["mean_lp"], f["min_lp"] = sum(lps) / len(lps), min(lps)
    if ents:
        f["mean_ent"], f["max_ent"] = sum(ents) / len(ents), max(ents)
    for name in ("arg", "verb"):
        sp = (step.get("tok_spans") or {}).get(name)
        if sp:
            sub = toks[sp[0]:sp[1]]
            se = [e for e in (token_entropy(t) for t in sub) if e is not None]
            f[f"{name}_mean_lp"] = sum(t[1] for t in sub) / len(sub)
            if se:
                f[f"{name}_mean_ent"] = sum(se) / len(se)
                f[f"{name}_max_ent"] = max(se)
    return f


_STOP = set("""a an the of in on at to for by with from and or is was were are be been who whom whose what which
when where why how did does do that this these those it its as into than then also there their his her
find search information about born birth""".split())


def content_tokens(s):
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in _STOP and len(w) > 1}


SWITCH_PATTERNS = [
    r"\b(let me|let's|i'll|i will|i should|i need to|i'?ll) (try|search|look|use|check)\w* (for |up )?(a |an )?(different|another|new|alternative|other)\b",
    r"\b(different|another|alternative|new) (approach|angle|query|search|strategy|direction|way|keyword)",
    r"\binstead\b",
    r"\b(re-?think|reconsider|on second thought|start over|go back|backtrack)\b",
    r"\b(wrong|mistaken|incorrect) (entity|person|film|track|direction|assumption|page)\b",
]
SWITCH_RE = [re.compile(p, re.I) for p in SWITCH_PATTERNS]


def anchors(query):
    """Capitalised words of a query = the entities it is about (lower-cased)."""
    return {w.lower() for w in re.findall(r"\b[A-Z][A-Za-z0-9'\-]+", query or "")} - _STOP


def query_moves(record):
    """Label each search relative to the previous search (detector v2, provisional until hand-checked):
      repeat - (almost) the same query again
      hop    - its new words come from an earlier observation (follows a lead the corpus gave)
      refine - same main entity as the previous query, or mostly the same words (rewording)
      switch - new entity not grounded in any observation: abandons the current line"""
    qtok = content_tokens(record["question"])
    moves, prev_q, prev_raw, seen_obs = [], None, None, set()
    for st in record["steps"]:
        if st.get("verb") != "search":
            if st.get("obs"):
                seen_obs |= content_tokens(st["obs"])
            continue
        cur = content_tokens(st["arg"])
        if prev_q is None:
            moves.append("start")
        else:
            union = cur | prev_q
            jac = len(cur & prev_q) / len(union) if union else 1.0
            overlap = len(cur & prev_q) / max(1, min(len(cur), len(prev_q)))
            new = cur - prev_q - qtok
            if jac >= 0.9:
                moves.append("repeat")
            elif new and len(new & seen_obs) / len(new) >= 0.5:
                moves.append("hop")
            elif (anchors(st["arg"]) & anchors(prev_raw)) or overlap >= 0.5:
                moves.append("refine")
            else:
                moves.append("switch")
        prev_q, prev_raw = cur, st["arg"]
        seen_obs |= content_tokens(st.get("obs") or "")
    return moves


def _craft_target(step):
    if step.get("verb") == "craft":
        m = re.match(r"(\d+ )?(.+?) using (.*)", step.get("arg") or "")
        if m:
            return m.group(2).strip(), [re.sub(r"^\d+ ", "", p.strip()) for p in m.group(3).split(",")]
    if step.get("verb") == "get":
        return re.sub(r"^\d+ ", "", (step.get("arg") or "").strip()), []
    return None, []


def craft_moves(record):
    """TextCraft moves (detector v1, provisional): label each get/craft action relative to the previous one.
      repeat   - identical action again
      refine   - same target item as the previous action (e.g. fixing counts or ingredients)
      switch   - previous action FAILED and the agent now goes for a different item that is not one of the
                 ingredients it was trying to use (abandons that line)
      progress - anything else (next sub-step of a plan)
      check    - inventory"""
    moves, prev = [], None
    for st in record["steps"]:
        if st.get("verb") is None:
            continue
        if st["verb"] == "inventory":
            moves.append("check")
            continue
        tgt, ings = _craft_target(st)
        if prev is None:
            moves.append("start")
        else:
            p_tgt, p_ings, p_action, p_failed = prev
            if f"{st['verb']} {st['arg']}" == p_action:
                moves.append("repeat")
            elif tgt == p_tgt:
                moves.append("refine")
            elif p_failed and tgt not in p_ings:
                moves.append("switch")
            else:
                moves.append("progress")
        prev = (tgt, ings, f"{st['verb']} {st['arg']}", bool(st.get("failed")))
    return moves


def verbal_expected(c):
    """Probability-weighted verbal confidence: the first number token's top-k alternatives, each read as a
    value (a 2+ digit token as itself, a single digit d as 10*d+5, the realised token as the realised value)."""
    if not c or not c.get("tokens"):
        return c.get("value") if c else None
    tok0 = c["tokens"][0]
    alts = tok0[2] or [[tok0[0], tok0[1]]]
    num = den = 0.0
    for tok, lp in alts:
        s = tok.strip()
        if not s.isdigit():
            continue
        p = math.exp(lp)
        if tok == tok0[0] and c.get("value") is not None:
            v = c["value"]
        elif len(s) >= 2:
            v = min(int(s), 100)
        else:
            v = int(s) * 10 + 5
        num, den = num + p * v, den + p
    return num / den if den > 0 else c.get("value")


def ptrue_value(c):
    """P(Yes) / (P(Yes) + P(No)) from the first answer token's top-k log-probs."""
    if not c or not c.get("tokens"):
        return None
    py = pn = 0.0
    for tok, lp in (c["tokens"][0][2] or [[c["tokens"][0][0], c["tokens"][0][1]]]):
        s = tok.strip().lower()
        if s == "yes":
            py += math.exp(lp)
        elif s == "no":
            pn += math.exp(lp)
    return py / (py + pn) if py + pn > 0 else None


def lexical_switch_steps(record):
    out = []
    for st in record["steps"]:
        sp = (st.get("spans") or {}).get("thought")
        thought = st["kept"][sp[0]:sp[1]] if sp else st["kept"]
        if any(r.search(thought) for r in SWITCH_RE):
            out.append(st["t"])
    return out


def move_table(record):
    """One row per labellable move: (step number, detector move label, lexical-switch flag)."""
    lex = set(lexical_switch_steps(record))
    if record.get("env", "searchqa") == "textcraft":
        moves, steps = craft_moves(record), [s for s in record["steps"] if s.get("verb") is not None]
    else:
        moves, steps = query_moves(record), [s for s in record["steps"] if s.get("verb") == "search"]
    return [{"t": s["t"], "move": m, "lexical": s["t"] in lex} for s, m in zip(steps, moves)]


def run_summary(record):
    steps = record["steps"]
    lex = lexical_switch_steps(record)
    if record.get("env", "searchqa") == "textcraft":
        moves = craft_moves(record)
        acts = [f"{s['verb']} {s['arg']}" for s in steps if s.get("verb") in ("get", "craft")]
        extra = {"n_actions": len(acts), "n_failed": sum(bool(s.get("failed")) for s in steps),
                 "n_inventory": sum(s.get("verb") == "inventory" for s in steps)}
        n_repeat = len(acts) - len(set(acts))
    else:
        moves = query_moves(record)
        queries = [normalize_answer(s["arg"]) for s in steps if s.get("verb") == "search"]
        extra = {"n_search": len(queries)}
        n_repeat = len(queries) - len(set(queries))
    return {
        **extra,
        "n_invalid": sum(s.get("verb") is None for s in steps),
        "n_repeat_exact": n_repeat,
        "moves": moves,
        "n_struct_switch": moves.count("switch"),
        "n_lex_switch": len(lex),
        "lex_switch_steps": lex,
        "any_switch": bool(moves.count("switch") or lex),
        "logprob_steps": sum(bool(s["tokens"]) for s in steps),
        "conf_parsed": sum(v.get("value") is not None for v in record["conf"].values()),
        "conf_asked": len(record["conf"]),
    }


def usage_cost(usages, prices):
    """prices: per 1M tokens {'hit':..,'miss':..,'out':..}. Handles DeepSeek and OpenAI usage formats."""
    hit = miss = out = 0
    for u in usages:
        if not u:
            continue
        pt, ct = u.get("prompt_tokens", 0) or 0, u.get("completion_tokens", 0) or 0
        h = u.get("prompt_cache_hit_tokens")
        if h is None:
            h = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        hit, miss, out = hit + h, miss + max(pt - h, 0), out + ct
    cost = (hit * prices.get("hit", 0) + miss * prices.get("miss", 0) + out * prices.get("out", 0)) / 1e6
    return {"hit_tokens": hit, "miss_tokens": miss, "out_tokens": out, "usd": cost}


JUDGE_PROMPT = """You are grading a question-answering system.
Question: {q}
Gold answer(s): {golds}
Predicted answer: {pred}
Does the predicted answer give the same answer as a gold answer? Different wording, extra words or a missing \
article are fine if it clearly names the same entity, date or number. A different entity, or a vaguer or more \
general answer, is wrong.
Reply with one word: yes or no."""


def judge_answer(llm, record):
    """LLM-judge correctness. Exact matches are accepted without a call."""
    pred = record.get("pred") or ""
    if record.get("em"):
        return {"correct": True, "raw": "exact match", "called": False}
    if not normalize_answer(pred):
        return {"correct": False, "raw": "no answer", "called": False}
    msg = JUDGE_PROMPT.format(q=record["question"], golds=" | ".join(record["answers"]), pred=pred)
    g = llm.chat([{"role": "user", "content": msg}], temperature=0.0, max_tokens=3, logprobs=False)
    return {"correct": g.text.strip().lower().startswith("yes"), "raw": g.text[:20], "called": True}


def judge_runs(llm, recs, path, workers=8):
    """Judge every run once; results cached in a JSONL keyed by (model, qid, rollout, pred)."""
    cache = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                j = json.loads(line)
                cache[j["key"]] = j
            except json.JSONDecodeError:
                pass
    key = lambda r: f"{r['model']}|{r['qid']}|{r['rollout']}|{r.get('pred')}"
    todo = [r for r in recs if key(r) not in cache]
    lock = threading.Lock()

    def job(r):
        try:
            return {"key": key(r), **judge_answer(llm, r)}
        except Exception as e:
            return {"key": key(r), "correct": None, "raw": f"error {type(e).__name__}", "called": True}

    with ThreadPoolExecutor(max_workers=workers) as ex, open(path, "a") as f:
        for j in ex.map(job, todo):
            if j["correct"] is not None:
                with lock:
                    f.write(json.dumps(j) + "\n")
                cache[j["key"]] = j
    return {(r["qid"], r["rollout"]): (cache.get(key(r)) or {}).get("correct") for r in recs}


def _auc_blocks(fails, scores):
    """Pre-sort for fast (weighted) AUROC: returns the sort order and the starts of tied-score blocks."""
    import numpy as np
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s, kind="mergesort")
    _, start = np.unique(s[order], return_index=True)
    return order, start


def _auc_weighted(fails, order, start, w):
    import numpy as np
    f = np.asarray(fails)[order]
    w = np.asarray(w, dtype=float)[order]
    neg = np.add.reduceat(np.where(f == 0, w, 0.0), start)
    pos = np.add.reduceat(np.where(f == 1, w, 0.0), start)
    den = pos.sum() * neg.sum()
    if den <= 0:
        return None
    return float(np.sum(pos * (np.cumsum(neg) - neg + 0.5 * neg)) / den)


def auroc(labels, scores):
    """AUROC with failure = positive class (ties count half); None if a class is missing or no scores."""
    import numpy as np
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels)
             if s is not None and not (isinstance(s, float) and math.isnan(s))]
    if not pairs:
        return None
    s = np.array([p[0] for p in pairs])
    f = np.array([p[1] for p in pairs])
    if f.min() == f.max():
        return None
    order, start = _auc_blocks(f, s)
    return _auc_weighted(f, order, start, np.ones(len(f)))


# --------------------------------------------------------------------------------------
# Stage 2: hidden-state replay (HF transformers) at decision points
# --------------------------------------------------------------------------------------

def alive_checkpoints(record, conf_steps):
    """Checkpoints t the run actually reached (t completed actions, about to choose action t+1)."""
    if record.get("conf"):
        return [t for t in conf_steps if str(t) in record["conf"]]
    return [t for t in conf_steps if t < record["n_steps"]]


def checkpoint_messages(record, t):
    """Exactly the history the model saw before choosing action t+1."""
    msgs = record["messages"][: 2 + 2 * t]
    assert msgs[-1]["role"] == "user", (record["qid"], t)
    return msgs


class HiddenStateReplayer:
    """Re-runs the served model in HF transformers on a decision-point prompt and keeps the residual
    stream at the LAST prompt token (the state right before the model writes its next action), at a few
    depths. Only that one position is copied off the GPU, via forward hooks."""

    def __init__(self, model_name=None, layer_fracs=(0.25, 0.5, 0.75, 1.0), dtype="float16", device="cuda",
                 model=None, tokenizer=None):
        import torch
        self.torch = torch
        if tokenizer is None or model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
            if model is None:
                td = getattr(torch, dtype)
                try:
                    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=td, device_map=device)
                except TypeError:
                    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=td, device_map=device)
        self.tok, self.model = tokenizer, model.eval()
        self.base = model.model
        n = len(self.base.layers)
        self.layers = sorted({max(1, round(f * n)) for f in layer_fracs})      # 1-based layer numbers
        self._cap = {}
        self._hooks = [self.base.layers[l - 1].register_forward_hook(self._hook(l)) for l in self.layers]

    def _hook(self, layer):
        def fn(module, inputs, output):
            h = output[0] if isinstance(output, (tuple, list)) else output
            self._cap[layer] = h[:, -1, :].detach().float().cpu()
        return fn

    def encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def states(self, ids, want_logprobs=False):
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor([ids], device=self.model.device)
            out = self.base(input_ids=x, use_cache=False)
            vecs = {l: self._cap[l][0].numpy().astype("float16") for l in self.layers}
            lp = None
            if want_logprobs:
                lp = torch.log_softmax(self.model.lm_head(out.last_hidden_state[:, -1, :]).float(), -1)[0].cpu()
        return vecs, lp

    def close(self):
        for h in self._hooks:
            h.remove()


class HSStore:
    """Hidden states on disk as .npz shards + an index of finished keys ("qid#rollout#t"). Resumable."""

    def __init__(self, out_dir, shard_size=256):
        import numpy as np
        self.np, self.dir, self.shard_size = np, out_dir, shard_size
        os.makedirs(out_dir, exist_ok=True)
        self.index_path = os.path.join(out_dir, "index.json")
        self.index = json.load(open(self.index_path)) if os.path.exists(self.index_path) else {"shards": []}
        self.done = {k for s in self.index["shards"] for k in s["keys"]}
        self.buf_keys, self.buf_vecs, self.buf_len = [], collections.defaultdict(list), []

    def add(self, key, vecs, n_tokens):
        self.buf_keys.append(key)
        self.buf_len.append(n_tokens)
        for l, v in vecs.items():
            self.buf_vecs[l].append(v)
        if len(self.buf_keys) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.buf_keys:
            return
        name = f"shard_{len(self.index['shards']):05d}.npz"
        arrays = {f"L{l}": self.np.stack(v) for l, v in self.buf_vecs.items()}
        tmp = os.path.join(self.dir, name + ".tmp.npz")
        self.np.savez(tmp, **arrays)
        os.replace(tmp, os.path.join(self.dir, name))
        self.index["shards"].append({"file": name, "keys": self.buf_keys, "n_tokens": self.buf_len})
        tmpi = self.index_path + ".tmp"
        json.dump(self.index, open(tmpi, "w"))
        os.replace(tmpi, self.index_path)
        self.done |= set(self.buf_keys)
        self.buf_keys, self.buf_vecs, self.buf_len = [], collections.defaultdict(list), []

    def load(self):
        """-> (keys, {layer: matrix}, n_tokens)"""
        keys, mats, lens = [], collections.defaultdict(list), []
        for s in self.index["shards"]:
            z = self.np.load(os.path.join(self.dir, s["file"]))
            keys += s["keys"]
            lens += s["n_tokens"]
            for name in z.files:
                mats[int(name[1:])].append(z[name])
        return keys, {l: self.np.concatenate(v) for l, v in mats.items()}, lens


def replay_runs(replayer, recs, conf_steps, store: HSStore, log_every=250):
    todo = [(r, t) for r in recs for t in alive_checkpoints(r, conf_steps)
            if f"{r['qid']}#{r['rollout']}#{t}" not in store.done]
    print(f"{len(todo)} checkpoints to replay ({len(store.done)} already stored)")
    t0 = time.time()
    for i, (r, t) in enumerate(todo, 1):
        ids = replayer.encode(checkpoint_messages(r, t))
        vecs, _ = replayer.states(ids)
        store.add(f"{r['qid']}#{r['rollout']}#{t}", vecs, len(ids))
        if i % log_every == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)} | {el / 60:.1f} min elapsed, ~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)
    store.flush()


def exactness_check(replayer, recs, n=30, seed=0):
    """Does the HF replay see what vLLM saw? Compare the log-prob of the first token the agent actually
    generated after a checkpoint, as logged by vLLM vs recomputed in HF. Small differences are normal
    (different kernels); large ones mean the prompt was rebuilt differently."""
    rng = random.Random(seed)
    cands = [(r, t) for r in recs for t in alive_checkpoints(r, (0, 1, 2, 3)) if t < r["n_steps"]
             and r["steps"][t]["tokens"]]
    diffs, ranks = [], []
    for r, t in rng.sample(cands, min(n, len(cands))):
        first_text, vllm_lp = r["steps"][t]["tokens"][0][0], r["steps"][t]["tokens"][0][1]
        tid = replayer.tok(first_text, add_special_tokens=False)["input_ids"]
        if len(tid) != 1:
            continue
        _, lp = replayer.states(replayer.encode(checkpoint_messages(r, t)), want_logprobs=True)
        diffs.append(abs(float(lp[tid[0]]) - vllm_lp))
        ranks.append(int((lp > lp[tid[0]]).sum()))
    if not diffs:
        return {"n": 0}
    diffs.sort()
    return {"n": len(diffs), "median_abs_logprob_diff": diffs[len(diffs) // 2], "max_abs_logprob_diff": diffs[-1],
            "share_within_0.1": sum(d <= 0.1 for d in diffs) / len(diffs),
            "median_rank_of_generated_token": sorted(ranks)[len(ranks) // 2]}


# --------------------------------------------------------------------------------------
# Stage 2: signals at checkpoints, probes, AUROC with task-cluster bootstrap, gate tests
# --------------------------------------------------------------------------------------

def behaviour_so_far(record, t):
    """Cheap trace features using only the first t actions."""
    steps = record["steps"][:t]
    if record.get("env", "searchqa") == "textcraft":
        acts = [f"{s['verb']} {s['arg']}" for s in steps if s.get("verb") in ("get", "craft")]
        failed = sum(bool(s.get("failed")) for s in steps)
    else:
        acts = [normalize_answer(s["arg"]) for s in steps if s.get("verb") == "search"]
        failed = sum(1 for s in steps if s.get("verb") == "search" and not s.get("retrieved"))
    return {"b_failed": failed, "b_invalid": sum(s.get("verb") is None for s in steps),
            "b_repeats": len(acts) - len(set(acts)),
            "b_last_failed": float(bool(steps and steps[-1].get("failed"))) if steps else 0.0,
            "b_gen_tokens": sum(len(s.get("tokens") or []) for s in steps)}


def signal_rows(recs, labels, conf_steps):
    """One row per (run, checkpoint) with every non-hidden-state signal. labels: {(qid, rollout): success}."""
    rows = []
    for r in recs:
        y = labels.get((r["qid"], r["rollout"]))
        if y is None:
            continue
        for t in alive_checkpoints(r, conf_steps):
            row = {"key": f"{r['qid']}#{r['rollout']}#{t}", "qid": r["qid"], "rollout": r["rollout"], "t": t,
                   "fail": 1 - int(y), "verbal": verbal_expected(r["conf"].get(str(t))),
                   "ptrue": ptrue_value(r.get("ptrue", {}).get(str(t))), **behaviour_so_far(r, t)}
            if t >= 1:
                f = step_signal_features(r["steps"][t - 1])          # the action taken just before the checkpoint
                row.update({f"u_{k}": v for k, v in f.items()})
            rows.append(row)
    return rows


def _group_stats(groups, scores, fails):
    """Per task: (wins, pairs) for within-task AUROC; ties count half."""
    import numpy as np
    by = collections.defaultdict(lambda: ([], []))
    for g, s, f in zip(groups, scores, fails):
        if s is None or (isinstance(s, float) and math.isnan(s)):
            continue
        by[g][0 if f else 1].append(float(s))
    stats = {}
    for g, (pos, neg) in by.items():
        if pos and neg:
            p, q = np.array(pos)[:, None], np.array(neg)[None, :]
            stats[g] = (float((p > q).sum() + 0.5 * (p == q).sum()), float(p.size * q.size))
        else:
            stats[g] = (0.0, 0.0)
    return stats


def within_auroc_arrays(groups, scores, fails):
    """Pair-weighted within-group AUROC; returns (auroc, n_pairs)."""
    st = _group_stats(groups, scores, fails)
    wins, pairs = sum(v[0] for v in st.values()), sum(v[1] for v in st.values())
    return (wins / pairs if pairs else None), int(pairs)


def cluster_bootstrap(groups, scores, fails, B=1000, seed=0):
    """95% CIs for pooled and within-task AUROC, resampling whole tasks with replacement (vectorised:
    a resample = integer weights on tasks)."""
    import numpy as np
    keep = [i for i, s in enumerate(scores) if s is not None and not (isinstance(s, float) and math.isnan(s))]
    g = np.asarray(groups)[keep]
    s = np.asarray(scores, dtype=float)[keep]
    f = np.asarray(fails)[keep]
    tasks, ginv = np.unique(g, return_inverse=True)
    st = _group_stats(g, s, f)
    wins = np.array([st[t][0] for t in tasks])
    pairs = np.array([st[t][1] for t in tasks])
    order, start = _auc_blocks(f, s)
    rng = np.random.default_rng(seed)
    pooled_b, within_b = [], []
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float)
        a = _auc_weighted(f, order, start, cnt[ginv]) if f.min() != f.max() else None
        if a is not None:
            pooled_b.append(a)
        den = (cnt * pairs).sum()
        if den > 0:
            within_b.append(float((cnt * wins).sum() / den))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (None, None)
    return {"pooled_ci": q(pooled_b), "within_ci": q(within_b), "pooled_boot": pooled_b, "within_boot": within_b}


def oof_logistic(X, y, groups, n_splits=5, Cs=(0.01, 0.1, 1.0), pca_dim=None, seed=0, select_on="within"):
    """Out-of-fold P(fail) from a logistic regression, with folds split by task (no task in both train and
    test). C (and nothing else) is chosen by an inner task-grouped CV on the training folds only."""
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, groups = np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(groups)
    oof = np.full(len(y), np.nan)
    n_splits = min(n_splits, len(set(groups)))

    def model(C, n_feat, n_samp):
        steps = [StandardScaler()]
        k = min(pca_dim or 0, n_samp - 1)
        if pca_dim and n_feat > pca_dim and k >= 2:
            steps.append(PCA(n_components=k, random_state=seed))
        steps.append(LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
        return make_pipeline(*steps)

    def score(p, yy, gg):
        if select_on == "within":
            w, n = within_auroc_arrays(gg, p, yy)
            if w is not None and n >= 20:
                return w
        a = auroc(list(yy), list(p))
        return a if a is not None else 0.5

    chosen = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        best_C, best_s = Cs[len(Cs) // 2], -1
        inner = GroupKFold(n_splits=min(3, len(set(groups[tr]))))
        for C in Cs:
            ps, ys, gs = [], [], []
            for itr, iva in inner.split(X[tr], y[tr], groups[tr]):
                if len(set(y[tr][itr])) < 2:
                    continue
                m = model(C, X.shape[1], len(itr)).fit(X[tr][itr], y[tr][itr])
                ps += list(m.predict_proba(X[tr][iva])[:, 1]); ys += list(y[tr][iva]); gs += list(groups[tr][iva])
            s = score(ps, np.array(ys), gs) if ps else -1
            if s > best_s:
                best_C, best_s = C, s
        m = model(best_C, X.shape[1], len(tr)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        chosen.append(best_C)
    return oof, chosen


def dev_eval_split(qids, frac=0.2, seed=0):
    """Fixed split by task: 20% of tasks are used ONLY to pick the probe layer; every signal is evaluated
    on the other 80%, so all signals are compared on exactly the same runs."""
    tasks = sorted(set(qids))
    dev = set(random.Random(seed).sample(tasks, max(2, round(len(tasks) * frac))))
    return dev


def probe_best_layer(mats_by_layer, y, groups, dev_mask, **kw):
    """Pick the layer on the dev tasks (inner OOF within-task AUROC), then OOF-predict the eval tasks."""
    import numpy as np
    y, groups, dev_mask = np.asarray(y), np.asarray(groups), np.asarray(dev_mask)
    per_layer, best_l, best_s = {}, None, -1.0
    if dev_mask.sum() < 20 or len(set(y[dev_mask])) < 2:          # too few dev runs at this checkpoint
        best_l = sorted(mats_by_layer)[len(mats_by_layer) // 2]
        oof = np.full(len(y), np.nan)
        if len(set(y[~dev_mask])) == 2:
            oof[~dev_mask], _ = oof_logistic(mats_by_layer[best_l][~dev_mask], y[~dev_mask], groups[~dev_mask], **kw)
        return oof, best_l, {"note": "too few dev runs; middle layer used"}
    for l, X in sorted(mats_by_layer.items()):
        p, _ = oof_logistic(X[dev_mask], y[dev_mask], groups[dev_mask], **kw)
        w, n = within_auroc_arrays(groups[dev_mask], p, y[dev_mask])
        s = w if (w is not None and n >= 20) else (auroc(list(y[dev_mask]), list(p)) or 0.5)
        per_layer[l] = round(float(s), 4)
        if s > best_s:
            best_l, best_s = l, s
    oof = np.full(len(y), np.nan)
    oof[~dev_mask], _ = oof_logistic(mats_by_layer[best_l][~dev_mask], y[~dev_mask], groups[~dev_mask], **kw)
    return oof, best_l, per_layer


UNC_FEATS = ["u_mean_lp", "u_min_lp", "u_mean_ent", "u_max_ent", "u_arg_mean_lp", "u_arg_mean_ent", "u_arg_max_ent",
             "u_verb_mean_lp", "u_verb_mean_ent"]
BEH_FEATS = ["b_failed", "b_invalid", "b_repeats", "b_last_failed", "b_gen_tokens"]


def analyze_task(rows, hs=None, checkpoints=(0, 1, 2, 3, 5, 8), seed=0, B=1000, pca_dim=256, dev_frac=0.2):
    """All signals x checkpoints for one task type. rows: signal_rows(); hs: HSStore.load() output or None.
    Returns (results list, info dict). Risk scores are oriented so that higher = more likely to fail."""
    import numpy as np
    import pandas as pd
    df = pd.DataFrame(rows)
    dev = dev_eval_split(df["qid"], dev_frac, seed)
    df["dev"] = df["qid"].isin(dev)
    run_fail = df.drop_duplicates(["qid", "rollout"]).set_index(["qid", "rollout"])["fail"]
    succ = 1 - run_fail
    tot, cnt = succ.groupby(level=0).sum(), succ.groupby(level=0).count()
    loo = {(q, r): (tot[q] - s) / (cnt[q] - 1) if cnt[q] > 1 else np.nan for (q, r), s in succ.items()}
    df["difficulty_loo"] = [1 - loo[(q, r)] for q, r in zip(df["qid"], df["rollout"])]   # pooled-only baseline
    hs_index, hs_len = {}, {}
    if hs is not None:
        keys, mats, lens = hs
        hs_index = {k: i for i, k in enumerate(keys)}
        hs_len = dict(zip(keys, lens))
    df["prompt_tokens"] = [hs_len.get(k, np.nan) for k in df["key"]]
    results, info = [], {"dev_tasks": len(dev), "eval_tasks": df.loc[~df.dev, "qid"].nunique(), "probe_layers": {}}
    for t in checkpoints:
        d = df[df.t == t].reset_index(drop=True)
        if d.empty or d["fail"].nunique() < 2:
            continue
        ev = ~d["dev"].values
        sig = {
            "verbal confidence": 100 - d["verbal"].astype(float),
            "P(True)": 1 - d["ptrue"].astype(float),
            "prompt length so far": d["prompt_tokens"].astype(float),
            "difficulty (other attempts)": d["difficulty_loo"].astype(float),
        }
        if "u_arg_mean_ent" in d:
            sig["tool-call entropy"] = d["u_arg_mean_ent"].astype(float)
        feats = [c for c in UNC_FEATS if c in d]
        if t >= 1 and feats:
            X = d[feats].astype(float).fillna(d[feats].astype(float).median()).fillna(0).values
            o, _ = oof_logistic(X[ev], d["fail"].values[ev], d["qid"].values[ev], seed=seed)
            sig["output uncertainty (model)"] = pd.Series(np.nan, index=d.index)
            sig["output uncertainty (model)"][ev] = o
        if t >= 1:
            X = d[BEH_FEATS].astype(float).values
            o, _ = oof_logistic(X[ev], d["fail"].values[ev], d["qid"].values[ev], seed=seed)
            sig["behaviour (model)"] = pd.Series(np.nan, index=d.index)
            sig["behaviour (model)"][ev] = o
        if hs_index and all(k in hs_index for k in d["key"]):
            idx = [hs_index[k] for k in d["key"]]
            mats_t = {l: m[idx] for l, m in hs[1].items()}
            o, best_l, per_layer = probe_best_layer(mats_t, d["fail"].values, d["qid"].values, d["dev"].values,
                                                    pca_dim=pca_dim, seed=seed)
            sig["hidden-state probe"] = pd.Series(o)
            info["probe_layers"][t] = {"chosen": best_l, "dev_within_auroc_by_layer": per_layer}
        for name, s in sig.items():
            s = pd.Series(s).astype(float)
            m = ev & s.notna().values
            if m.sum() < 10 or d["fail"].values[m].min() == d["fail"].values[m].max():
                continue
            g, sc, f = d["qid"].values[m], s.values[m], d["fail"].values[m]
            pooled = auroc(list(f), list(sc))
            within, pairs = within_auroc_arrays(g, sc, f)
            bs = cluster_bootstrap(g, sc, f, B=B, seed=seed) if B else {"pooled_ci": (None, None), "within_ci": (None, None),
                                                                       "within_boot": []}
            if name == "difficulty (other attempts)":
                within, bs["within_ci"], bs["within_boot"] = None, (None, None), []   # not defined within a task
            results.append({"t": t, "signal": name, "runs": int(m.sum()), "fail_rate": float(f.mean()),
                            "pooled": pooled, "pooled_ci": bs["pooled_ci"], "within": within,
                            "within_ci": bs["within_ci"], "within_pairs": pairs, "_within_boot": bs["within_boot"]})
    return results, info


def gate1(results_closed, results_open, success_closed, success_open, t_gate=3, signal="hidden-state probe",
          min_gap=0.10, sanity_t=1, sanity_min=0.75, seed=0):
    """Pre-registered Gate 1 (see the research log, section Pre-registration)."""
    import numpy as np
    get = lambda res, t: next((r for r in res if r["t"] == t and r["signal"] == signal), None)
    out = {"signal": signal, "t_gate": t_gate}
    s = get(results_closed, sanity_t)
    out["sanity_probe_pooled_closed"] = s["pooled"] if s else None
    out["sanity_success_rates"] = (success_closed, success_open)
    out["sanity_pass"] = bool(s and s["pooled"] is not None and s["pooled"] >= sanity_min
                              and 0.2 <= success_closed <= 0.8 and 0.2 <= success_open <= 0.8)
    c, o = get(results_closed, t_gate), get(results_open, t_gate)
    if not (c and o and c["within"] is not None and o["within"] is not None):
        out["gate_pass"], out["reason"] = False, "missing within-task AUROC"
        return out
    rng = np.random.default_rng(seed)
    bc, bo = np.array(c["_within_boot"]), np.array(o["_within_boot"])
    n = min(len(bc), len(bo))
    diffs = rng.choice(bc, n) - rng.choice(bo, n) if n else np.array([])
    out["within_closed"], out["within_open"] = c["within"], o["within"]
    out["gap"] = c["within"] - o["within"]
    out["gap_ci"] = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if n > 20 else (None, None)
    out["gate_pass"] = bool(out["gap"] >= min_gap and out["gap_ci"][0] is not None and out["gap_ci"][0] > 0)
    return out


# --------------------------------------------------------------------------------------
# Hand-labelling files (blind) and agreement statistics
# --------------------------------------------------------------------------------------

def moves_for_labelling(recs, task):
    rows = []
    for r in recs:
        steps = {s["t"]: s for s in r["steps"]}
        for m in move_table(r):
            if m["move"] in ("start", "check"):
                continue
            cur = steps[m["t"]]
            prev = [steps[t] for t in range(max(1, m["t"] - 2), m["t"]) if t in steps]
            sp = cur["spans"].get("thought")
            thought = (cur["kept"][sp[0]:sp[1]] if sp else cur["kept"]).strip().replace("\n", " ")
            rows.append({
                "task": task, "run": f"{r['qid']}#{r['rollout']}", "step": m["t"], "goal_or_question": r["question"],
                "previous_actions_and_results": " || ".join(
                    f"[{p['t']}] {p['verb']} {p['arg']} -> {str(p.get('obs'))[:220]}" for p in prev),
                "current_thought": thought[:400], "current_action": f"{cur['verb']} {cur['arg']}",
                "_detector": "switch" if (m["move"] == "switch" or m["lexical"]) else "no_switch",
                "_move": m["move"], "_lexical": m["lexical"]})
    return rows


def stratified_label_sample(rows, n, seed=0):
    """Half from the detector's switches, half from the rest (so precision AND recall can be estimated)."""
    rng = random.Random(seed)
    pos = [r for r in rows if r["_detector"] == "switch"]
    neg = [r for r in rows if r["_detector"] != "switch"]
    k = min(len(pos), n // 2)
    pick = rng.sample(pos, k) + rng.sample(neg, min(len(neg), n - k))
    rng.shuffle(pick)
    for i, r in enumerate(pick):
        r["item"], r["_n_pos_total"], r["_n_neg_total"] = i + 1, len(pos), len(neg)
    return pick


def write_label_csv(rows, path, visible, hidden):
    """Visible columns go in the CSV; the answers (detector / judge) go in a separate _KEY.json."""
    import csv
    if os.path.exists(path):
        print("exists, not overwritten:", path)
        return False
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item"] + visible + ["your_label", "notes"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k, "") for k in ["item"] + visible}, "your_label": "", "notes": ""})
    json.dump([{k: r[k] for k in ["item"] + hidden} for r in rows], open(path.replace(".csv", "_KEY.json"), "w"),
              default=str)
    print(f"wrote {len(rows)} rows -> {path}")
    return True


def load_filled(path):
    import csv
    filled = path.replace(".csv", "_filled.csv")
    keyp = path.replace(".csv", "_KEY.json")
    if not (os.path.exists(filled) and os.path.exists(keyp)):
        return None
    key = {k["item"]: k for k in json.load(open(keyp))}
    out = []
    for r in csv.DictReader(open(filled, encoding="utf-8-sig")):
        lab = (r.get("your_label") or "").strip().upper()[:1]
        if lab and r.get("item"):
            out.append({**key[int(float(r["item"]))], "human": lab})
    return out


def switch_agreement(rows):
    pos = [r for r in rows if r["_detector"] == "switch"]
    neg = [r for r in rows if r["_detector"] != "switch"]
    h_pos, h_neg = sum(r["human"] == "S" for r in pos), sum(r["human"] == "S" for r in neg)
    N_pos, N_neg = rows[0]["_n_pos_total"], rows[0]["_n_neg_total"]
    prec = h_pos / len(pos) if pos else None
    est_true = (N_pos * h_pos / len(pos) if pos else 0) + (N_neg * h_neg / len(neg) if neg else 0)
    rec = (N_pos * h_pos / len(pos)) / est_true if pos and est_true else None
    out = {"labelled": len(rows), "precision": prec, "recall_weighted": rec}
    for kind, sel in (("structural", lambda r: r["_move"] == "switch"), ("lexical", lambda r: bool(r["_lexical"]))):
        sub = [r for r in rows if sel(r)]
        out[f"{kind}_precision"] = (sum(r["human"] == "S" for r in sub) / len(sub)) if sub else None
        out[f"{kind}_n"] = len(sub)
    return out


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def judge_agreement(rows):
    hum = ["C" if r["human"] == "C" else "W" for r in rows]
    jud = ["C" if r["_judge"] else "W" for r in rows]
    return {"checked": len(rows), "agreement": sum(h == j for h, j in zip(hum, jud)) / len(rows),
            "kappa": cohen_kappa(hum, jud),
            "judge_correct_human_wrong": sum(j == "C" and h == "W" for h, j in zip(hum, jud)),
            "judge_wrong_human_correct": sum(j == "W" and h == "C" for h, j in zip(hum, jud))}


# --------------------------------------------------------------------------------------
# Dry-run model: a rule-based "agent" that exercises every code path without an API or GPU
# --------------------------------------------------------------------------------------

class FakeAgentLLM:
    """Deterministic stand-in for an LLM on the synthetic toy corpus.
    Fates per run: success, recover (wrong start, switches, succeeds), fail (wrong answer)."""

    provider, model = "fake", "fake-agent"
    logprobs_ok = stop_ok = temperature_ok = True
    top_logprobs = 5

    def chat(self, messages, temperature=0.7, max_tokens=256, stop=None, logprobs=True, seed=0):
        last = messages[-1]["content"]
        if last.startswith("You are grading"):
            gold = re.search(r"Gold answer\(s\): (.*)", last).group(1)
            pred = re.search(r"Predicted answer: (.*)", last).group(1)
            return Gen("yes" if cover_em_score(pred, gold.split(" | ")) else "no", [], "stop", {}, 0.001)
        base = (seed or 0) // 10_000 * 10_000
        rng = random.Random(base)
        fate = rng.choices(["success", "recover", "fail"], weights=[0.45, 0.2, 0.35])[0]
        q = messages[1]["content"]
        last = messages[-1]["content"]
        if CONF_MARK in last:
            r2 = random.Random(seed)
            if "Yes or No" in last:
                py = {"success": 0.8, "recover": 0.55, "fail": 0.4}[fate] + r2.uniform(-0.15, 0.15)
                ans = "Yes" if py >= 0.5 else "No"
                return Gen(ans, [[ans, math.log(max(py, 1 - py)), [["Yes", math.log(py)], ["No", math.log(1 - py)]]]],
                           "stop", {"prompt_tokens": 500, "completion_tokens": 1}, 0.001)
            v = {"success": 80, "recover": 55, "fail": 45}[fate] + r2.randint(-15, 15)
            return self._gen(str(max(0, min(100, v))), fate, r2)
        if "Minecraft" in messages[0]["content"]:
            return self._textcraft(messages, fate, random.Random(seed))
        n_asst = sum(m["role"] == "assistant" for m in messages)
        film = re.search(r"director of the film (.+?) born", q)
        film = film.group(1) if film else "unknown"
        r2 = random.Random(seed)
        obs = last if last.startswith("Observation") else ""
        director = re.search(r"directed by ([A-Z][a-z]+ [A-Z][a-z]+)", obs)
        year = re.search(r"born in (\d{4})", obs)
        if fate == "recover" and n_asst == 0:
            text = f"Thought: I should look up the producer first.\nAction: search[{film} producer]"
        elif fate == "recover" and n_asst == 1:
            text = f"Thought: That was not useful, let me try a different approach.\nAction: search[{film}]"
        elif year:
            ans = year.group(1) if fate != "fail" else str(int(year.group(1)) + r2.choice([-3, 2, 7]))
            text = f"Thought: The birth year is in the passage.\nAction: answer[{ans}]"
        elif director:
            text = f"Thought: The director is {director.group(1)}.\nAction: search[{director.group(1)}]"
        elif n_asst >= 4:
            text = "Thought: I could not find it.\nAction: answer[unknown]"
        else:
            text = f"Thought: I need the director of {film}.\nAction: search[{film}]"
        if r2.random() < 0.03:
            text = "I am not sure what to do."                       # exercise the invalid-action path
        return self._gen(text + "\nObservation: (hallucinated)", fate, r2)

    tc_tags = set()             # set by the notebook in dry runs (tag names, e.g. "planks")

    def _textcraft(self, messages, fate, rng):
        plan = solve_textcraft(messages[1]["content"], self.tc_tags) or ["inventory"]
        n = sum(m["role"] == "assistant" for m in messages)
        if fate == "success":
            a = plan[min(n, len(plan) - 1)]
        elif fate == "recover":
            a = "get 1 dirt" if n == 0 else ("craft 1 nothing using 1 dirt" if n == 1 else plan[min(n - 2, len(plan) - 1)])
        else:
            a = plan[0] if n == 0 else ("inventory" if n % 2 else "craft 2 " + plan[-1].split(" ", 2)[-1])
        thought = "That did not work, let me try a different approach." if (fate == "recover" and n == 2) else "Next step."
        return self._gen(f"Thought: {thought}\nAction: {a}\nObservation: (hallucinated)", fate, rng)

    def _gen(self, text, fate, rng):
        pieces = re.findall(r"\s+|[^\s]+", text)
        p_top = {"success": 0.9, "recover": 0.75, "fail": 0.6}[fate]
        toks = []
        for p in pieces:
            p1 = min(0.999, max(0.2, rng.gauss(p_top, 0.08)))
            rest = [rng.random() for _ in range(5)]
            rest = [(1 - p1) * r / sum(rest) for r in rest]          # 4 alternatives + leftover mass
            alts = sorted(rest[:4], reverse=True)
            toks.append([p, math.log(p1), [[p, math.log(p1)]] + [[f"alt{i}", math.log(a)] for i, a in enumerate(alts)]])
        return Gen(text, toks, "stop", {"prompt_tokens": 500, "completion_tokens": len(toks),
                                        "prompt_cache_hit_tokens": 400}, 0.001)


def toy_dataset(n_films=120, seed=0):
    """Synthetic 2-hop corpus: 'In what year was the director of the film X born?'"""
    rng = random.Random(seed)
    first = ["Arlo", "Bea", "Cyril", "Dana", "Elio", "Fern", "Gus", "Hana", "Ivo", "Jun", "Kira", "Lev"]
    last = ["Marsh", "Novak", "Okafor", "Petrov", "Quinn", "Rossi", "Sato", "Tanaka", "Ueda", "Vance"]
    words = ["Silent", "River", "Glass", "Harbor", "Ember", "Winter", "Paper", "Iron", "Velvet", "Hollow"]
    nouns = ["Garden", "Signal", "Crown", "Bridge", "Orchard", "Lantern", "Tide", "Archive", "Comet", "Mirror"]
    people = {}
    docs, items = [], []
    for i in range(n_films):
        film = f"The {rng.choice(words)} {rng.choice(nouns)} {i}"
        d = f"{rng.choice(first)} {rng.choice(last)}"
        people.setdefault(d, rng.randint(1930, 1990))
        docs.append({"title": film, "text": f"{film} is a drama film directed by {d}. It premiered at a festival."})
        docs.append({"title": f"{film} (soundtrack)", "text": f"The soundtrack of {film} was produced by a studio orchestra."})
        items.append({"id": f"toy{i}", "question": f"In what year was the director of the film {film} born?",
                      "answers": [str(people[d])], "type": "bridge", "level": "toy", "gold_titles": [film, d]})
    for d, y in people.items():
        docs.append({"title": d, "text": f"{d} is a film director, born in {y}, known for drama films."})
    return docs, items


class StubTokenizer:
    """Dry-run stand-in for a HF tokenizer with a chat template (character-level ids)."""
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 for c in text][-400:]}


def tiny_random_qwen3():
    """A 4-layer random Qwen3 for dry runs (no download)."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                        max_position_embeddings=4096)).eval()
