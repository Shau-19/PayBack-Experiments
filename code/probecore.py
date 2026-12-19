"""probecore - Study 3 (E3): hidden states at the positions Ruan et al. (arXiv 2607.06503) probe.

One teacher-forced forward pass per finished run (the whole conversation) gives, for every round r:
  A[r]  the residual stream at the FINAL TOKEN OF THE AGENT'S ACTION in round r   (Ruan et al.'s position)
  B[r]  the residual stream at the decision point BEFORE action r+1                (Gate 1's position)
at a few layers. The same pass also gives an exactness check: the log-prob of the first token of each action,
recomputed here, against the log-prob vLLM logged when it generated that token.
"""
import bisect
import json
import os
import time

import agentcore as ac


class DryTokenizer:
    """Character-level stand-in for a fast HF tokenizer (dry runs only): chat template + offsets."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return "".join(f"<{m['role']}>\n{m['content']}" for m in messages) + ("<assistant>\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) % 1000 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def convert_ids_to_tokens(self, ids):
        return [chr(i) for i in ids]


def tiny_model(n_layers=4):
    """A random 4-layer model for dry runs (no download), long enough for whole TextCraft conversations."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                        max_position_embeddings=65536)).eval()


class ActionStateExtractor:
    """Teacher-forced pass over a finished run; keeps hidden states only at the positions asked for."""

    def __init__(self, model_name=None, layers=(7, 14, 20, 28), dtype="bfloat16", device="cuda",
                 model=None, tokenizer=None, template_kwargs=None):
        import torch
        self.torch = torch
        if model is None or tokenizer is None:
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
        self.layers = sorted({min(max(1, int(l)), n) for l in layers})         # 1-based: output of decoder layer l
        self.template_kwargs = template_kwargs or {}
        self._pos, self._cap = None, {}
        self._hooks = [self.base.layers[l - 1].register_forward_hook(self._hook(l)) for l in self.layers]

    def _hook(self, layer):
        def fn(module, inputs, output):
            h = output[0] if isinstance(output, (tuple, list)) else output
            self._cap[layer] = h[0, self._pos, :].detach().float().cpu()
        return fn

    def locate(self, messages, max_rounds, skip=0):
        """Token ids of the whole conversation + positions A[r], B[r] for r = 0..R-1 (R = rounds kept).
        skip = scripted assistant turns at the start that are not actions (AgentGym's "OK..." reply)."""
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **self.template_kwargs)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        ends = [e for _, e in offs]
        tok_at = lambda c: min(bisect.bisect_right(ends, c), len(ids) - 1)    # token whose span holds char c
        A, B, first, cur = [], [], [], 0
        for m in messages:
            if m["role"] != "assistant" or len(A) >= max_rounds:
                continue
            if skip:
                found = text.find(m["content"].strip(), cur)
                cur = found + len(m["content"].strip()) if found >= 0 else cur
                skip -= 1
                continue
            body = m["content"].strip()
            s = text.find(body, cur)
            if s < 0 or not body:
                break
            e = s + len(body)
            B.append(tok_at(s - 1))           # last token before the action = the decision point
            first.append(tok_at(s))           # first token of the action (for the exactness check)
            A.append(tok_at(e - 1))           # final token of the action
            cur = e
        return ids, A, B, first

    def extract(self, record, max_rounds=10, n_check=3):
        """-> {"A": {layer: (R, d) float16}, "B": {...}, "n_tokens", "rounds", "check": [(vllm_lp, hf_lp)...]}"""
        torch, np = self.torch, __import__("numpy")
        ids, A, B, first = self.locate(record["messages"], max_rounds, skip=record.get("n_scripted_assistant", 0))
        if not A:
            return None
        pos = A + B
        self._pos = torch.tensor(pos)
        with torch.no_grad():
            x = torch.tensor([ids], device=self.model.device)
            out = self.base(input_ids=x, use_cache=False)
            caps = {l: self._cap[l].numpy().astype("float16") for l in self.layers}
            check = []
            k = min(n_check, len(B))
            if k:                                         # log-prob of each action's first token, recomputed
                hb = out.last_hidden_state[0, torch.tensor(B[:k], device=self.model.device), :]
                lp = torch.log_softmax(self.model.lm_head(hb).float(), -1).cpu()
                for r in range(k):
                    toks = record["steps"][r].get("tokens") or []
                    if not toks:
                        continue
                    hf_tok = self.tok.convert_ids_to_tokens([ids[first[r]]])[0]
                    check.append({"r": r, "vllm_tok": toks[0][0], "hf_tok": hf_tok, "vllm_lp": toks[0][1],
                                  "hf_lp": float(lp[r, ids[first[r]]])})
        R = len(A)
        return {"A": {l: caps[l][:R] for l in self.layers}, "B": {l: caps[l][R:] for l in self.layers},
                "n_tokens": len(ids), "rounds": R, "check": check}

    def close(self):
        for h in self._hooks:
            h.remove()


def extract_runs(extractor, recs, store: "ac.HSStore", check_path, max_rounds=10, log_every=100):
    """Resumable: a run is done once its B#0 key is stored. Writes one exactness line per run to check_path."""
    todo = [r for r in recs if f"{r['qid']}#{r['rollout']}#B#0" not in store.done]
    print(f"{len(todo)} runs to extract ({len(recs) - len(todo)} already stored)")
    t0 = time.time()
    with open(check_path, "a") as cf:
        for i, r in enumerate(todo, 1):
            out = extractor.extract(r, max_rounds=max_rounds)
            if out is None:
                continue
            key = f"{r['qid']}#{r['rollout']}"
            for which in ("A", "B"):
                for j in range(out["rounds"]):
                    store.add(f"{key}#{which}#{j}", {l: v[j] for l, v in out[which].items()}, out["n_tokens"])
            cf.write(json.dumps({"key": key, "rounds": out["rounds"], "n_tokens": out["n_tokens"], "check": out["check"]}) + "\n")
            if i % log_every == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} | {el / 60:.1f} min elapsed, ~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)
                store.flush(); cf.flush()
    store.flush()


def exactness_summary(check_path):
    """How closely the teacher-forced pass reproduces what vLLM saw (same token, similar log-prob)."""
    same, diffs = [], []
    if not os.path.exists(check_path):
        return {"n": 0}
    for line in open(check_path):
        for c in json.loads(line)["check"]:
            match = c["hf_tok"].replace("Ġ", " ").replace("Ċ", "\n") == c["vllm_tok"] or c["hf_tok"] == c["vllm_tok"]
            same.append(match)
            if match:
                diffs.append(abs(c["hf_lp"] - c["vllm_lp"]))
    diffs.sort()
    return {"n": len(same), "same_token": sum(same) / max(len(same), 1),
            "median_abs_lp_diff": diffs[len(diffs) // 2] if diffs else None,
            "share_within_0.1": sum(d <= 0.1 for d in diffs) / max(len(diffs), 1) if diffs else None}
