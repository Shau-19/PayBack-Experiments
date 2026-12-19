"""e4core - Study 3, E4: probes and every other monitor on the E3 runs, under BREAKEVEN accounting.

Three parts:
  1. compact runs: outcome, per-step costs in 3 regimes, and every monitor signal at every gate
  2. probes: logistic regressions on hidden states (Ruan et al.'s recipe), cross-fitted by task
  3. Ruan et al.'s recall-controlled abort cascade (Clopper-Pearson gates + budget search), reproduced
Gate t = "after t actions": the run is still going at gate t iff t < n_steps.
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

ERROR_WORDS = ("error", "invalid", "fail")        # Ruan et al.'s surface-scorer keywords


# ----------------------------------------------------------------------------- 1. compact runs
def split_usage(rec):
    """usage list is in call order: [verbal, ptrue checks at t], agent call t, ..."""
    us, i, agent, check = rec["usage"], 0, {}, defaultdict(dict)
    for t in range(rec["n_steps"] + 1):
        if str(t) in rec.get("conf", {}):
            check[t]["verbal"] = us[i]; i += 1
            if str(t) in rec.get("ptrue", {}):
                check[t]["ptrue"] = us[i]; i += 1
        if t < rec["n_steps"]:
            agent[t] = us[i]; i += 1
    assert i == len(us), f"usage does not match the calls ({rec['qid']}, {rec['rollout']})"
    return agent, check


def verbal_expected(c):
    if not c or not c.get("tokens"):
        return c.get("value") if c else None
    tok0, num, den = c["tokens"][0], 0.0, 0.0
    for tok, lp in (tok0[2] or [[tok0[0], tok0[1]]]):
        s = tok.strip()
        if s.isdigit():
            v = c["value"] if tok == tok0[0] and c.get("value") is not None else (min(int(s), 100) if len(s) > 1 else int(s) * 10 + 5)
            num, den = num + math.exp(lp) * v, den + math.exp(lp)
    return num / den if den else c.get("value")


def ptrue_value(c):
    if not c or not c.get("tokens"):
        return None
    py = pn = 0.0
    for tok, lp in (c["tokens"][0][2] or [[c["tokens"][0][0], c["tokens"][0][1]]]):
        w = tok.strip().lower()
        py, pn = py + math.exp(lp) * (w == "yes"), pn + math.exp(lp) * (w == "no")
    return py / (py + pn) if py + pn else None


def trouble(rec, t):
    """failed actions + invalid lines + exact repeats in the first t actions (higher = worse); Week 1's signal."""
    steps = rec["steps"][:t]
    acts = [f"{s['verb']} {s['arg']}" for s in steps if s.get("verb") in ("get", "craft")]
    return sum(bool(s.get("failed")) for s in steps) + sum(s.get("verb") is None for s in steps) + len(acts) - len(set(acts))


def action_conf(step):
    """DeepConf-style token confidence of one action: mean over its tokens of -mean(top-k log-probs)."""
    vals = [-np.mean([lp for _, lp in tok[2]]) for tok in step.get("tokens") or [] if tok[2]]
    return float(np.mean(vals)) if vals else None


def action_lp(step):
    lps = [tok[1] for tok in step.get("tokens") or []]
    return float(np.mean(lps)) if lps else 0.0


def surface_features(rec, agent, t):
    """Ruan et al.'s 5 behaviour features at gate t: mean action log-prob (this round, earlier rounds),
    tokens generated this round, prefix length, earlier rounds whose feedback has an error word."""
    st = rec["steps"]
    cur = action_lp(st[t - 1])
    prev = float(np.mean([action_lp(s) for s in st[:t - 1]])) if t > 1 else cur
    n_gen = len(st[t - 1].get("tokens") or [])
    prefix = (agent[t].get("prompt_tokens") or 0) if t in agent else 0
    errs = sum(any(w in (s.get("obs") or "").lower() for w in ERROR_WORDS) for s in st[:t - 1])
    return [cur, prev, n_gen, prefix, errs]


def compact(rec, max_gate=20, check_steps=(1, 2, 3, 5)):
    """One run -> outcome, costs (cached '', uncached '_nc', generated-only '_gen') and signals per gate."""
    agent, check = split_usage(rec)
    P = lambda u: u.get("prompt_tokens") or 0
    C = lambda u: u.get("completion_tokens") or 0
    n = rec["n_steps"]
    last = agent.get(n - 1, {})
    x = {"qid": rec["qid"], "rollout": rec["rollout"], "y": int(bool(rec["success"])), "n_steps": n, "answer": None,
         "full": P(last) + C(last), "full_nc": sum(P(u) + C(u) for u in agent.values()),
         "full_gen": sum(C(u) for u in agent.values()),
         "stop": {}, "stop_nc": {}, "stop_gen": {}, "check": {}, "check_nc": {}, "check_gen": {},
         "sig": {}, "surface": {}}
    confs = [action_conf(s) for s in rec["steps"]]
    for t in range(1, min(n, max_gate + 1)):            # gates the run is still going at (t < n)
        x["stop"][t] = P(agent[t])                      # context after t actions (+ their observations)
        x["stop_nc"][t] = sum(P(agent[j]) + C(agent[j]) for j in range(t))
        x["stop_gen"][t] = sum(C(agent[j]) for j in range(t))
        cs = [c for c in confs[:t] if c is not None]
        sig = {"trouble": -trouble(rec, t), "tokconf": min(cs) if cs else None}
        if t in check_steps and t in check:
            sig["ptrue"] = ptrue_value(rec.get("ptrue", {}).get(str(t)))
            sig["verbal"] = verbal_expected(rec.get("conf", {}).get(str(t)))
            x["check"][t] = {s: max(P(u) - P(agent[t]), 0) + C(u) for s, u in check[t].items()}
            x["check_nc"][t] = {s: P(u) + C(u) for s, u in check[t].items()}
            x["check_gen"][t] = {s: C(u) for s, u in check[t].items()}
        x["sig"][t] = sig
        x["surface"][t] = surface_features(rec, agent, t)
    return x


# ----------------------------------------------------------------------------- 2. probes
def load_layer(hidden_dir, layer):
    """{key: vector} for one layer from an HSStore directory (keys 'qid#rollout#A|B#j')."""
    idx = json.load(open(os.path.join(hidden_dir, "index.json")))
    out = {}
    for s in idx["shards"]:
        z = np.load(os.path.join(hidden_dir, s["file"]))
        mat = z[f"L{layer}"]
        for k, v in zip(s["keys"], mat):
            out[k] = v
    return out


def gate_matrix(runs, H, t, pos):
    """Rows = runs still going at gate t. pos 'A' = final token of action t (Ruan et al.), 'B' = decision point after it."""
    keys, X, y, g = [], [], [], []
    for x in runs:
        if t not in x["stop"]:
            continue
        k = f"{x['qid']}#{x['rollout']}#" + (f"A#{t - 1}" if pos == "A" else f"B#{t}")
        if k in H:
            keys.append((x["qid"], x["rollout"])); X.append(H[k]); y.append(x["y"]); g.append(x["qid"])
    return keys, np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(g)


def _fit_predict(Xtr, ytr, Xte, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(set(ytr)) < 2:
        return np.full(len(Xte), float(np.mean(ytr)) if len(ytr) else 0.5)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def crossfit(X, y, groups, train_tasks=None, folds=5, seed=0, C=1.0):
    """P(success) for every row. Rows whose task is in train_tasks get out-of-fold scores (task-grouped,
    stratified k-fold); every other row is scored by a probe fit on all train_tasks rows.
    train_tasks=None: every task is a train task (Ruan et al.'s full cross-fitting)."""
    from sklearn.model_selection import StratifiedGroupKFold
    tr = np.ones(len(y), bool) if train_tasks is None else np.isin(groups, list(train_tasks))
    out = np.full(len(y), np.nan)
    idx = np.where(tr)[0]
    if len(idx) and len(set(y[idx])) > 1:
        k = min(folds, len(set(groups[idx])))
        for a, b in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X[idx], y[idx], groups[idx]):
            out[idx[b]] = _fit_predict(X[idx[a]], y[idx[a]], X[idx[b]], C)
    rest = np.where(~tr)[0]
    if len(rest):
        out[rest] = _fit_predict(X[idx], y[idx], X[rest], C)
    return out


# ----------------------------------------------------------------------------- 3. Ruan et al.'s cascade
T_GRID = (0.85, 0.90, 0.95, 0.98, 0.99, 1.0)


def cp_lower(k, n, alpha=0.05):
    from scipy.stats import beta
    return float(beta.ppf(alpha, k, n - k + 1)) if k > 0 else 0.0


def gate_threshold(succ_scores, target, alpha=0.05):
    """Abort when score < tau. The largest tau whose Clopper-Pearson lower bound on the share of successful
    calibration episodes kept (score >= tau) is still >= target. -inf = abort nothing."""
    s = np.sort(np.asarray(succ_scores, float))
    n, best = len(s), -np.inf
    if target >= 1.0 or n == 0:
        return best
    for i in range(n):
        if cp_lower(n - i, n, alpha) >= target:
            best = s[i]
        else:
            break
    return best


def cascade_inputs(runs, score, gates, regime="_gen"):
    """Arrays for a set of runs: score[e, r] (nan = run already over), y[e], remaining cost after gate r, total cost."""
    E, R = len(runs), len(gates)
    S, rem = np.full((E, R), np.nan), np.zeros((E, R))
    for e, x in enumerate(runs):
        full = x["full" + regime]
        for j, t in enumerate(gates):
            v = score.get((x["qid"], x["rollout"], t))
            if t in x["stop"] and v is not None:
                S[e, j] = v
                rem[e, j] = full - x["stop" + regime][t]
    y = np.array([x["y"] for x in runs])
    tot = np.array([x["full" + regime] for x in runs], float)
    return S, y, rem, tot


def tau_table(S, y, grid=T_GRID, alpha=0.05):
    """tau[r, j] from calibration runs: gate r, survival target grid[j], over successful runs alive at r."""
    R = S.shape[1]
    return np.array([[gate_threshold(S[(y == 1) & ~np.isnan(S[:, r]), r], g, alpha) for g in grid] for r in range(R)])


def search(S, y, rem, tot, tau, grid=T_GRID):
    """Every budget vector (len(grid)^R of them) on a run set -> (choices, recall, savings) arrays."""
    R, G = tau.shape
    alive = ~np.isnan(S)
    surv, saved = np.ones((1, len(y)), bool), np.zeros((1, len(y)), np.float32)
    for r in range(R):
        P = (~alive[:, r])[None, :] | (np.nan_to_num(S[:, r], nan=np.inf)[None, :] >= tau[r][:, None])   # (G, E) pass
        cut = surv[:, None, :] & ~P[None]
        saved = (saved[:, None, :] + cut * rem[:, r][None, None, :].astype(np.float32)).reshape(-1, len(y))
        surv = (surv[:, None, :] & P[None]).reshape(-1, len(y))
    pos = max(int((y == 1).sum()), 1)
    recall = (surv & (y == 1)[None]).sum(1) / pos
    savings = saved.sum(1) / max(tot.sum(), 1)
    choices = np.array(np.unravel_index(np.arange(G ** R), (G,) * R)).T          # row c = grid index per gate
    return choices, recall, savings


def pick(choices, recall, savings, target, kind="cascade", margin=0.02):
    """Ruan et al.'s rule: highest validation savings with validation recall >= target + margin.
    kind: 'cascade' (any vector), 'single' (one gate below 1.0), 'uniform' (same target at every gate)."""
    G = len(T_GRID)
    ok = recall >= target + margin
    if kind == "single":
        ok &= (choices != G - 1).sum(1) <= 1
    elif kind == "uniform":
        ok &= (choices == choices[:, :1]).all(1)
    if not ok.any():
        return np.full(choices.shape[1], G - 1)                                 # abstain: abort nothing
    i = np.where(ok)[0][np.argmax(savings[ok])]
    return choices[i]


def apply(S, y, rem, tot, tau, choice):
    """Recall, savings and the per-run abort gate (-1 = never aborted) for one budget vector."""
    E, R = S.shape
    gate = np.full(E, -1)
    for r in range(R):
        thr = tau[r, choice[r]]
        cut = (gate < 0) & ~np.isnan(S[:, r]) & (S[:, r] < thr)
        gate[cut] = r
    saved = sum(rem[e, gate[e]] for e in range(E) if gate[e] >= 0)
    pos = max(int((y == 1).sum()), 1)
    return float(((gate < 0) & (y == 1)).sum() / pos), float(saved / max(tot.sum(), 1)), gate


# ----------------------------------------------------------------------------- 4. replay helpers (any-mode)
def plain_any(att, n):
    """n of the task's attempts, all run to the end; success = any success. Exact average over all subsets."""
    N, s = len(att), sum(a["y"] for a in att)
    p_fail = math.comb(N - s, n) / math.comb(N, n) if n <= N - s else 0.0
    return 1 - p_fail, n * float(np.mean([a["full"] for a in att]))


def cap_policy(runs, T, regime=""):
    """One attempt, stopped at step T (no monitor). Success only if it finished within T actions."""
    res = []
    for x in runs:
        if x["n_steps"] <= T:
            res.append((x["y"], x["full" + regime]))
        else:
            res.append((0.0, x["stop" + regime].get(T, x["full" + regime])))
    return tuple(np.mean(res, axis=0))


def cascade_policy(runs, score, gates, taus, regime="", restart_N=0, rng=None, perms=20):
    """Ruan et al.'s abort cascade on one task. restart_N = 0: one attempt, aborted = failed.
    restart_N >= 1: after an abort start a fresh attempt; stop at the first success or N finished attempts."""
    def outcome(x):
        for t, thr in zip(gates, taus):
            v = score.get((x["qid"], x["rollout"], t))
            if t in x["stop"] and v is not None and v < thr:
                return False, x["stop" + regime][t]
        return True, x["full" + regime]
    if restart_N == 0:
        res = []
        for x in runs:
            ok, c = outcome(x)
            res.append((x["y"] if ok else 0.0, c))
        return tuple(np.mean(res, axis=0))
    res = []
    for _ in range(perms):
        done, cost, win = 0, 0.0, 0.0
        for i in rng.permutation(len(runs)):
            ok, c = outcome(runs[i])
            cost += c
            if ok:
                done += 1
                if runs[i]["y"]:
                    win = 1.0
                    break
                if done == restart_N:
                    break
        res.append((win, cost))
    return tuple(np.mean(res, axis=0))


def sequential_any(att, n, rng, perms=200):
    """n attempts one after another, stopping at the first success (no monitor)."""
    res = []
    for _ in range(perms):
        cost, win = 0.0, 0.0
        for i in rng.permutation(len(att))[:n]:
            cost += att[i]["full"]
            if att[i]["y"]:
                win = 1.0
                break
        res.append((win, cost))
    return tuple(np.mean(res, axis=0))


# ----------------------------------------------------------------------------- 5. the no-monitor frontier
def upper_hull(xs, ys):
    """Upper concave envelope of (cost, success) points, cut at the best success (flat beyond it).
    Mixing two policies at random reaches any point on a segment, so this is the best no-monitor curve."""
    h = []
    for p in sorted(zip(xs, ys)):
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0:
            h.pop()
        h.append(p)
    k = int(np.argmax([q[1] for q in h]))
    return np.array([q[0] for q in h[:k + 1]]), np.array([q[1] for q in h[:k + 1]])


def frontier_gains(d, family, bases, tasks, W):
    """Gain of every config of `family` over the frontier of all `bases` policies, per bootstrap weighting
    of the tasks (row 0 = real data). Beyond the frontier's last point the curve is flat, never missing."""
    pol = d[d.family == family]
    Pc, Ps = (pol.pivot(index="qid", columns="cfg", values=v).loc[tasks].values for v in ("cost", "solved"))
    Bc, Bs = [], []
    for b in bases:
        base = d[d.family == b]
        Bc.append(base.pivot(index="qid", columns="n", values="cost").loc[tasks].values)
        Bs.append(base.pivot(index="qid", columns="n", values="solved").loc[tasks].values)
    Bc, Bs = np.hstack(Bc), np.hstack(Bs)
    bc, bs, pc, ps = W @ Bc, W @ Bs, W @ Pc, W @ Ps
    G = np.empty(pc.shape)
    for b in range(len(W)):
        hx, hy = upper_hull(np.r_[0.0, bc[b]], np.r_[0.0, bs[b]])
        G[b] = ps[b] - np.interp(pc[b], hx, hy)
    cfgs = pol.pivot(index="qid", columns="cfg", values="cost").columns
    return G, pc[0], ps[0], cfgs


def plaincap_any(runs, n, T, regime=""):
    """n attempts in parallel, each stopped at step T (no monitor). Exact over all subsets."""
    N = len(runs)
    s = sum(1 for x in runs if x["y"] and x["n_steps"] <= T)
    p_fail = math.comb(N - s, n) / math.comb(N, n) if n <= N - s else 0.0
    each = [x["full" + regime] if x["n_steps"] <= T else x["stop" + regime].get(T, x["full" + regime]) for x in runs]
    return 1 - p_fail, n * float(np.mean(each))


def seqcap_any(runs, n, T, rng, regime="", perms=100):
    """Attempts one after another, each stopped at step T if not done (no monitor); stop at the first success."""
    res = []
    for _ in range(perms):
        cost, win = 0.0, 0.0
        for i in rng.permutation(len(runs))[:n]:
            x = runs[i]
            if x["n_steps"] <= T:
                cost += x["full" + regime]
                if x["y"]:
                    win = 1.0
                    break
            else:
                cost += x["stop" + regime].get(T, x["full" + regime])
        res.append((win, cost))
    return tuple(np.mean(res, axis=0))
