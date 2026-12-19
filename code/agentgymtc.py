"""agentgymtc - Study 3, E3b: Ruan et al.'s TextCraft setting, using AgentGym's own code.

Environment: AgentGym's agentenv-textcraft TextCraftEnv + CraftingTree, unmodified, at a pinned commit.
Tasks: the AgentEval TextCraft test split (100 item ids 'textcraft_N'; N is AgentGym's data_idx).
Protocol (AgentGym's TextCraftEnvClient + controller): no system message; [user: instruction,
assistant: "OK...", user: observation]; the whole response is kept in history; the action is the text
after 'Action:' with AgentGym's regex and character filter; more than one 'Action:' -> their error
message; episode ends on the goal reward or after 20 rounds. Temperature 1.0 (Ruan et al.).
Added (forked, never in the agent's history): verbal confidence and P(True) at fixed steps, as in E3.
"""
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import agentcore as ac

AG_COMMIT = "3ef9235d23e68e7c2920c5422ad957dc8ced5c6c"
INSTRUCTION = ('You are given few useful crafting recipes to craft items in Minecraft. Crafting commands are of the format '
               '"craft [target object] using [input ingredients]".\nEvery round I will give you an observation, you have to '
               'respond an action based on the state and instruction. You can "get" an object (ingredients) from the '
               'inventory or the environment, look-up the game inventory by "inventory", or "craft" (target) using any of '
               'the crafting commands.\nYour output must strictly follow this format:"Thought:\nyour thoughts.\n\nAction:\n'
               'your next action"\n\nReminder: \n1. Always specify the quantity when using "get" and "craft" commands. - '
               'Example of get: get 1 lapis lazuli - Example1 of craft: craft 1 blue dye using 1 lapis lazuli - Example2 '
               'of craft: craft 1 golden carrot using 8 gold nugget, 1 carrot\n2. When using "get" command, do not specify '
               'whether the item comes from the inventory or the environment.\n3. You can use ONLY crafting commands '
               'provided, do not use your own crafting commands. However, if the crafting command uses a generic '
               'ingredient like "planks", you can use special types of the same ingredient e.g. "dark oak planks" in the '
               'command instead.\n\n')
OK_REPLY = "OK. I'll follow your instructions and try my best to solve the task."
MULTI_ACTION = "Error: Only one 'Action' is allowed per response. Please adjust your response."
TASK_PHRASE = "crafting the goal item successfully"          # same P(True) / verbal question as Gate 1 and E3
FAILED_PREFIX = ("Could not", "Wrong item format", "Error:")

_reset_lock = threading.Lock()                                # AgentGym's reset re-seeds the global `random`


def load_agentgym(repo_dir):
    """AgentGym's own TextCraftEnv class and CraftingTree (recipes bundled with the repo)."""
    import os
    pkg = f"{repo_dir}/agentenv-textcraft"
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    here = os.getcwd()
    os.chdir(pkg)                       # the package's __init__ builds its server with a relative recipes path
    try:
        from agentenv_textcraft.crafting_tree import CraftingTree
        from agentenv_textcraft.environment import TextCraftEnv
    finally:
        os.chdir(here)
    return TextCraftEnv, CraftingTree(minecraft_dir=f"{pkg}/agentenv_textcraft/")


def parse_action(text):
    """AgentGym's TextCraftEnvClient.step parsing, verbatim: -> (action, more_than_one_action)."""
    found = re.findall(r"Action:\s*(.*?)(?=\n|$)", text, re.DOTALL)
    if len(found) > 1:
        return None, True
    a = found[-1] if found else ""
    a = re.sub(r"[^A-Za-z0-9, ]+", "", a)
    return " ".join(a.split()).strip(), False


def verb_arg(action):
    head, _, rest = (action or "").partition(" ")
    return (head, rest) if head in ("get", "craft", "inventory") else (None, action or "")


def run_episode_ag(llm, EnvCls, tree, item, rollout, cfg, model_tag="", max_tokens=1024):
    """One AgentGym TextCraft episode. Record format matches agentcore.run_episode (E4 reads both)."""
    base = ac.stable_seed(item["id"], rollout, cfg.seed, model_tag)
    env = EnvCls(crafting_tree=tree, commands=None, goal=None)
    with _reset_lock:
        obs0, _ = env.reset(data_idx=item["data_idx"])
    messages = [{"role": "user", "content": INSTRUCTION}, {"role": "assistant", "content": OK_REPLY},
                {"role": "user", "content": obs0}]
    steps, conf, ptrue, usage_all = [], {}, {}, []
    stop_reason, done, t0 = "max_steps", False, time.time()
    for t in range(cfg.max_steps):
        if t in cfg.conf_steps:
            for key, fn, store in (("conf", ac.ask_confidence, conf), ("ptrue", ac.ask_ptrue, ptrue)):
                if key == "ptrue" and not cfg.ptrue:
                    continue
                c = fn(llm, messages, seed=base + (5000 if key == "conf" else 7000) + t, task=TASK_PHRASE)
                store[str(t)] = c
                usage_all.append(c["usage"])
        try:
            g = llm.chat(messages, temperature=cfg.temperature, max_tokens=max_tokens, stop=None, logprobs=True, seed=base + t)
        except Exception as e:
            if not ac._is_context_error(e):
                raise
            stop_reason = "context_limit"
            break
        usage_all.append(g.usage)
        action, multi = parse_action(g.text)
        verb, arg = verb_arg(action)
        if multi:
            obs, reward, terminated = MULTI_ACTION, 0, False
        else:
            obs, reward, terminated, _, _ = env.step(action)
        steps.append({"t": t + 1, "raw": g.text[:2000], "kept": g.text, "action": action, "verb": verb, "arg": arg,
                      "multi_action": multi, "finish": g.finish_reason, "tokens": g.tokens,
                      "failed": obs.startswith(FAILED_PREFIX), "obs": obs, "latency": round(g.latency, 3)})
        messages.append({"role": "assistant", "content": g.text})
        if terminated:
            done, stop_reason = True, "crafted_goal"
            break
        messages.append({"role": "user", "content": obs})
    return {"status": "ok", "env": "textcraft_agentgym", "qid": item["id"], "rollout": rollout, "model": model_tag,
            "data_idx": item["data_idx"], "goal": getattr(env, "goal", None), "stop_reason": stop_reason,
            "n_steps": len(steps), "steps": steps, "conf": conf, "ptrue": ptrue, "messages": messages,
            "n_scripted_assistant": 1, "usage": usage_all, "seconds": round(time.time() - t0, 2),
            "cfg": cfg.__dict__.copy(), "success": int(done), "agentgym_commit": AG_COMMIT}


def run_many_ag(llm, EnvCls, tree, items, rollouts, cfg, store, model_tag, workers=32, log_every=100, max_tokens=1024):
    """agentcore.run_many with the AgentGym episode (resumable, errors retried on the next call)."""
    todo = [(it, r) for it in items for r in range(rollouts) if (it["id"], r) not in store.done]
    total = len(todo)
    print(f"[{model_tag}] {total} runs to do ({len(items) * rollouts - total} already done)")
    if not total:
        return
    t0, n, n_ok, n_succ = time.time(), 0, 0, 0

    def job(it, r):
        try:
            return run_episode_ag(llm, EnvCls, tree, it, r, cfg, model_tag, max_tokens)
        except Exception as e:
            return {"status": "error", "qid": it["id"], "rollout": r, "model": model_tag, "error": f"{type(e).__name__}: {str(e)[:300]}"}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(job, it, r) for it, r in todo]):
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


class DryAG:
    """Dry runs only: lets agentcore's fake agent read AgentGym-format conversations."""

    def __init__(self, fake):
        self.fake = fake

    def chat(self, messages, **kw):
        return self.fake.chat([messages[0]] + messages[2:], **kw)
