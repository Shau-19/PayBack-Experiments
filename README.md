# PayBack-Experiments

Code and executed notebooks for the paper **"Do Agent Failure Monitors Pay for Themselves? PAYBACK: a Break-Even Framework for Early Stopping in LLM Agents"**.

The paper asks whether a monitor that stops or prunes failing LLM-agent attempts beats the best no-monitor policy at the same cost. Every notebook here was run on Google Colab, and each one is saved **with its outputs**, so the printed numbers and lock hashes can be checked without rerunning anything.

## What is in this repository

```
notebooks/   the nine notebooks behind the paper's numbers, in the order below
code/        helper modules the notebooks import
locks/       the pre-registration lock files (SHA-256 hashed before each test replay)
results/     the tables written by the E2 and final notebooks
```

## Notebooks, in pipeline order

| # | Notebook | What it does | Runtime |
|---|---|---|---|
| 1 | `agentfail_stage2_gate1.ipynb` | Gate 1 runs: Qwen3-4B on 250 TextCraft and 250 MuSiQue tasks, 8 attempts each, hidden states, LLM-judge check | GPU (T4) |
| 2 | `agentfail_week1_monitors_pay.ipynb` | Break-even theory, replay engine check, and the compact run tables that notebook 5 reads | CPU |
| 3 | `agentfail_week2_swe.ipynb` | SWE-agent trajectories (nebius/SWE-agent-trajectories), predictions locked before the eval replay | CPU |
| 4 | `agentfail_week3_live.ipynb` | Live paired A/B test of a P(True) prune monitor through an HTTP agent service, predictions locked before the live run | CPU + API |
| 5 | `agentfail_e2_reanalysis.ipynb` | Re-scores notebooks 2 and 3 against the final baseline (best no-monitor policy, step caps included) | CPU |
| 6 | `agentfail_e3_probe_runs.ipynb` | Study 3 runs on our TextCraft harness: 100 tasks x 16 runs, hidden states, exactness check | GPU |
| 7 | `agentfail_e3b_agentgym_runs.ipynb` | Study 3 runs in the AgentGym TextCraft environment (commit `3ef9235`, AgentEval test split) | GPU |
| 8 | `agentfail_e4_probes_breakeven.ipynb` | Probes, reproduction of Ruan et al.'s cascade, break-even theory, dev choices locked, test replay in three cost regimes | CPU |
| 9 | `agentfail_final_synthesis.ipynb` | Lock integrity checks, the paper's Study 3 tables and figures, and the theory checks | CPU |

**One saved run per notebook.** Notebooks 6, 7 and 8 were run once per setting by changing `MODEL_KEY`. The saved copies show one setting each:

- notebook 6: Llama-3.2-3B, our TextCraft;
- notebook 7: Qwen-2.5-7B, AgentGym (the corrected `r2` run);
- notebook 8: Qwen-2.5-7B, AgentGym.

The other settings used the same code with a different `MODEL_KEY`. Their lock files are in `locks/`.

**Post hoc analyses.** The last cells of notebooks 5 and 9 were added after all locks. They hold the dev-chosen frontier, the multiplicity corrections, the price-weighted cost regimes and the theory-versus-base-rate check, and the paper labels them post hoc.

## How to run

1. Copy the files in `code/` to Google Drive under `agentfail/code/`. Every notebook reads its helpers from there.
2. Open a notebook in Colab, set `DRY_RUN = False` (or `True` for a quick offline test), and run all cells. Each notebook installs what it needs in its setup cell and writes its outputs to `Drive/agentfail/<notebook folder>/`.
3. Add these in Colab Secrets where needed:
   - `HF_TOKEN` for Llama-3.2-3B (accept the licence on Hugging Face first);
   - `DEEPSEEK_API_KEY` for the LLM judge in notebook 1;
   - `OPENROUTER_API_KEY` (or `DEEPSEEK_API_KEY`) for notebook 4.

   No key is written in any notebook.
4. Run in the order of the table. Notebooks 6 and 7 must finish before notebook 8 for the same setting, and notebook 8 must finish for all four settings before notebook 9.

## Lock files

Each lock file holds the dev-set choices, and its SHA-256 was printed before any test task was replayed. Notebook 9 recomputes the four Study 3 hashes and stops if any of them differs.

| Setting | File | SHA-256 |
|---|---|---|
| Week 2, SWE-agent | `week2_predictions_20261211_1934.json` | `31c74dd6a7e73d17183f6b5d51cbcb577fc2a649ac83fc79920667991c0565b0` |
| Week 3, live A/B | `week3_predictions_20261212_1212.json` | `f219fb373f0c5860ad9be553a90f8bcf1a8bb0a95e28b44d0cfa7cda1af9e45e` |
| Study 3, Qwen-2.5-7B, our TextCraft | `e4_lock_qwen25_7b_20261213_0845.json` | `75571b27744d653b28bd682ebe768bff6d6462b045a4a43a6b76df751b48f367` |
| Study 3, Llama-3.2-3B, our TextCraft | `e4_lock_llama32_3b_20261213_0904.json` | `529af0eac5aa96cc3ac3a78a486dfb34fe8112bcf75ecb4085ebeb3d6465b21d` |
| Study 3, Llama-3.2-3B, AgentGym (pre-registered) | `e4_lock_llama32_3b_ag_20261214_1502.json` | `be658b390b2f194d66a3ca1d16da07f7794d5a164d49acd42b29c50c57c8ec5d` |
| Study 3, Qwen-2.5-7B, AgentGym (corrected) | `e4_lock_qwen25_7b_ag_20261214_1630.json` | `8ef8ebbabf8da7738eee4d04d5c66377c961dd2fc29c05a57ea1208193ebbbcb` |

**Deviations.** Three void lock files are kept in `locks/superseded/`:

- an empty first Week 2 lock (the parser read 0 agent actions, so nothing was locked);
- two identical Qwen-2.5-7B AgentGym locks (`21669d46...`), built on a run file that reached Drive incomplete (760 of 1,600 runs) and replaced by a fresh run (`r2`) and the corrected lock above.

No number in the paper comes from them. `locks/README.md` gives the details.

## Data sources

The data comes from public datasets and tools:

- MuSiQue (2- and 3-hop questions), retrieved over a BM25 index of HotpotQA and MuSiQue paragraphs.
- TextCraft, with recipes from the Minecraft 1.16.5 assets, as in ADaPT.
- AgentGym's TextCraft environment at commit `3ef9235` and the AgentEval TextCraft test split (Hugging Face `AgentGym/AgentEval`).
- nebius/SWE-agent-trajectories (CC-BY-4.0).

The raw run files and hidden states (about 750 MB per Study 3 setting) are too large for this repository and are not included.
