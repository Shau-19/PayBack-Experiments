# PayBack-Experiments

Code and executed notebooks for the paper **"Do Agent Failure Monitors Pay for Themselves? PAYBACK: a Break-Even Framework for Early Stopping in LLM Agents"**.

The paper asks whether a monitor that stops or prunes failing LLM-agent attempts beats the best no-monitor policy at the same cost. Every notebook here was run on Google Colab, and each one is saved **with its outputs**, so the printed numbers and lock hashes can be checked without rerunning anything. The analysis notebooks (5 and 9) can also be re-run on a CPU from this repository alone; see [Re-running the analysis](#re-running-the-analysis).

## What is in this repository

```
notebooks/   the nine notebooks behind the paper's numbers, in the order below
code/        helper modules the notebooks import
locks/       the pre-registration lock files (SHA-256 hashed before each test replay)
data/        the per-run records and replay tables that notebooks 5 and 9 read (about 90 MB)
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

**Post hoc analyses.** The last cells of notebooks 5 and 9 were added after all locks, and the paper labels their results post hoc. Their titles number the points of a pre-submission review ("Major 1", "Major 2", ...); point 3 needed no new analysis, so there is no "Major 3" cell.

| Notebook | Cell title starts with | What it adds | Paper |
|---|---|---|---|
| 5 | `Majors 1 + 2 for the six re-scored settings` | Dev-chosen frontier, corrected counts and smallest detectable gain for the re-scored settings | 6.4 |
| 9 | `Major 1 check` | The locked frontier compared with a frontier chosen on dev tasks only | 3.4, 6.2 |
| 9 | `Major 2` | Counts in every cost regime, uncorrected and with BH and Holm corrections; smallest detectable gain; 90% intervals for H2 and H5 | 3.7, 6.5 |
| 9 | `Major 4` | Price-weighted costs (DeepSeek V4-Flash prices, and output at 5 times the input) | 3.5, 6.3 |
| 9 | `f = share of a run's cost` | The share of a run's cost spent by each gate, per cost regime | 6.3 |
| 9 | `Major 5` | Theory verdicts compared with the locked replay and with always guessing "does not pay" | 4.6 |

**One change after the Colab run.** In notebook 9, the `f = share of a run's cost` cell uses `PRICES`, which the `Major 4` cell defines. The two cells are now in the order they were run, so "Run all" works. No code or output changed.

## Re-running the analysis

Notebooks 5 and 9 need only a CPU and the files in this repository. Each takes about a minute.

```bash
pip install numpy pandas scipy scikit-learn matplotlib jupyter
W=$PWD/work; mkdir -p $W/e4 $W/e3 $W/final $W/e2

# Notebook 9: Study 3 tables and figures, theory checks, post hoc analyses
cp locks/e4_lock_*.json results/e4/*.json data/study3/compact_*.pkl data/study3/e4_replay_*.csv $W/e4/
cp data/study3/manifest_e3_*.json $W/e3/
AGENTFAIL_E4_DIR=$W/e4 AGENTFAIL_E3_DIR=$W/e3 AGENTFAIL_FINAL_OUT=$W/final AGENTFAIL_CODE=$PWD/code \
  jupyter nbconvert --to notebook --execute notebooks/agentfail_final_synthesis.ipynb --output-dir $W

# Notebook 5: the re-scored Week 1 and Week 2 settings
cp data/e2/replays/*.csv $W/e2/    # optional: without them the notebook recomputes identical replays (about 2 min)
AGENTFAIL_W1_DIR=$PWD/data/e2/week1 AGENTFAIL_W2_DIR=$PWD/data/e2/week2 AGENTFAIL_E2_OUT=$W/e2 AGENTFAIL_CODE=$PWD/code \
  jupyter nbconvert --to notebook --execute notebooks/agentfail_e2_reanalysis.ipynb --output-dir $W
```

Notebook 9 first checks that the four lock hashes match the table below and that the saved replays reproduce every locked result (largest difference 0.00005). The CSV and LaTeX tables it writes to `work/final/` match `results/final/` byte for byte, and the tables notebook 5 writes to `work/e2/` match `results/e2/`.

## Running the full pipeline on Colab

1. Copy the files in `code/` to Google Drive under `agentfail/code/`. Every notebook reads its helpers from there.
2. Open a notebook in Colab, set `DRY_RUN = False` (or `True` for a quick offline test), and run all cells. Each notebook installs what it needs in its setup cell and writes its outputs to `Drive/agentfail/<notebook folder>/`.
3. Add these in Colab Secrets where needed:
   - `HF_TOKEN` for Llama-3.2-3B (accept the licence on Hugging Face first);
   - `DEEPSEEK_API_KEY` for the LLM judge in notebook 1;
   - `OPENROUTER_API_KEY` (or `DEEPSEEK_API_KEY`) for notebook 4.

   No key is written in any notebook.
4. Run in the order of the table. Notebooks 6 and 7 must finish before notebook 8 for the same setting, and notebook 8 must finish for all four settings before notebook 9.

## Software versions

The notebooks install their packages without pinned versions. The GPU runs (notebooks 1, 6 and 7) used vLLM in float16 on Colab T4, L4 and A100 GPUs in December 2026; the exact vLLM, PyTorch and Transformers versions were not recorded. As a check on the serving stack, each Study 3 setting compares the first generated token after a checkpoint and its log-probability, as logged by vLLM, with a Transformers re-computation: the token was the same in 100% of checks (4,618 to 4,800 per setting), with median log-probability differences of 1e-5 to 4e-5 (the `exactness` field of each manifest in `data/study3/`).

The CPU re-run above was done on 19 December 2026 with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9 and Matplotlib 3.11.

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

`data/` holds the per-run records and replay tables that the analysis reads (see `data/README.md`). The raw run files (about 160–280 MB each) and the hidden states (about 750 MB per Study 3 setting) are too large for this repository and are not included; they are needed only to re-train the probes or redo the rollouts.
