# Data

The inputs that the two CPU analysis notebooks read. With them, notebooks 5 and 9 re-run from this repository alone and rebuild every table in `results/e2/` and `results/final/`. See "Re-running the analysis" in the main README.

All files were copied unchanged from the Google Drive folders that the notebooks wrote them to.

## `study3/`: read by notebook 9 (`agentfail_final_synthesis.ipynb`)

| Files | What they hold |
|---|---|
| `compact_{setting}.pkl` (4) | One record per run (100 tasks x 16 runs = 1,600 per setting): outcome `y`, number of steps, total cost in each cost regime (`full`, `full_nc`, `full_gen`), cost up to each gate (`stop*`), cost of the P(True) and verbal checks (`check*`), and the free signals at each gate (`sig`, `surface`). Written by notebook 8. |
| `e4_replay_{setting}_{regime}.csv` (12) | The test-task replay of every policy configuration, one row per task and configuration: `qid`, `family`, `cfg`, `n`, `solved`, `cost`. Regimes: `cached`, `uncached`, `generated`. Written by notebook 8 after the lock. |
| `manifest_e3_{setting}_{id}.json` (4) | The run manifest for each setting: model, run file and its SHA-256, number of runs, success rate and the token-exactness check. Written by notebooks 6 and 7. |

Settings: `qwen25_7b` and `llama32_3b` (our TextCraft harness), `qwen25_7b_ag` and `llama32_3b_ag` (AgentGym). The `qwen25_7b_ag` files are from the corrected `r2` run (manifest `46db73`, run SHA-256 `c89b8a3a…`).

Probe A and probe B scores enter only through the replay tables. Re-training the probes needs the hidden states, which are not included (about 750 MB per setting).

## `e2/`: read by notebook 5 (`agentfail_e2_reanalysis.ipynb`)

| Files | What they hold |
|---|---|
| `week1/compact_textcraft.pkl`, `week1/compact_musique.pkl` | One record per run of the Gate 1 data (Qwen3-4B, 250 tasks x 8 runs per domain), in the same format as above. Written by notebook 2. |
| `week2/compact_swe_v3_500.pkl` | Per-run records for 500 SWE-bench instances from nebius/SWE-agent-trajectories (CC BY 4.0), for the 8B, 70B and 405B agents. Written by notebook 3. |
| `replays/e2_replay_{domain}_{regime}_v1.csv` (12) | The replay of every policy configuration for the six re-scored settings, cached and uncached. |

The `replays/` files are a cache: notebook 5 reads a replay file if it exists and recomputes it from the compact files if it does not.

## A note on the `.pkl` files

Loading a pickle can run code, so only load these files from this repository. They hold plain Python dicts, lists and numbers.
