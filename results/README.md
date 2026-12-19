# Results

Files as written by the notebooks on Google Drive, unchanged.

| Folder | Written by | Contents |
|---|---|---|
| `final/` | `agentfail_final_synthesis.ipynb` | Study 3 tables (`table1`-`table10`, CSV and LaTeX), the post hoc analysis tables (`table_major1_*` dev-chosen frontier, `table_major2_recount` multiplicity, `table_major4_prices` price-weighted regimes, `table_major5_theory_vs_replay`), the three figures (PNG and PDF) and `final_summary_*.json` |
| `e2/` | `agentfail_e2_reanalysis.ipynb` | Re-scored settings: tables 1-6, all results, and the post hoc `e2_major12_*` tables |
| `e4/` | `agentfail_e4_probes_breakeven.ipynb` | Locked test results for the four Study 3 settings. Each file's `lock_hash` matches its lock in `locks/` |
| `weeks/` | Week 1, 2 and 3 notebooks | Week 1 results, the Week 2 locked-replay results and the Week 3 live A/B result (its `pred_hash` matches the Week 3 lock) |

The per-task replay tables and per-run records that produce these files are in `data/`. The raw runs and hidden states are not included because of their size.
