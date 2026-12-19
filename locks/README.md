# Lock files

Each file holds the choices fixed on dev data. Its SHA-256 was printed and recorded before any test task was replayed (or, for Week 3, before the live run). `agentfail_final_synthesis.ipynb` recomputes the four Study 3 hashes and stops if one differs.

| File | SHA-256 |
|---|---|
| `week2_predictions_20261211_1934.json` | `31c74dd6a7e73d17183f6b5d51cbcb577fc2a649ac83fc79920667991c0565b0` |
| `week3_predictions_20261212_1212.json` | `f219fb373f0c5860ad9be553a90f8bcf1a8bb0a95e28b44d0cfa7cda1af9e45e` |
| `e4_lock_qwen25_7b_20261213_0845.json` | `75571b27744d653b28bd682ebe768bff6d6462b045a4a43a6b76df751b48f367` |
| `e4_lock_llama32_3b_20261213_0904.json` | `529af0eac5aa96cc3ac3a78a486dfb34fe8112bcf75ecb4085ebeb3d6465b21d` |
| `e4_lock_llama32_3b_ag_20261214_1502.json` | `be658b390b2f194d66a3ca1d16da07f7794d5a164d49acd42b29c50c57c8ec5d` |
| `e4_lock_qwen25_7b_ag_20261214_1630.json` | `8ef8ebbabf8da7738eee4d04d5c66377c961dd2fc29c05a57ea1208193ebbbcb` |

To check a file: `sha256sum <file>` (Linux), `shasum -a 256 <file>` (macOS) or `Get-FileHash <file>` (Windows PowerShell).

## superseded/

These files were void, and no number in the paper comes from them. They are kept so that every lock ever written is on record.

- `week2_predictions_20261211_1924.json` (`da08f526...`): the first Week 2 run read 0 agent actions because of a role-name mismatch in the parser. Its predictions list is empty, so nothing was locked and no signal information was seen. The real lock is the 19:34 file above.
- `e4_lock_qwen25_7b_ag_20261214_1419.json` and `e4_lock_qwen25_7b_ag_20261214_1535.json` (both `21669d46...`, identical content): built on a Qwen-2.5-7B AgentGym run file that reached Drive incomplete (760 of 1,600 runs). This was replaced by a fresh run (`r2`) and the 16:30 lock above.
