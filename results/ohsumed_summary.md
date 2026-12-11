# gzip + kNN (k=2) on Ohsumed — 2026-11-03

Data: text_gcn flat Ohsumed (commit 9622236), 3,357 train / 4,043 test, 23 classes (matches Table 1).
Zero test texts occur in train, so dedup = full. Code: unmodified main_text.py, `--dataset custom`.

| | Accuracy | Macro-F1 |
|---|---|---|
| Original code, direct run (`--para`) | 0.484 | – |
| Original code, recorded + `--score` | 0.484 ± 0.015 (authors' scorer: 0.483552, ours identical) | 0.367 |
| Fair random tie-breaking | 0.333 ± 0.015 | 0.226 |
| k=1 | 0.363 ± 0.015 | 0.261 |

- Paper Table 3 value: 0.521 — NOT reproduced (4.8 standard errors below).
- Per-file check (2026-11-03): unmodified main_text.py `--dataset Ohsumed_single` on text_gcn's
  data/ohsumed_single_23 (sparse clone, commit 9622236, newlines inside documents kept) gives 0.4848 (--score),
  0.3317 (--score --random). Data matches Table 1 exactly (mean 1,273.2 chars over 7,400 docs). So the flat-file
  conversion is not the cause. Results in results/ohsumed_folder/.
- The two nearest neighbours disagree for 74.3% of test items, so optimistic tie-breaking inflates accuracy by 15 points.
- Exact 2nd/3rd distance ties: 428/4043; the direct and recorded paths agree to 3 decimals here.
- Wall time: ~2 min 50 s per full pass.
