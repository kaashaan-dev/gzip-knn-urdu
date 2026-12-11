# gzip + kNN (k=2) on AG News — 2026-11-03

Data: HF fancyzhx/ag_news parquet files at revision eb185aad (sha256s in data/raw/ag_news/SHA256SUMS);
"text" = title + " " + description (as torchtext AG_NEWS). 120,000 train / 7,600 test, 4 balanced classes
(matches Table 1). 1 test text occurs in train. Full test set (no sampling).
Code: src/fast_ncd.py (verified bitwise against the original code on 5 datasets), 10 workers, 21.5 min; 13 MB output.

| Subset | n | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|
| Full | 7,600 | 0.936 ± 0.005 | 0.937 ± 0.005 | 0.863 ± 0.008 | 0.875 ± 0.007 |
| Dedup | 7,599 | 0.936 ± 0.005 | 0.937 ± 0.005 | 0.863 ± 0.008 | 0.875 ± 0.007 |

Macro-F1 equals accuracy to 3 decimals (balanced classes).

- Paper Table 3 value: VERIFY against the PDF (recalled as 0.937).
- Neighbours disagree for 16.6% of test items; fair tie-breaking costs 7.4 points.
- Exact tie between 2nd and 3rd neighbour: 13.6% of test items.
