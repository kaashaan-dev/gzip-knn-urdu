# gzip + kNN (k=2) on Swahili News — 2026-11-03

Data: HF community-datasets/swahili_news parquet files at revision e1bae765 (sha256s in
data/raw/swahili/SHA256SUMS), text column only (as npc_gzip load_swahili). 22,207 train / 7,338 test,
6 classes (matches Table 1). One empty train text (kept, as in the paper). 34 test texts occur in train.
Code: unmodified main_text.py `--dataset custom --record`. Recording pass: 64.3 min; distance files 1.2 GB.

| Subset | n | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|
| Full | 7,338 | 0.928 ± 0.006 | 0.928 ± 0.006 | 0.841 ± 0.008 | 0.849 ± 0.008 |
| Dedup | 7,304 | 0.928 ± 0.006 | 0.928 ± 0.006 | 0.840 ± 0.008 | 0.848 ± 0.008 |

Macro-F1 (full): 0.885 / 0.883 / 0.746 / 0.754.

- Paper Table 5 value: VERIFY against the PDF (recalled as 0.927).
- The two nearest neighbours disagree for 18.9% of test items; fair tie-breaking costs 8.7 points.
