# gzip + kNN (k=2) on SogouNews — 2026-11-03

Data: HF community-datasets/sogou_news parquet files at revision 99d1ad9f; text = title + " " + content
(as torchtext SogouNews; romanized pinyin). 450,000 train / 60,000 test, 5 classes (matches Table 1).
Test: random sample of 1,000 items (seed 0, indices in data/processed/sogou_test1000_seed0/test_sample_indices.npy)
scored against the FULL training set. No sampled test text occurs in train.
Code: src/fast_ncd.py, 10 workers. Interrupted after 3/5 chunks when the session ended (23:03) and resumed
from the saved chunks (23:11); about 72 min of compute in total.

| Subset | n | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|
| Full sample | 1,000 | 0.978 ± 0.009 | 0.974 ± 0.010 | 0.947 ± 0.014 | 0.955 ± 0.013 |

Macro-F1 equals accuracy to 3 decimals (balanced classes).

- Paper Table 5 value: VERIFY against the PDF (recalled as 0.975).
- Neighbours disagree for 6.2% of test items (lowest of all datasets); fair tie-breaking costs 2.7 points.
- Exact tie between 2nd and 3rd neighbour: 10.3%; the two original code paths differ by 0.4 points.
