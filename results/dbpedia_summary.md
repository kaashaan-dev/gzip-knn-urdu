# gzip + kNN (k=2) on DBpedia — 2026-11-03

Data: HF fancyzhx/dbpedia_14 parquet files at revision 9abd46cf; text = title + " " + content (as torchtext DBpedia).
560,000 train / 70,000 test, 14 classes (matches Table 1). Test: random sample of 1,000 items (seed 0,
indices in data/processed/dbpedia_test1000_seed0/test_sample_indices.npy) scored against the FULL training set.
No sampled test text occurs in train. Code: src/fast_ncd.py, 10 workers, 15.4 min.

| Subset | n | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|
| Full sample | 1,000 | 0.974 ± 0.010 | 0.973 ± 0.010 | 0.939 ± 0.015 | 0.943 ± 0.014 |

Macro-F1: 0.973 / 0.972 / 0.936 / 0.941.

- Paper Table 3 value: VERIFY against the PDF (recalled as 0.976; would lie inside our 95% CI).
- Neighbours disagree for 8.1% of test items; fair tie-breaking costs 3.4 points (smallest drop so far).
- Exact tie between 2nd and 3rd neighbour: 18.8%.
