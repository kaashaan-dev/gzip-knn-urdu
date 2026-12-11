# gzip + kNN (k=2) on YahooAnswers — 2026-11-03

Data: HF community-datasets/yahoo_answers_topics parquet files at revision 6652a1e7; text = question title +
" " + question content + " " + best answer (as torchtext YahooAnswers). 1,400,000 train / 60,000 test, 10 classes
(matches Table 1). Test: random sample of 1,000 items (seed 0, indices in
data/processed/yahoo_test1000_seed0/test_sample_indices.npy) scored against the FULL training set.
No sampled test text occurs in train. Code: src/fast_ncd.py, 10 workers, 53 min.

| Subset | n | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|
| Full sample | 1,000 | 0.594 ± 0.030 | 0.600 ± 0.030 | 0.454 ± 0.031 | 0.470 ± 0.031 |

Macro-F1: 0.597 / 0.602 / 0.453 / 0.470.

- Paper Table 3 value: VERIFY against the PDF. If it is ~0.638 (as recalled, uncertain), it lies just above
  our 95% CI (0.570–0.630); check text assembly / sample before concluding.
- Neighbours disagree for 58.1% of test items; fair tie-breaking costs 14.6 points.
- Exact tie between 2nd and 3rd neighbour: 27.6%; the two original code paths differ by 0.6 points.
