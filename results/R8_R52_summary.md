# gzip + kNN (k=2) on R8 and R52 — reproduction, 2026-11-03

Setup: unmodified `original_codebase/main_text.py` (commit 928659e), `--all_test --all_train --para`,
data from text_gcn (commit 9622236), labels mapped to integer ids. MacBook Pro, 10 cores (the code uses 5–6).

| | R8 | R52 |
|---|---|---|
| Paper, Table 3 | 0.954 | 0.896 |
| Original code, direct run (`--para`, argpartition) | 0.950 | 0.891 |
| Original code, recorded distances + `--score` (argsort) | 0.952 ± 0.009 | 0.889 ± 0.012 |
| Fair tie-breaking, k=2 random (exact expectation) | 0.904 ± 0.012 | 0.830 ± 0.015 |
| k=1 (= k=2, ties to closer neighbour) | 0.913 ± 0.012 | 0.852 ± 0.014 |
| Fair random, test/train duplicates removed | 0.904 (n=2185) | 0.830 (n=2562) |
| Macro-F1: original / fair random / k=1 | 0.863 / 0.740 / 0.781 | 0.560 / 0.404 / 0.492 |
| Share of test items whose 2 neighbours disagree | 11.5% | 19.1% |
| Items with an exact distance tie between 2nd and 3rd neighbour | 410 (18.7%) | 470 (18.3%) |
| Wall time per full pass | ~1.5 min | ~2.2 min |

± = 95% normal-approximation CI. Our scorer's "original" accuracy matches the authors' `--score`
exactly (0.951576 / 0.889408); the authors' `--score --random` (one random draw) gives 0.9036 / 0.8279.

Findings
1. The as-published numbers reproduce within 0.4–0.5 points.
2. Fair tie-breaking costs 4.8 (R8) and 5.9 (R52) points of accuracy, and much more macro-F1.
3. Exact train/test duplicates are rare here (4 and 6) and change nothing.
4. NCD values tie often, so the choice of sort routine changes which neighbours are picked:
   the two original code paths differ by 3 (R8) and 4 (R52) test items.
5. Bug in the original code: `--para` without `--record` crashes on string labels
   (`np.array(..., dtype=np.int32)` in main_text.py:48); we work around it with integer label ids.
