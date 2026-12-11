# gzip + kNN: paper vs our reproduction — 2026-11-03

Paper values: gzip rows of Table 3 and Table 5 (Full columns), Jiang et al. (2023); also in results/paper_values.json.
Ours: the authors' unmodified code (or src/fast_ncd.py, verified bitwise against it); "--score" = their
argsort path, "--para" = their argpartition path. z = (ours --score − paper) / standard error.
† = 1,000-item test sample against the full training set (the paper used the full test set).

| Dataset | Paper | Ours (--score) ± 95% CI | z | Ours (--para) | Verdict | Fair tie-break | Fair + dedup |
|---|---|---|---|---|---|---|---|
| AG News | 0.937 | 0.937 ± 0.005 | −0.2 | 0.936 | reproduced | 0.863 | 0.863 |
| DBpedia † | 0.970 | 0.973 ± 0.010 | +0.6 | 0.974 | reproduced | 0.939 | 0.939 |
| YahooAnswers † (2 samples, 1,984 items) | 0.638 | 0.603 ± 0.022 | −3.2 | 0.599 | **not reproduced** | 0.455 | 0.455 |
| 20News | 0.685 | 0.685 ± 0.010 | −0.1 | 0.685 | reproduced | 0.563 | 0.563 |
| Ohsumed | 0.521 | 0.484 ± 0.015 | −4.8 | 0.484 | **not reproduced** (also 0.485 with the per-file version) | 0.333 | 0.333 |
| R8 | 0.954 | 0.952 ± 0.009 | −0.5 | 0.950 | reproduced | 0.904 | 0.904 |
| R52 | 0.896 | 0.889 ± 0.012 | −1.1 | 0.891 | reproduced | 0.830 | 0.830 |
| KinyarwandaNews | 0.891 | 0.891 ± 0.009 | 0.0 | 0.890 | reproduced | 0.822 | 0.662 |
| KirundiNews | 0.905 | 0.906 ± 0.019 | +0.1 | 0.927 | reproduced (--score path only) | 0.814 | 0.808 |
| DengueFilipino, test = train (2023 HF script) | 0.998 | 1.000 | – | 1.000 | reproduced | 0.931 | – |
| DengueFilipino, real test set | 0.998 | 0.945 ± 0.024 | −4.3 | 0.942 | (paper's setup ≠ real test) | 0.855 | 0.852 |
| SwahiliNews | 0.927 | 0.928 ± 0.006 | +0.3 | 0.928 | reproduced | 0.841 | 0.840 |
| SogouNews † | 0.975 | 0.974 ± 0.010 | −0.2 | 0.978 | reproduced | 0.947 | 0.947 |

## Findings
1. 10 of 12 gzip numbers reproduce within the 95% CI with the authors' scoring; Ohsumed and YahooAnswers do not.
2. The paper states the optimistic rule itself (Appendix C): "We set k = 2 for all the methods on all the
   datasets and we report the maximum possible accuracy getting from the experiments for each method."
   Fair tie-breaking lowers every dataset by 2.7 (Sogou) to 15.1 (Ohsumed) points.
3. KirundiNews: the paper's 0.905 matches only the --score path (0.906), not the --para path (0.927), so this
   number came from the recorded-distance path. The two paths differ because of exact distance ties.
4. DengueFilipino: the paper's 0.998 matches evaluating on the training file (our 1.000), as the 2023 HF
   loading script did (test_path pointed to train.csv). On the real 500-row test set we get 0.945, fair 0.855.
   Table 1 lists 4K train / 500 test / 5 classes; the released loader keeps 3,181 train rows (drops 834
   unlabeled) and 346 test rows, with 4 classes occurring. Appendix B says multi-label rows get a RANDOM label;
   the released code takes the FIRST label column.
5. KirundiNews has 12 classes, not 14 as in Table 1 (labels 8 and 10 never occur).
6. Not reproduced:
   - Ohsumed: 0.484 vs 0.521 on the full test set (no sampling noise; 4.8 standard errors).
     Checked and ruled out: the data version. Rerunning the unmodified main_text.py with its own
     `--dataset Ohsumed_single` loader on the 7,400 per-document files (text_gcn data/ohsumed_single_23, same
     commit, newlines kept) gives 0.4848 (--score) and 0.3317 (--score --random), vs 0.4836 from the flat file.
     That data matches Table 1 exactly (3,357 / 4,043 docs, 23 classes, mean 1,273.2 chars vs 1,273).
     Same code, same data, same scoring: the paper's 0.521 remains unexplained.
   - YahooAnswers: 0.638 not reproduced. Two independent 1,000-item samples (seeds 0 and 1; 16 items shared)
     give 0.600 ± 0.030 and 0.607 ± 0.030; combined (1,984 unique items) 0.603 ± 0.022 (--score),
     0.599 (--para), fair 0.455, k=1 0.466. The paper's value is 3.2 standard errors above. Text length matches
     Table 1 (520.7 vs 520 chars), so the text assembly is the same.
