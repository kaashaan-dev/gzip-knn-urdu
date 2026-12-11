# Table 4: gzip vs the average of the Table 3 baselines (excluding TextLength)

Baseline numbers are the paper's own (cited, not rerun). DBpedia and YahooAnswers: our gzip on
1,000-item test samples (Yahoo: seed-0 sample; both samples combined give 0.603 / fair 0.455).

| Dataset | Average (paper Table 4) | Average (recomputed) | gzip (paper) | gzip (ours) | gzip, fair tie-break (ours) | Paper: gzip ≥ average? | Ours fair: gzip ≥ average? |
|---|---|---|---|---|---|---|---|
| ag_news | 0.901 | 0.901 | 0.937 | 0.937 | 0.863 | yes | no |
| dbpedia | 0.978 | 0.979 | 0.970 | 0.973 | 0.939 | no | no |
| yahoo | 0.726 | 0.726 | 0.638 | 0.600 | 0.454 | no | no |
| 20news | 0.678 | 0.663 | 0.685 | 0.685 | 0.563 | yes | no |
| ohsumed | 0.470 | 0.451 | 0.521 | 0.484 | 0.333 | yes | no |
| R8 | 0.914 | 0.910 | 0.954 | 0.952 | 0.904 | yes | no |
| R52 | 0.838 | 0.831 | 0.896 | 0.889 | 0.830 | yes | no |

Finding: the recomputed average of the 12 baselines does not match the printed Table 4 on
20News, Ohsumed, R8 and R52. An exhaustive search over subsets of the 12 baselines finds exactly one
subset matching all 7 printed values to ±0.001: all baselines except VDCNN (and TextLength). The caption
only mentions excluding TextLength. Dropping VDCNN raises the average, so it does not favour gzip.
With fair tie-breaking, gzip is below the average on all 7 datasets (paper: above on 5 of 7).
