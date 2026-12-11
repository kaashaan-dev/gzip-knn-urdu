# Table 6: gzip cross-entropy vs gzip kNN, 100-shot, 1,000 test items, mean ± 95% t-interval over 5 trials

| Dataset | gzip (ce) paper | gzip (ce) ours | gzip (kNN) paper | gzip (kNN) ours, authors' scoring | gzip (kNN) ours, fair tie-break |
|---|---|---|---|---|---|
| ag_news | 0.739 ± 0.046 | 0.756 ± 0.019 | 0.752 ± 0.041 | 0.734 ± 0.016 | 0.529 ± 0.009 |
| sogou | 0.741 ± 0.076 | 0.737 ± 0.027 | 0.862 ± 0.033 | 0.856 ± 0.011 | 0.736 ± 0.013 |
| dbpedia | 0.880 ± 0.010 | 0.886 ± 0.015 | 0.852 ± 0.008 | 0.874 ± 0.010 | 0.764 ± 0.012 |
| yahoo | 0.408 ± 0.012 | 0.421 ± 0.014 | 0.352 ± 0.014 | 0.352 ± 0.018 | 0.208 ± 0.012 |

Data: the same 100-shot training samples (seeds 0–4) and 1,000-item test samples (seed 0) for both methods.
gzip (ce) has a single prediction per item, so no tie-breaking question arises.

Findings
1. gzip (ce) reproduces on all 4 datasets (within the 95% intervals).
2. gzip (kNN) under the authors' scoring reproduces on AG News, SogouNews and YahooAnswers (0.352, exact);
   DBpedia is 2.2 points higher than reported (just outside the combined interval).
3. The paper's conclusion — kNN beats the cross-entropy method on AG News and SogouNews — depends on the
   optimistic tie rule. With fair tie-breaking, gzip kNN is far below gzip (ce) on AG News (0.529 vs 0.756),
   DBpedia (0.764 vs 0.886) and YahooAnswers (0.208 vs 0.421), and tied on SogouNews (0.736 vs 0.737).
