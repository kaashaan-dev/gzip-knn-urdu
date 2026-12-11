# W2V + kNN and SentBERT + kNN vs the paper (Tables 3 and 5) — 2026-11-05

Code: src/embed_knn.py in .venv-embed (torch 2.5.1, sentence-transformers 3.3.1, gensim 4.3.3).
SentBERT = paraphrase-MiniLM-L6-v2 (Appendix C), revision c9a2bfebc254878aee8c3aca9e6844d5bbb102d1.
W2V = gensim Word2Vec trained on each run's own training texts (Table 2: no external data; Section 5.3).
kNN: cosine distance, k = 2, scored with the same score_distances.py as gzip. DBpedia, YahooAnswers and
SogouNews (full-data rows): the 1,000-item test samples. 5-shot: the same samples and seeds as gzip.
Per-run scores: results/embed/<method>/<dataset>/scores.json; few-shot summaries in results/embed/<method>/fewshot/.

## Table 3 (in-distribution)

| Dataset | W2V paper | W2V ours (authors' rule / fair) | SentBERT paper | SentBERT ours (authors' rule / fair) |
|---|---|---|---|---|
| AG News | 0.892 | 0.927 / 0.860 | 0.940 | **0.940** / 0.883 |
| DBpedia | 0.961 | 0.983 / 0.956 | 0.937 | 0.941 / 0.866 |
| YahooAnswers | 0.689 | 0.711 / 0.575 | 0.782 | 0.780 / 0.658 |
| 20News | 0.460 | 0.511 / 0.350 | 0.778 | **0.778** / 0.657 |
| Ohsumed | 0.284 | 0.252 / 0.151 | 0.719 | **0.719** / 0.560 |
| R8 | 0.930 | 0.948 / 0.913 | 0.947 | 0.964 / 0.925 |
| R52 | 0.856 | 0.867 / 0.813 | 0.910 | 0.926 / 0.872 |

## Table 5 (out-of-distribution): full data and 5-shot (mean ± 95% t-interval, 5 trials)

| Dataset | W2V full paper | W2V full ours (rule / fair) | W2V 5-shot paper | W2V 5-shot ours (rule / fair) | SentBERT full paper | SentBERT full ours (rule / fair) | SentBERT 5-shot paper | SentBERT 5-shot ours (rule / fair) |
|---|---|---|---|---|---|---|---|---|
| KinyarwandaNews | 0.874 | 0.881 / 0.808 | 0.281 ± 0.236 | 0.239 ± 0.074 / 0.135 | 0.788 | 0.787 / 0.706 | 0.292 ± 0.062 | 0.225 ± 0.011 / 0.127 |
| KirundiNews | 0.904 | 0.917 / 0.806 | 0.288 ± 0.189 | 0.248 ± 0.076 / 0.138 | 0.886 | **0.886** / 0.733 | 0.314 ± 0.060 | 0.249 ± 0.099 / 0.139 |
| DengueFilipino (test = train) | 0.993 | 1.000 / 0.906 | 0.481 ± 0.158 | 0.737 ± 0.031 / 0.486 | 0.992 | 1.000 / 0.945 | 0.629 ± 0.143 | 0.765 ± 0.071 / 0.547 |
| SwahiliNews | 0.892 | 0.902 / 0.817 | 0.373 ± 0.341 | 0.515 ± 0.181 / 0.296 | 0.822 | **0.822** / 0.691 | 0.436 ± 0.081 | 0.475 ± 0.121 / 0.268 |
| SogouNews | 0.943 | 0.952 / 0.921 | 0.141 ± 0.005 | 0.621 ± 0.052 / 0.420 | 0.860 | 0.866 / 0.772 | 0.485 ± 0.043 | 0.508 ± 0.037 / 0.304 |

## Findings
1. SentBERT + kNN under the optimistic tie rule reproduces the paper exactly or within 0.006 on 9 of 12
   full-data settings (exact on AG News, 20News, Ohsumed, KirundiNews, SwahiliNews). The paper therefore scored
   its kNN baselines with the same "maximum possible accuracy" rule as gzip (Appendix C). The comparison between
   kNN methods is internally consistent, but every kNN number in Tables 3 and 5 is inflated.
2. With fair tie-breaking, SentBERT + kNN drops 6–16 points and W2V + kNN 3–16 points (full data).
3. W2V full-data numbers are close to or above the paper's (we cannot know its exact word2vec settings).
4. 5-shot numbers differ more (small training sets, high variance). The paper's W2V SogouNews 5-shot (0.141 ±
   0.005, which is also its value at 10 and 50 shots in Table 13) looks like a near-constant predictor; ours is
   0.621.
