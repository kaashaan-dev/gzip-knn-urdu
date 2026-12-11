# CPU baselines vs the paper's Table 3 — 2026-11-04

Code: src/baselines.py. TF-IDF+LR = sklearn 1.0.2 TfidfVectorizer(lowercase=True) + LogisticRegression(max_iter=1000),
other settings default (the paper gives no hyperparameters). Trained on the full training sets; evaluated on the
full test sets and, for DBpedia / YahooAnswers / SogouNews, also on the 1,000-item samples used for gzip.
TextLength = character length as the only feature, kNN with k=2 (ties between equal lengths broken by training
order). Per-dataset outputs: results/baselines/<dataset>.json.

## Table 3 datasets

| Dataset | TF-IDF+LR paper | TF-IDF+LR ours (full test) | ours (gzip sample) | TextLength paper | TextLength ours (orig / fair) |
|---|---|---|---|---|---|
| AG News | 0.898 | 0.919 | – | 0.275 | 0.415 / 0.258 |
| DBpedia | 0.982 | **0.982** | 0.986 | 0.093 | 0.066 / 0.066 |
| YahooAnswers | 0.715 | 0.725 | 0.719 | 0.105 | 0.179 / 0.098 |
| 20News | 0.827 | **0.827** | – | 0.053 | 0.109 / 0.056 |
| Ohsumed | 0.549 | **0.549** | – | 0.090 | 0.156 / 0.087 |
| R8 | 0.949 | **0.949** | – | 0.455 | 0.654 / 0.516 |
| R52 | 0.874 | **0.874** | – | 0.362 | 0.518 / 0.403 |

## Other datasets (not in the paper's TF-IDF results)

| Dataset | TF-IDF+LR acc / macro-F1 | gzip, authors' scoring / fair |
|---|---|---|
| KinyarwandaNews | 0.868 / 0.774 | 0.891 / 0.822 |
| KirundiNews | 0.849 / 0.612 | 0.906 / 0.814 |
| DengueFilipino (real test) | 0.977 / 0.730 | 0.945 / 0.855 |
| DengueFilipino (test = train) | 0.975 / 0.879 | 1.000 / 0.931 |
| SwahiliNews | 0.877 / 0.755 | 0.928 / 0.841 |
| SogouNews (gzip sample) | 0.940 / 0.940 | 0.974 / 0.947 |

## Findings
1. TF-IDF+LR with sklearn defaults reproduces the paper's Table 3 exactly on 5 of 7 datasets (DBpedia, 20News,
   Ohsumed, R8, R52). YahooAnswers is within 1 point (LR stopped at max_iter=1000 before converging);
   AG News is 2.1 points higher than reported.
2. So on Ohsumed the paper's TF-IDF number reproduces exactly while its gzip number (0.521 vs our 0.485) does not.
3. With fair tie-breaking, gzip is below plain TF-IDF+LR on every dataset except SogouNews (0.947 vs 0.940)
   in the comparison above; under the paper's scoring gzip beats TF-IDF+LR on 7 of 12 (AG News, R8, R52,
   KinyarwandaNews, KirundiNews, SwahiliNews, SogouNews).
4. TextLength depends heavily on how ties between equal lengths are broken; our "fair" numbers are close to the
   paper's on 5 of 7 datasets, the optimistic ones are higher. It stays far below every real method either way.
5. Leakage shows up even here: on KirundiNews (86% of test texts copied in train), TextLength reaches 0.793
   under the optimistic rule, because duplicated articles have identical lengths.
