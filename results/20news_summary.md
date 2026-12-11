# gzip + kNN (k=2) on 20 Newsgroups — 2026-11-03

Data: sklearn 1.0.2 `fetch_20newsgroups(subset=...)` with default options, exactly as npc_gzip's load_20news
(headers, footers and quotes kept); 11,314 train / 7,532 test, 20 classes (matches Table 1).
No test text occurs in train, so dedup = full. Code: unmodified main_text.py `--dataset 20News --record`.
Recording pass: 35.1 min; distance files 650 MB.

| | Accuracy | Macro-F1 |
|---|---|---|
| Original code, --para path (argpartition) | 0.685 ± 0.010 | 0.689 |
| Original code, --score path (argsort) | 0.685 ± 0.010 | 0.689 |
| Fair random tie-breaking | 0.563 ± 0.011 | 0.563 |
| k=1 | 0.607 ± 0.011 | 0.607 |

- Paper Table 3 value: VERIFY against the PDF (recalled as 0.685).
- The two nearest neighbours disagree for 48.5% of test items, so optimistic tie-breaking adds 12 points.
