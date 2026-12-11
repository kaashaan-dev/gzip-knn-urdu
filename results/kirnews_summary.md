# gzip + kNN (k=2) on KIRNEWS (Kirundi) — 2026-11-03

Data: original KIRNEWS.zip from the dataset authors (Google Drive id 1-53VQFOHqBeoX2JiN01X1Sxgfh78ckru,
sha256 6539305e…0113), cleaned version (as used by npc_gzip via HF `kirnews_cleaned`), text = title + " " + content.
Code: unmodified main_text.py, `--dataset custom`, `--all_test --all_train --para`.

## Dataset checks
- 3,689 train / 923 test, matching the paper (the dataset readme says 3,690 / 922).
- 12 classes, not 14: labels 8 and 10 never occur (labels share KINNEWS's 1–14 numbering).
- Leakage in the ORIGINAL release, not only on Hugging Face:
  - cleaned: 793/923 test texts (86%) occur verbatim in train; the other 130 have max word-Jaccard 0.53 to any train text.
  - raw: 923/923 test articles (by URL and by title+content) occur in train.
  - only 1,749 distinct texts among 3,689 cleaned train rows; one raw article is repeated 103 times.
  - raw and cleaned are different samples (different label counts, different row order).

## Results
| | Accuracy | Macro-F1 |
|---|---|---|
| Original code, direct run (`--para`, argpartition) | 0.927 | – |
| Original code, recorded + `--score` (argsort) | 0.906 ± 0.019 | 0.908 |
| Fair random tie-breaking | 0.814 ± 0.025 | 0.763 |
| k=1 | 0.858 ± 0.023 | 0.869 |
| Dedup (n=130), original scoring | 0.862 ± 0.059 | 0.712 |
| Dedup (n=130), fair random | 0.808 ± 0.068 | 0.511 |
| Dedup (n=130), k=1 | 0.800 ± 0.069 | 0.476 |

- Paper Table 5 value: VERIFY against the PDF (recalled as 0.905).
- Exact ties: in 641/923 test items the 2nd and 3rd nearest distances are equal (copies of the same
  train article are equidistant); in 172 the tied group holds more than one label, so the sort routine
  decides the prediction, which is why the two original code paths differ by 2.1 points.
