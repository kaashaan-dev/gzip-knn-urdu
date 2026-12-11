# gzip + kNN (k=2) on KINNEWS (Kinyarwanda) — 2026-11-03

Data: original KINNEWS cleaned CSVs from the dataset authors' Google Drive (sha256s in
data/raw/kinnews/KINNEWS/SHA256SUMS), text = title + " " + content. Code: unmodified main_text.py,
`--dataset custom --all_test --all_train --para`.

## Dataset checks
- 17,014 train / 4,254 test, 14 classes (labels 1–14 all used), matching the paper.
- Cleaned release (used by the paper): 2,226/4,254 test texts (52%) occur verbatim in train (2,178 with the same
  label); only 9,075 distinct texts among 17,014 train rows.
- Raw release: only 3 test articles occur in train (by URL and by title+content). Raw and cleaned are different
  samples (different label counts and row order), as for KIRNEWS.

## Results
Recording pass: 22.2 min. original_direct recomputed from it = 0.8904560, identical to the direct run's print.

| Subset | n | Neighbours disagree | Original (direct) | Original (--score) | Fair random | k=1 |
|---|---|---|---|---|---|---|
| Full | 4,254 | 18.7% | 0.890 ± 0.009 | 0.891 ± 0.009 | 0.822 ± 0.011 | 0.835 ± 0.011 |
| Dedup | 2,028 | 34.9% | 0.788 ± 0.018 | 0.789 ± 0.018 | 0.662 ± 0.021 | 0.682 ± 0.020 |

Macro-F1 (full): 0.823 / 0.825 / 0.733 / 0.766; (dedup): 0.708 / 0.711 / 0.574 / 0.612.

- Leakage alone: −10 points (0.890 → 0.788); tie-breaking alone: −7 points (0.890 → 0.822);
  both: −23 points (0.890 → 0.662).

- Paper Table 5 value: VERIFY against the PDF.
