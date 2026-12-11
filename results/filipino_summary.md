# gzip + kNN (k=2) on Dengue Filipino — 2026-11-03

Data: dengue_raw.zip from HF jcblaise/dengue_filipino (revision 314fcfd5, sha256 928f7072…7c4c).
Label rule = npc_gzip load_filipino (first label column equal to 1; unlabeled rows dropped).

## Why the paper's test set is its training set
In the HF loading script up to commit d81e2d1cbc (the version current in 2023), line 77 reads
`test_path = os.path.join(data_dir, "dengue", "train.csv")`. It was fixed on 2024-02-01 in commit
59af6924a4, "Fix the file pointer in Dataset Loading for Test Split (#5)".

## Dataset checks
- train.csv has 4,015 rows, but 834 have all five labels 0 and are dropped by the paper's loader, leaving 3,181.
- Only 4 classes occur under that rule: every "sick" tweet also has an earlier label (usually health).
  Table 1 lists 4K train / 500 test / 5 classes (the dataset card's numbers), not what the code loads
  (3,181 train rows, 4 classes; and the test set actually used was train.csv).
- Appendix B says multi-label rows get a random label; the released load_filipino takes the first label column.
- 1,039 of 4,015 train tweets are multi-label; the single-label conversion is the paper's choice.
- Real test.csv: 500 rows, 346 kept; 9 also occur in train.

## Results
| Version | n test | Original | Fair random | k=1 | Macro-F1 (orig / fair / k=1) |
|---|---|---|---|---|---|
| As paper (test = train) | 3,181 | 1.000 | 0.931 ± 0.009 | 1.000 | 1.000 / 0.868 / 1.000 |
| Fixed (real test.csv) | 346 | 0.945 ± 0.024 | 0.855 ± 0.037 | 0.887 ± 0.033 | 0.707 / 0.599 / 0.621 |
| Fixed, dedup | 337 | 0.944 ± 0.025 | 0.852 ± 0.038 | 0.884 ± 0.034 | 0.706 / 0.597 / 0.619 |

- Paper Table 5 value: 0.998 — matches the as-paper setup (test = train), not the real test set.
- As paper: each test tweet's nearest training item is itself, so k=1 is trivially 100%; with k=2, fair
  tie-breaking still loses 7 points whenever the second neighbour has another label.
- Fixed test set: the "dengue" class has 1 test item, so macro-F1 is noisy.
