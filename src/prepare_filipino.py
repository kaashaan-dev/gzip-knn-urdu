"""Convert Dengue Filipino into the original codebase's format, in two versions.

Source: dengue_raw.zip from HF jcblaise/dengue_filipino (dengue/{train,test}.csv,
columns text,absent,dengue,health,mosquito,sick; multi-label).
Label rule as in npc_gzip's data.load_filipino: the first of the five columns
equal to 1 (in that order); rows with no label are dropped.

  filipino_as_paper  test = train.csv. Up to commit 59af6924 (2024-02-01) the HF
                     loading script read train.csv for the test split, so the
                     paper's test set was its training set.
  filipino_fixed     test = test.csv (the intended split)

Usage: python -I src/prepare_filipino.py
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "filipino" / "dengue"
OUT = ROOT / "data" / "processed"


def read(path):
    rows, n_rows, n_multi = [], 0, 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, quotechar='"', delimiter=",", skipinitialspace=True)
        next(reader)
        for row in reader:
            n_rows += 1
            flags = row[1:6]
            n_multi += flags.count("1") > 1
            if "1" in flags:
                text = re.sub(r"[\t\r\n]+", " ", row[0]).strip()
                rows.append((flags.index("1"), text))
    return rows, {"csv_rows": n_rows, "multi_label_rows": n_multi, "kept": len(rows)}


def write(name, train, test, extra):
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("test", test)):
        with open(out_dir / f"{split}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(f"{label}\t{text}" for label, text in rows) + "\n")
    train_texts = {t for _, t in train}
    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "n_classes": len({label for label, _ in train + test}),
        "test_items_with_exact_duplicate_in_train": sum(t in train_texts for _, t in test),
        "duplicate_texts_within_train": len(train) - len(train_texts),
        "train_class_counts": dict(sorted(Counter(l for l, _ in train).items())),
        "test_class_counts": dict(sorted(Counter(l for l, _ in test).items())),
        **extra,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(name, json.dumps(stats))


def main():
    train, train_info = read(RAW / "train.csv")
    test, test_info = read(RAW / "test.csv")
    info = {"train_csv": train_info, "test_csv": test_info}
    write("filipino_as_paper", train, train, info)
    write("filipino_fixed", train, test, info)


if __name__ == "__main__":
    main()
