"""Convert the original KINNEWS / KIRNEWS (cleaned) CSVs into the original codebase's format.

Source: https://github.com/Andrews2017/KINNEWS-and-KIRNEWS-Corpus (Google Drive),
unpacked as data/raw/<name>/<NAME>/{cleaned,raw}/{train,test}.csv.
Cleaned CSVs have columns label,title,content; raw ones also have url.
Text is built as title + " " + content, as in npc_gzip's load_kinnews_kirnews.
Tabs/newlines inside articles become spaces (the format is one doc per line).

Usage: python -I src/prepare_kirnews.py kirnews|kinnews
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Table 1 of Jiang et al. (2023)
PAPER_TRAIN_TEST = {"kirnews": [3689, 923], "kinnews": [17014, 4254]}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read(path):
    return [(int(r["label"]), re.sub(r"[\t\r\n]+", " ", r["title"] + " " + r["content"]).strip())
            for r in read_csv(path)]


def raw_leakage(raw_dir):
    """Overlap of the raw release, by article URL and by title+content."""
    train, test = read_csv(raw_dir / "train.csv"), read_csv(raw_dir / "test.csv")
    train_urls = {r["url"] for r in train}
    train_docs = {r["title"] + r["content"] for r in train}
    return {
        "raw_train_rows": len(train),
        "raw_train_unique_urls": len(train_urls),
        "raw_test_rows": len(test),
        "raw_test_unique_urls": len({r["url"] for r in test}),
        "raw_test_rows_with_url_in_train": sum(r["url"] in train_urls for r in test),
        "raw_test_rows_with_identical_doc_in_train": sum(r["title"] + r["content"] in train_docs for r in test),
    }


def main(name):
    raw = ROOT / "data" / "raw" / name / name.upper()
    out = ROOT / "data" / "processed" / name
    train, test = read(raw / "cleaned" / "train.csv"), read(raw / "cleaned" / "test.csv")
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("test", test)):
        with open(out / f"{split}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(f"{label}\t{text}" for label, text in rows) + "\n")

    train_text2labels = {}
    for label, t in train:
        train_text2labels.setdefault(t, set()).add(label)
    dup_test = [(label, t) for label, t in test if t in train_text2labels]
    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "paper_train_test": PAPER_TRAIN_TEST[name],
        "labels_used": sorted({label for label, _ in train + test}),
        "n_classes": len({label for label, _ in train + test}),
        "empty_texts": sum(not t for _, t in train + test),
        "avg_chars_train": round(sum(len(t) for _, t in train) / len(train), 1),
        "test_items_with_exact_duplicate_in_train": len(dup_test),
        "of_which_same_label": sum(label in train_text2labels[t] for label, t in dup_test),
        "duplicate_texts_within_train": len(train) - len(train_text2labels),
        "duplicate_texts_within_test": len(test) - len({t for _, t in test}),
        **raw_leakage(raw / "raw"),
        "train_class_counts": dict(sorted(Counter(l for l, _ in train).items())),
        "test_class_counts": dict(sorted(Counter(l for l, _ in test).items())),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("class_counts")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
