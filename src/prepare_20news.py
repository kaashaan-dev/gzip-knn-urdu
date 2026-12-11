"""Fetch 20 Newsgroups exactly as npc_gzip's data.load_20news does and save it
in our label\\ttext format (used by score_distances.py for labels and dedup).

The original code runs on the in-memory sklearn texts (internal newlines kept);
here newlines/tabs become spaces only so that each doc fits on one line. Order
is identical to sklearn's, so row i here is row i of the recorded distances.

Run with SCIKIT_LEARN_DATA=<project>/data/raw/sklearn so the download stays
inside the project (sklearn's default is ~/scikit_learn_data).

Usage: SCIKIT_LEARN_DATA=data/raw/sklearn python -I src/prepare_20news.py
"""

import json
import os
import re
from collections import Counter
from pathlib import Path

from sklearn.datasets import fetch_20newsgroups

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "20news"


def main():
    assert os.environ.get("SCIKIT_LEARN_DATA"), "set SCIKIT_LEARN_DATA to keep the download in the project"
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "test"):
        ds = fetch_20newsgroups(subset=split)  # same call as load_20news
        rows = [(int(label), re.sub(r"[\t\r\n]+", " ", text).strip())
                for label, text in zip(ds.target, ds.data)]
        splits[split] = rows
        with open(OUT / f"{split}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(f"{label}\t{text}" for label, text in rows) + "\n")
    (OUT / "label_names.json").write_text(json.dumps(ds.target_names, indent=2))

    train, test = splits["train"], splits["test"]
    train_texts = {t for _, t in train}
    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "paper_train_test": [11314, 7532],
        "n_classes": len({label for label, _ in train + test}),
        "avg_chars_train": round(sum(len(t) for _, t in train) / len(train), 1),
        "test_items_with_exact_duplicate_in_train": sum(t in train_texts for _, t in test),
        "duplicate_texts_within_train": len(train) - len(train_texts),
        "train_class_counts": dict(sorted(Counter(l for l, _ in train).items())),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "train_class_counts"}))


if __name__ == "__main__":
    main()
