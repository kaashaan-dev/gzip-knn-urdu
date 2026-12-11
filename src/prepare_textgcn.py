"""Convert text_gcn's R8/R52 files into the original codebase's format.

text_gcn stores a dataset as two aligned files:
  data/<ds>.txt         one line per doc: "<id>\t<train|test>\t<label>"
  data/corpus/<ds>.txt  the raw text of each doc, same line order
The original npc_gzip loader (data.load_r8) expects <dir>/train.txt and
<dir>/test.txt with one "<label>\t<text>" per line.

Usage: python -I src/prepare_textgcn.py R8 R52
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "text_gcn"
OUT = ROOT / "data" / "processed"

# Table 1 of Jiang et al. (2023)
EXPECTED = {"R8": (5485, 2189, 8), "R52": (6532, 2568, 52), "ohsumed": (3357, 4043, 23)}
# Ohsumed's meta file says "training" where R8/R52 say "train"
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test"}


def convert(name):
    meta = (RAW / f"{name}.txt").read_text().strip().split("\n")
    texts = (RAW / "corpus" / f"{name}.txt").read_text().strip().split("\n")
    assert len(meta) == len(texts), (len(meta), len(texts))

    splits = {"train": [], "test": []}
    for m, text in zip(meta, texts):
        _, split, label = m.split("\t")
        # The loader splits each line on "\t", so the text must not contain one.
        assert "\t" not in text and "\t" not in label
        splits[SPLIT_NAMES[split]].append((label, text.strip()))

    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Labels are written as integer ids: main_text.py --para casts predictions
    # with np.array(..., dtype=np.int32), which crashes on string labels.
    label2id = {label: i for i, label in enumerate(sorted({l for l, _ in splits["train"]}))}
    (out_dir / "label_map.json").write_text(json.dumps(label2id, indent=2))
    for split, rows in splits.items():
        with open(out_dir / f"{split}.txt", "w") as f:
            f.write("\n".join(f"{label2id[label]}\t{text}" for label, text in rows) + "\n")

    train, test = splits["train"], splits["test"]
    train_texts = {t for _, t in train}
    train_text2labels = {}
    for label, t in train:
        train_text2labels.setdefault(t, set()).add(label)
    dup_test = [(label, t) for label, t in test if t in train_texts]
    stats = {
        "dataset": name,
        "n_train": len(train),
        "n_test": len(test),
        "n_classes": len({label for label, _ in train + test}),
        "expected_train_test_classes": EXPECTED[name],
        "avg_chars_train": round(sum(len(t) for _, t in train) / len(train), 1),
        "test_items_with_exact_duplicate_in_train": len(dup_test),
        "of_which_same_label": sum(label in train_text2labels[t] for label, t in dup_test),
        "duplicate_texts_within_train": len(train) - len(train_texts),
        "train_class_counts": dict(Counter(label for label, _ in train).most_common()),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    for name in sys.argv[1:]:
        s = convert(name)
        ok = (s["n_train"], s["n_test"], s["n_classes"]) == s["expected_train_test_classes"]
        print(json.dumps({k: v for k, v in s.items() if k != "train_class_counts"}),
              "MATCHES PAPER" if ok else "DOES NOT MATCH PAPER")
