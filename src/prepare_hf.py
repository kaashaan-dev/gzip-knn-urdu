"""Convert Hugging Face parquet files into the original codebase's format.

Reads data/raw/<name>/{train,test}.parquet (downloaded directly from the HF
repo at a pinned revision; no HF loading scripts are run) and writes
data/processed/<name>/{train,test}.txt with "<label>\t<text>" per line.
Text is assembled as the paper's loader does for that dataset; tabs/newlines
inside documents become spaces (the format is one doc per line).

Optional --test-sample N --seed S keeps a random sample of N test items (for
the large datasets, scored against the full training set).

Usage: python -I src/prepare_hf.py swahili [--test-sample 1000 --seed 0]
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent

# name -> (text columns joined with " ", label column, Table 1 train/test sizes)
DATASETS = {
    # npc_gzip data.load_swahili: text only
    "swahili": (["text"], "label", [22207, 7338]),
    # torchtext AG_NEWS: " ".join(title, description); the HF "text" column is already that
    "ag_news": (["text"], "label", [120000, 7600]),
    # torchtext DBpedia / SogouNews: " ".join(title, content)
    "dbpedia": (["title", "content"], "label", [560000, 70000]),
    "sogou": (["title", "content"], "label", [450000, 60000]),
    # torchtext YahooAnswers: " ".join(question title, question content, best answer)
    "yahoo": (["question_title", "question_content", "best_answer"], "topic", [1400000, 60000]),
}


def read(paths, text_cols, label_col):
    """Read one split, which may be sharded over several parquet files (in shard order)."""
    rows = []
    for path in paths:
        table = pq.read_table(path).to_pydict()
        texts = [" ".join(parts) for parts in zip(*(table[c] for c in text_cols))]
        rows += [(int(label), re.sub(r"[\t\r\n]+", " ", text).strip())
                 for label, text in zip(table[label_col], texts)]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--test-sample", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    text_cols, label_col, paper_sizes = DATASETS[args.name]
    raw = ROOT / "data" / "raw" / args.name
    train = read(sorted(raw.glob("train*.parquet")), text_cols, label_col)
    test = read(sorted(raw.glob("test*.parquet")), text_cols, label_col)
    full_test_size = len(test)
    out_name = args.name
    if args.test_sample:
        idx = np.sort(np.random.default_rng(args.seed).choice(len(test), args.test_sample, replace=False))
        test = [test[i] for i in idx]
        out_name = f"{args.name}_test{args.test_sample}_seed{args.seed}"

    out = ROOT / "data" / "processed" / out_name
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("test", test)):
        with open(out / f"{split}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(f"{label}\t{text}" for label, text in rows) + "\n")
    if args.test_sample:
        np.save(out / "test_sample_indices.npy", idx)

    train_text2labels = {}
    for label, t in train:
        train_text2labels.setdefault(t, set()).add(label)
    dup_test = [(label, t) for label, t in test if t in train_text2labels]
    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "full_test_size": full_test_size,
        "paper_train_test": paper_sizes,
        "n_classes": len({label for label, _ in train + test}),
        "empty_texts": sum(not t for _, t in train + test),
        "avg_chars_train": round(sum(len(t) for _, t in train) / len(train), 1),
        "test_items_with_exact_duplicate_in_train": len(dup_test),
        "of_which_same_label": sum(label in train_text2labels[t] for label, t in dup_test),
        "duplicate_texts_within_train": len(train) - len(train_text2labels),
        "train_class_counts": dict(sorted(Counter(l for l, _ in train).items())),
        "test_class_counts": dict(sorted(Counter(l for l, _ in test).items())),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(out_name, json.dumps({k: v for k, v in stats.items() if not k.endswith("class_counts")}))


if __name__ == "__main__":
    main()
