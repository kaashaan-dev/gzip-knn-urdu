"""Urdu Fake News (Amjad et al., 2020) for gzip + kNN: raw and normalized versions plus byte tables.

Source: HF community-datasets/urdu_fake_news parquet files (data/raw/urdu/), 638 train / 262 test,
labels 0 = Fake, 1 = Real. Writes
  data/processed/urdu_raw/{train,test}.txt    text as given (tabs/newlines -> spaces)
  data/processed/urdu_norm/{train,test}.txt   src/urdu_text.normalize applied
each with byte_table.json (single-byte encoding built from that version's training texts) and stats.json.

Usage: python -I src/prepare_urdu.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from urdu_text import ByteTable, normalize

ROOT = Path(__file__).resolve().parent.parent


def read(split):
    t = pq.read_table(ROOT / "data" / "raw" / "urdu" / f"{split}.parquet").to_pydict()
    return [(int(l), re.sub(r"[\t\r\n]+", " ", x).strip()) for l, x in zip(t["label"], t["news"])]


def write(name, train, test, extra):
    out = ROOT / "data" / "processed" / name
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("test", test)):
        (out / f"{split}.txt").write_text("\n".join(f"{l}\t{t}" for l, t in rows) + "\n", encoding="utf-8")
    table = ByteTable.from_texts([t for _, t in train])
    table.save(out / "byte_table.json")
    texts = [t for _, t in train + test]
    train_set = {t for _, t in train}
    chars = sum(map(len, texts))
    stats = {
        "n_train": len(train), "n_test": len(test),
        "train_labels": dict(Counter(l for l, _ in train)), "test_labels": dict(Counter(l for l, _ in test)),
        "test_items_with_exact_duplicate_in_train": sum(t in train_set for _, t in test),
        "duplicate_texts_within_train": len(train) - len(train_set),
        "characters": chars,
        "utf8_bytes": sum(len(t.encode("utf-8")) for t in texts),
        "single_byte_bytes": sum(len(table.encode(t)) for t in texts),
        "byte_table_size": len(table.to_byte),
        **extra,
    }
    stats["utf8_bytes_per_char"] = round(stats["utf8_bytes"] / chars, 3)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(name, json.dumps({k: v for k, v in stats.items() if not k.endswith("labels")}))


def main():
    train, test = read("train"), read("test")
    write("urdu_raw", train, test, {})
    norm = lambda rows: [(l, normalize(t)) for l, t in rows]
    ntrain, ntest = norm(train), norm(test)
    changed = sum(a != b for (_, a), (_, b) in zip(train + test, ntrain + ntest))
    removed = sum(len(a) - len(b) for (_, a), (_, b) in zip(train + test, ntrain + ntest))
    write("urdu_norm", ntrain, ntest, {"texts_changed_by_normalization": changed,
                                       "characters_removed_by_normalization": removed})


if __name__ == "__main__":
    main()
