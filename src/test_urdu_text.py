"""Tests for src/urdu_text.py. Usage: python -I src/test_urdu_text.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
import pyarrow.parquet as pq

from urdu_text import ESCAPE, ByteTable, normalize

ROOT = Path(__file__).resolve().parent.parent


def test_normalize_letters():
    assert normalize("ي") == "ی"                      # Arabic yeh -> Farsi/Urdu yeh
    assert normalize("كتاب") == "کتاب"   # kitab with Arabic kaf
    assert normalize("ه") == "ہ"                      # Arabic heh -> heh goal
    assert normalize("ھ") == "ھ"                      # do-chashmi heh is kept


def test_normalize_keeps_letters_with_marks():
    assert normalize("آ") == "آ"                # alef + maddah -> alef madda, not plain alef
    # Unicode has no precomposed Urdu yeh + hamza; the hamza mark (part of the letter) must be kept
    assert normalize("یٔ") == "یٔ"
    assert normalize("ۂ") == "ۂ"                # heh goal + hamza -> U+06C2


def test_normalize_drops_vowel_marks_and_zero_width():
    assert normalize("بَاِر") == "بار"   # fatha, kasra removed
    assert normalize("a‌b‍﻿c") == "abc"


def test_bytetable_roundtrip_and_size():
    texts = [t for s in ("train", "test") for t in
             pq.read_table(ROOT / "data" / "raw" / "urdu" / f"{s}.parquet").column("news").to_pylist()]
    train = pq.read_table(ROOT / "data" / "raw" / "urdu" / "train.parquet").column("news").to_pylist()
    table = ByteTable.from_texts(train)
    for t in texts:
        enc = table.encode(t)
        assert table.decode(enc) == t
        escapes = enc.count(bytes([ESCAPE]))
        assert len(enc) == len(t) + 4 * escapes     # 1 byte per character, 5 per unseen one
    unseen = "അ"                                 # a Malayalam letter, not in training
    assert table.decode(table.encode("x" + unseen)) == "x" + unseen


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
