"""Script-aware text transforms for Urdu (our novelty).

normalize(text)
  1. Unicode NFC: composes letters written as base + combining mark (alef + maddah -> alef madda U+0622,
     yeh + hamza -> U+0626, heh goal + hamza -> U+06C2, ...), so step 3 cannot change letters.
  2. Arabic look-alikes -> the Urdu form: yeh U+064A and alef maksura U+0649 -> U+06CC, kaf U+0643 -> U+06A9,
     heh U+0647 -> U+06C1.
  3. Remove optional vowel marks (harakat): U+064B-U+0652 (tanween, fatha/damma/kasra, shadda, sukun) and
     superscript alef U+0670.
  4. Remove zero-width and direction marks: U+200B-U+200F, U+202A-U+202E, U+2066-U+2069, U+FEFF.

ByteTable: a lossless single-byte encoding. ASCII stays as is (bytes 0x00-0x7F); each other character seen
in the training texts gets one byte 0x80-0xFE, most frequent first (ties by code point); any other
character is written as 0xFF followed by its 4-byte big-endian code point, so encoding is always
reversible (decode(encode(t)) == t). With <= 127 non-ASCII characters in training, every Urdu letter
costs 1 byte instead of 2 in UTF-8.
"""

import json
import unicodedata
from collections import Counter

LOOKALIKES = {"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ"}
HARAKAT = {chr(c) for c in range(0x064B, 0x0653)} | {"ٰ"}
ZERO_WIDTH = ({chr(c) for c in range(0x200B, 0x2010)} | {chr(c) for c in range(0x202A, 0x202F)}
              | {chr(c) for c in range(0x2066, 0x206A)} | {"﻿"})
_DROP = HARAKAT | ZERO_WIDTH
ESCAPE = 0xFF


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return "".join(LOOKALIKES.get(c, c) for c in text if c not in _DROP)


class ByteTable:
    def __init__(self, chars):
        assert len(chars) <= ESCAPE - 0x80, "more non-ASCII characters than one-byte slots"
        self.to_byte = {c: 0x80 + i for i, c in enumerate(chars)}
        self.to_char = {b: c for c, b in self.to_byte.items()}

    @classmethod
    def from_texts(cls, texts):
        counts = Counter(c for t in texts for c in t if ord(c) >= 128)
        chars = sorted(counts, key=lambda c: (-counts[c], ord(c)))[:ESCAPE - 0x80]
        return cls(chars)

    def encode(self, text):
        out = bytearray()
        for c in text:
            o = ord(c)
            if o < 128:
                out.append(o)
            elif c in self.to_byte:
                out.append(self.to_byte[c])
            else:
                out.append(ESCAPE)
                out += o.to_bytes(4, "big")
        return bytes(out)

    def decode(self, data):
        chars, i = [], 0
        while i < len(data):
            b = data[i]
            if b < 128:
                chars.append(chr(b))
                i += 1
            elif b == ESCAPE:
                chars.append(chr(int.from_bytes(data[i + 1:i + 5], "big")))
                i += 5
            else:
                chars.append(self.to_char[b])
                i += 1
        return "".join(chars)

    def save(self, path):
        chars = sorted(self.to_byte, key=self.to_byte.get)
        path.write_text(json.dumps({"chars": [f"U+{ord(c):04X}" for c in chars]}, indent=1))

    @classmethod
    def load(cls, path):
        return cls([chr(int(u[2:], 16)) for u in json.loads(path.read_text())["chars"]])
