"""Resumable, parallel gzip-NCD neighbour search (our re-implementation).

Computes the same distances as npc_gzip's original code:
  C(x) = len(gzip.compress(x.encode("utf-8")))                       (level 9)
  NCD  = (C(t1 t2) - min(C(t1), C(t2))) / max(C(t1), C(t2)),  t1 t2 = test + " " + train
and, per test item, the neighbours both original code paths would pick:
  sort_idx  np.argsort(row)[:topk]           (main_text.py --record --score, calc_acc)
  part_idx  np.argpartition(row, range(k))   (main_text.py --para, combine_dis_acc_single)
Both are taken on the full distance row, so exact-tie behaviour matches; only
the result is stored (topk neighbours and their distances), not the row.

Faster than the original because
  - C(train) is computed once, not once per test item
  - len(gzip.compress(b)) == len(zlib.compress(b, 9)) + 12 (same deflate stream;
    gzip adds a 10-byte header and 8-byte trailer, zlib 2 + 4), checked at start
  - texts are encoded to bytes once; all cores are used
The training texts are written once to train_bytes.bin and memory-mapped by
every worker, so the OS keeps a single shared copy (Sogou's 1.25 GB would
otherwise be loaded once per worker).
Results are saved per chunk (chunk_<start>.npz); rerunning skips finished chunks.

--compressor bz2|lzma|zstd replaces gzip (Section 6.1): C(x) = len(<module>.compress(x)) with library
defaults, as the authors' DefaultCompressor does for bz2/lzma (bz2 level 9, lzma preset 6 / xz format);
zstd uses the zstandard package, default level 3 (the paper does not state library or level).

--byte-table <json> (Urdu novelty) compresses each text in the single-byte encoding of src/urdu_text.py
instead of UTF-8 (same NCD, different bytes); without it texts are UTF-8 as in the original code.

Usage: python -I src/fast_ncd.py <data_dir> <out_dir> [--workers N] [--chunk 200] [--topk 100]
                                 [--compressor gzip|bz2|lzma|zstd] [--byte-table <json>]
"""

import argparse
import bz2
import gzip
import hashlib
import json
import lzma
import mmap
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

GZIP_OVERHEAD = 12  # gzip (10 + 8) minus zlib (2 + 4) framing bytes
K_PART = 2  # k of the original --para path (default --k 2)

_train_mm = None
_train_spans = None
_train_clen = None
_compress = None  # bytes -> compressed length; set per process by set_compressor


def _zstd_compress(b):
    import zstandard
    return zstandard.compress(b)


def gzip_len(b):
    return len(zlib.compress(b, 9)) + GZIP_OVERHEAD


COMPRESSED_LEN = {
    "gzip": gzip_len,
    "bz2": lambda b: len(bz2.compress(b)),
    "lzma": lambda b: len(lzma.compress(b)),
    "zstd": lambda b: len(_zstd_compress(b)),
}


def set_compressor(name):
    global _compress
    _compress = COMPRESSED_LEN[name]


def utf8(text):
    return text.encode("utf-8")


_to_bytes = utf8  # text -> bytes given to the compressor; set per process by set_byte_table


def set_byte_table(path):
    global _to_bytes
    if path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from urdu_text import ByteTable
        _to_bytes = ByteTable.load(Path(path)).encode


def read_split(path):
    """Parse exactly as npc_gzip data.load_custom_dataset / load_r8 do."""
    labels, texts = [], []
    for line in open(path, encoding="utf-8").read().strip().split("\n"):
        label, text = line.split("\t")
        labels.append(label)
        texts.append(text)
    return labels, texts


def clen(b):
    return _compress(b)


def check_gzip_equivalence(samples):
    for b in samples:
        assert gzip_len(b) == len(gzip.compress(b)), "zlib/gzip length mismatch"


def write_train_bytes(texts, bin_path, offsets_path):
    offsets = [0]
    with open(str(bin_path) + ".tmp", "wb") as f:
        for t in texts:
            b = _to_bytes(t)
            f.write(b)
            offsets.append(offsets[-1] + len(b))
    np.save(str(offsets_path) + ".tmp.npy", np.array(offsets, dtype=np.int64))
    os.replace(str(offsets_path) + ".tmp.npy", offsets_path)
    os.replace(str(bin_path) + ".tmp", bin_path)


def _init(bin_path, offsets_path, clen_path, compressor, byte_table):
    global _train_mm, _train_spans, _train_clen
    set_compressor(compressor)
    set_byte_table(byte_table)
    with open(bin_path, "rb") as f:
        # an empty file cannot be mapped; only possible if every train text is empty
        _train_mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if os.path.getsize(bin_path) else b""
    offsets = np.load(offsets_path).tolist()
    _train_spans = list(zip(offsets[:-1], offsets[1:]))
    _train_clen = np.load(clen_path)


def neighbours(args):
    i, text, topk = args
    t1 = _to_bytes(text)
    c1 = clen(t1)
    prefix = t1 + b" "
    mm = _train_mm
    if _compress is gzip_len:  # inlined: the hot loop of every gzip run
        c12 = np.fromiter((len(zlib.compress(prefix + mm[a:b], 9)) for a, b in _train_spans),
                          dtype=np.int64, count=len(_train_spans)) + GZIP_OVERHEAD
    else:
        c12 = np.fromiter((_compress(prefix + mm[a:b]) for a, b in _train_spans),
                          dtype=np.int64, count=len(_train_spans))
    row = (c12 - np.minimum(c1, _train_clen)) / np.maximum(c1, _train_clen)
    order = np.argsort(row)[:topk]
    part = np.argpartition(row, range(K_PART))[:K_PART]
    return i, order, row[order], part


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--compressor", choices=sorted(COMPRESSED_LEN), default="gzip")
    parser.add_argument("--byte-table")
    args = parser.parse_args()
    set_compressor(args.compressor)
    set_byte_table(args.byte_table)

    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path, test_path = data / "train.txt", data / "test.txt"
    _, train_texts = read_split(train_path)
    _, test_texts = read_split(test_path)
    topk = min(args.topk, len(train_texts))

    # Refuse to resume into a directory computed from different data/settings
    meta = {"train_sha256": file_sha256(train_path), "test_sha256": file_sha256(test_path),
            "n_train": len(train_texts), "n_test": len(test_texts),
            "topk": topk, "chunk": args.chunk, "k_part": K_PART}
    if args.compressor != "gzip":  # gzip runs from before this option keep their meta.json
        meta["compressor"] = args.compressor
    if args.byte_table:  # likewise only added when used
        meta["byte_table_sha256"] = file_sha256(args.byte_table)
    meta_path = out / "meta.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta, f"{out} holds results for other data/settings"
    else:
        meta_path.write_text(json.dumps(meta, indent=2))

    rng = np.random.default_rng(0)
    check_gzip_equivalence([train_texts[i].encode("utf-8")
                            for i in rng.choice(len(train_texts), min(200, len(train_texts)), replace=False)]
                           + [test_texts[0].encode("utf-8") + b" " + train_texts[0].encode("utf-8"), b""])

    log = open(out / "progress.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    clen_path = out / "train_clen.npy"
    bin_path, offsets_path = out / "train_bytes.bin", out / "train_offsets.npy"
    if not offsets_path.exists():
        write_train_bytes(train_texts, bin_path, offsets_path)
    with Pool(args.workers, initializer=set_compressor, initargs=(args.compressor,)) as pool:
        if not clen_path.exists():
            lens = pool.map(clen, (_to_bytes(t) for t in train_texts), chunksize=1000)
            np.save(out / "train_clen.tmp.npy", np.array(lens, dtype=np.int64))
            os.replace(out / "train_clen.tmp.npy", clen_path)
    del train_texts  # workers read the memory-mapped copy

    starts = [s for s in range(0, len(test_texts), args.chunk)
              if not (out / f"chunk_{s:08d}.npz").exists()]
    say(f"start: {args.compressor}, {len(test_texts)} test x {meta['n_train']} train, {args.workers} workers, "
        f"{len(starts)} of {-(-len(test_texts) // args.chunk)} chunks to do")
    # One ordered stream over all remaining items (no barrier at chunk ends, so
    # workers never idle behind a slow item); a chunk is saved once all its
    # items have arrived.
    ends = [min(s + args.chunk, len(test_texts)) for s in starts]
    total = sum(e - s for s, e in zip(starts, ends))
    items = ((i, test_texts[i], topk) for s, e in zip(starts, ends) for i in range(s, e))
    t0, done, k, res = time.time(), 0, 0, []
    with Pool(args.workers, initializer=_init,
              initargs=(str(bin_path), str(offsets_path), str(clen_path), args.compressor,
                        args.byte_table)) as pool:
        for r in pool.imap(neighbours, items, chunksize=1):
            res.append(r)
            if len(res) < ends[k] - starts[k]:
                continue
            s, e = starts[k], ends[k]
            tmp = out / f"chunk_{s:08d}.tmp.npz"
            np.savez(tmp, test_idx=np.array([r[0] for r in res]), sort_idx=np.array([r[1] for r in res]),
                     sort_dist=np.array([r[2] for r in res]), part_idx=np.array([r[3] for r in res]))
            os.replace(tmp, out / f"chunk_{s:08d}.npz")
            done += e - s
            k, res = k + 1, []
            rate = done / (time.time() - t0)
            say(f"chunk {s}-{e} saved | {rate:.2f} test items/s | ETA {(total - done) / rate / 60:.1f} min")
    say("done")


if __name__ == "__main__":
    main()
