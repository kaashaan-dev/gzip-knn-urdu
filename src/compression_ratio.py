"""Compression ratio and bits per character per dataset and compressor (Figure 4, Appendix F).

Following Appendix F, 1,000 random training texts (seed 0) plus the 1,000-item test sample;
ratio = UTF-8 bytes / compressed bytes (Section 6.1: original size / compressed size),
bpc = 8 * compressed bytes / characters. Appendix F does not say whether texts are compressed one
by one or together, so both are reported: "per_text" (each text separately, sizes summed) and
"joined" (all 2,000 texts joined with newlines, compressed once).
Writes results/compressors/compression_ratio.{json,md}.

Usage: python -I src/compression_ratio.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
import fast_ncd

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["ag_news_test1000_seed0", "dbpedia_test1000_seed0", "sogou_test1000_seed0"]
COMPRESSORS = ["gzip", "bz2", "lzma", "zstd"]


def texts(path):
    return [line.split("\t")[1] for line in open(path, encoding="utf-8").read().strip().split("\n")]


def main():
    rows = []
    for name in DATASETS:
        train = texts(ROOT / "data" / "processed" / name / "train.txt")
        idx = np.random.default_rng(0).choice(len(train), 1000, replace=False)
        sample = [train[i] for i in idx] + texts(ROOT / "data" / "processed" / name / "test.txt")
        raw = [t.encode("utf-8") for t in sample]
        n_bytes, n_chars = sum(map(len, raw)), sum(map(len, sample))
        joined = "\n".join(sample).encode("utf-8")
        for comp in COMPRESSORS:
            fast_ncd.set_compressor(comp)
            c = sum(fast_ncd.clen(b) for b in raw)
            cj = fast_ncd.clen(joined)
            rows.append({"dataset": name.split("_test")[0], "compressor": comp,
                         "per_text_ratio": round(n_bytes / c, 3), "per_text_bpc": round(8 * c / n_chars, 3),
                         "joined_ratio": round(len(joined) / cj, 3),
                         "joined_bpc": round(8 * cj / (n_chars + len(sample) - 1), 3)})
    out = ROOT / "results" / "compressors"
    out.mkdir(parents=True, exist_ok=True)
    (out / "compression_ratio.json").write_text(json.dumps(rows, indent=2))
    lines = ["| Dataset | Compressor | Ratio (per text) | bpc (per text) | Ratio (joined) | bpc (joined) |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['dataset']} | {r['compressor']} | {r['per_text_ratio']:.3f} | {r['per_text_bpc']:.3f} | "
              f"{r['joined_ratio']:.3f} | {r['joined_bpc']:.3f} |" for r in rows]
    (out / "compression_ratio.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
