"""Check src/fast_ncd.py against the authors' recorded distance matrices.

For a dataset with both results/<name>/distance/<loader>/gzip (from the
unmodified main_text.py --record) and results/<name>/fast (from fast_ncd.py),
checks that the stored top-k neighbour indices, their distances (bitwise) and
the argpartition neighbours equal those computed from the authors' matrix.

Usage: python -I src/validate_fast.py <name> <loader> [<results_name> <compressor>]
(results_name defaults to name, compressor to gzip; e.g. a bz2 few-shot trial lives in
results/compressors/bz2/<trial> with the authors' matrices under distance/custom/bz2)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from score_distances import load_matrix, load_split


def main(name, loader, results_name=None, compressor="gzip"):
    root = Path(__file__).resolve().parent.parent
    results = root / "results" / (results_name or name)
    train, _ = load_split(root / "data" / "processed" / name / "train.txt")
    test, _ = load_split(root / "data" / "processed" / name / "test.txt")
    D = load_matrix(results / "distance" / loader / compressor, len(test), len(train))
    chunks = [np.load(f) for f in sorted((results / "fast").glob("chunk_*.npz"))]
    sort_idx = np.concatenate([c["sort_idx"] for c in chunks])
    sort_dist = np.concatenate([c["sort_dist"] for c in chunks])
    part_idx = np.concatenate([c["part_idx"] for c in chunks])

    order = np.argsort(D, axis=1)[:, :sort_idx.shape[1]]
    checks = {
        "neighbour indices": np.array_equal(sort_idx, order),
        "distances (bitwise)": np.array_equal(sort_dist, np.take_along_axis(D, order, axis=1)),
        "argpartition neighbours": np.array_equal(
            part_idx, np.array([np.argpartition(r, range(part_idx.shape[1]))[:part_idx.shape[1]] for r in D])),
    }
    print(f"{(results_name or name):18} " + " | ".join(f"{k}: {'OK' if v else 'MISMATCH'}" for k, v in checks.items()))
    return all(checks.values())


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)
