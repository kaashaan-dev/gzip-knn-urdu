"""Table 6: the compressor-based cross-entropy method ("gzip (ce)", Section 6.2) vs gzip kNN.

Procedure as listed in the paper (after Russell, 2010):
  1. for each class c, concatenate all training samples of c into one document d_c
  2. compress it: C(d_c)
  3. concatenate the test sample d_u to d_c and compress: C(d_c d_u)
  4. predict argmin_c C(d_c d_u) - C(d_c)
The paper does not give the separator; texts are joined with a single space, as gzip kNN joins pairs.
Ties (rare) go to the first class in sorted label order. C = gzip length (zlib level 9 + 12 bytes,
checked against gzip.compress in fast_ncd.py).

Setting (Table 6): 100-shot training samples and the 1,000-item test samples, 5 trials — the same trial
files as the gzip kNN runs in results/compressors/gzip/, so both methods see identical data.
Writes results/table6/<trial>.json and results/table6/summary.md (with gzip kNN from the existing runs).

Usage: python -I src/gzip_ce.py --datasets ag_news_test1000_seed0 ... [--seeds 0 1 2 3 4] [--workers N]
       python -I src/gzip_ce.py --toy
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from fast_ncd import gzip_len
from fewshot import mean_ci, prepare_trial
from score_distances import load_split

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "table6"
SHOTS = 100

_docs = None  # [(label, d_c bytes, C(d_c))] per worker


def _init(docs):
    global _docs
    _docs = docs


def _predict(text):
    t = b" " + text.encode("utf-8")
    increases = [gzip_len(d + t) - c for _, d, c in _docs]
    return _docs[int(np.argmin(increases))][0]  # argmin returns the first minimum


def class_documents(train_labels, train_texts):
    docs = []
    for c in sorted(set(train_labels.tolist())):
        d = " ".join(t for l, t in zip(train_labels, train_texts) if l == c).encode("utf-8")
        docs.append((c, d, gzip_len(d)))
    return docs


def predict_all(train_labels, train_texts, test_texts, workers):
    docs = class_documents(train_labels, train_texts)
    with Pool(workers, initializer=_init, initargs=(docs,)) as pool:
        return np.array(pool.map(_predict, test_texts, chunksize=8))


def toy():
    labels = np.array(["animals"] * 3 + ["finance"] * 3)
    texts = ["the cat sat on the mat", "a dog chased the cat", "the cat and the dog slept",
             "stock market shares rose", "the bank raised interest rates", "shares fell on the stock market"]
    tests = ["the cat sat with the dog", "stock market shares fell"]
    pred = predict_all(labels, texts, tests, workers=2)
    print("toy predictions:", list(pred), "| expected: ['animals', 'finance']")
    assert list(pred) == ["animals", "finance"]


def run(datasets, seeds, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        for seed in seeds:
            trial = prepare_trial(dataset, SHOTS, seed)
            out = OUT / f"{trial.name}.json"
            if out.exists():
                continue
            train_labels, train_texts = load_split(trial / "train.txt")
            test_labels, test_texts = load_split(trial / "test.txt")
            pred = predict_all(train_labels, train_texts, test_texts, workers)
            acc = float(np.mean(pred == test_labels))
            out.write_text(json.dumps({"trial": trial.name, "acc": acc, "n_test": len(test_labels)}, indent=2))
            print(f"{trial.name}: gzip (ce) {acc:.3f}", flush=True)


def summarize(datasets, seeds):
    paper = {"ag_news": ((0.739, 0.046), (0.752, 0.041)), "sogou": ((0.741, 0.076), (0.862, 0.033)),
             "dbpedia": ((0.880, 0.010), (0.852, 0.008)), "yahoo": ((0.408, 0.012), (0.352, 0.014))}
    fmt = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}"
    lines = ["| Dataset | gzip (ce) paper | gzip (ce) ours | gzip (kNN) paper | gzip (kNN) ours, authors' scoring | "
             "gzip (kNN) ours, fair tie-break |", "|---|---|---|---|---|---|"]
    for dataset in datasets:
        key = dataset.split("_test")[0]
        ce, knn, fair = [], [], []
        for seed in seeds:
            name = f"{dataset}_{SHOTS}shot_seed{seed}"
            ce.append(json.loads((OUT / f"{name}.json").read_text())["acc"])
            s = json.loads((ROOT / "results" / "compressors" / "gzip" / name / "scores.json").read_text())["full"]
            knn.append(s["original"]["acc"])
            fair.append(s["fair_random"]["acc"])
        p_ce, p_knn = paper[key]
        lines.append(f"| {key} | {fmt(p_ce)} | {fmt(mean_ci(ce))} | {fmt(p_knn)} | {fmt(mean_ci(knn))} | "
                     f"{fmt(mean_ci(fair))} |")
    (OUT / "summary.md").write_text(
        "# Table 6: gzip cross-entropy vs gzip kNN, 100-shot, 1,000 test items, mean ± 95% t-interval over "
        f"{len(seeds)} trials\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--toy", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.toy:
        toy()
        return
    if not args.summary_only:
        run(args.datasets, args.seeds, args.workers)
    summarize(args.datasets, args.seeds)


if __name__ == "__main__":
    main()
