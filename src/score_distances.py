"""Re-score saved NCD neighbours under several kNN decision rules.

Reads either
  - the .npy chunks written by original_codebase/main_text.py --record (files
    named test_dis_idx_from_<a>_to_<b>.npy, each holding rows a..b-1 of the
    test x train distance matrix), or
  - the chunk_<start>.npz files written by src/fast_ncd.py (neighbours already
    selected on the full rows with the same np.argsort / np.argpartition calls)
plus the train/test label files, and reports:

  original     k=2, counted correct if the gold label is among the labels tied
               for the most votes (the authors' calc_acc with rand=False;
               what main_text.py --record --score prints)
  original_direct  same rule, but neighbours chosen with np.argpartition as in
               combine_dis_acc_single (what main_text.py --para prints); differs
               from "original" only when distances tie exactly
  fair_random  k=2, ties broken uniformly at random; accuracy is the exact
               expectation (1/|tied| when gold is tied), macro-F1 is averaged
               over random seeds
  k1           1-nearest neighbour (= k=2 with ties broken toward the closer one)

each on the full test set and on the test set with items whose exact text
occurs in the training set removed ("dedup").

Usage: python -I src/score_distances.py <data_dir> <distance_dir> <out_json> [k]
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

N_SEEDS = 100


def load_split(path):
    labels, texts = [], []
    for line in Path(path).read_text().strip().split("\n"):
        label, text = line.split("\t")
        labels.append(label)
        texts.append(text)
    return np.array(labels), texts


def load_matrix(distance_dir, n_test, n_train):
    chunks = []
    for f in Path(distance_dir).glob("test_dis_idx_from_*_to_*.npy"):
        start = int(re.search(r"from_(\d+)_to", f.name).group(1))
        chunks.append((start, np.load(f)))
    chunks.sort(key=lambda c: c[0])
    expected_start = 0
    for start, m in chunks:
        assert start == expected_start, f"missing rows before {start}"
        expected_start += m.shape[0]
    D = np.vstack([m for _, m in chunks])
    assert D.shape == (n_test, n_train), D.shape
    return D


def neighbours_from_matrix(D, k):
    # np.argsort (default kind) as in the original calc_acc, np.argpartition as
    # in combine_dis_acc_single
    order = np.argsort(D, axis=1)[:, :k + 1]
    part = np.array([np.argpartition(row, range(k))[:k] for row in D])
    return order, part, np.take_along_axis(D, order, axis=1)


def neighbours_from_fast(out_dir, n_test, k):
    meta = json.loads((Path(out_dir) / "meta.json").read_text())
    assert meta["n_test"] == n_test and meta["topk"] > k, meta
    assert k == meta["k_part"], f"fast_ncd.py stored argpartition neighbours for k={meta['k_part']} only"
    chunks = [np.load(f) for f in sorted(Path(out_dir).glob("chunk_*.npz"))]
    test_idx = np.concatenate([c["test_idx"] for c in chunks])
    assert np.array_equal(test_idx, np.arange(n_test)), "missing or extra test items (run not finished?)"
    order = np.concatenate([c["sort_idx"] for c in chunks])[:, :k + 1]
    dist = np.concatenate([c["sort_dist"] for c in chunks])[:, :k + 1]
    part = np.concatenate([c["part_idx"] for c in chunks])
    return order, part, dist


def tied_top_labels(nearest, train_labels):
    """For each test row, the set of labels tied for the most votes among its neighbours."""
    tied = []
    for row in nearest:
        counts = Counter(train_labels[row])
        top = max(counts.values())
        tied.append(sorted(lab for lab, c in counts.items() if c == top))
    return tied


def ci95(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


def score(gold, tied, nearest1, mask, tied_direct):
    gold = gold[mask]
    tied = [t for t, m in zip(tied, mask) if m]
    tied_direct = [t for t, m in zip(tied_direct, mask) if m]
    nearest1 = nearest1[mask]
    n = len(gold)
    res = {"n_test": int(n)}
    if n == 0:  # e.g. dedup of a test set that is entirely contained in train
        return res

    # How often the k neighbours disagree (only these items are affected by tie-breaking)
    res["frac_ties"] = float(np.mean([len(t) > 1 for t in tied]))

    acc = float(np.mean([g in t for g, t in zip(gold, tied)]))
    # Optimistic prediction: the gold label if it is tied, else the first tied label
    pred = np.array([g if g in t else t[0] for g, t in zip(gold, tied)])
    res["original"] = {"acc": acc, "ci95": ci95(acc, n),
                       "macro_f1": f1_score(gold, pred, average="macro")}

    acc = float(np.mean([g in t for g, t in zip(gold, tied_direct)]))
    pred = np.array([g if g in t else t[0] for g, t in zip(gold, tied_direct)])
    res["original_direct"] = {"acc": acc, "ci95": ci95(acc, n),
                              "macro_f1": f1_score(gold, pred, average="macro")}

    acc = float(np.mean([(g in t) / len(t) for g, t in zip(gold, tied)]))
    rng = np.random.default_rng(0)
    f1s = [f1_score(gold, np.array([t[rng.integers(len(t))] for t in tied]), average="macro")
           for _ in range(N_SEEDS)]
    res["fair_random"] = {"acc": acc, "ci95": ci95(acc, n),
                          "macro_f1": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s))}

    acc = float(np.mean(nearest1 == gold))
    res["k1"] = {"acc": acc, "ci95": ci95(acc, n),
                 "macro_f1": f1_score(gold, nearest1, average="macro")}
    return res


def main(data_dir, distance_dir, out_json, k=2):
    train_labels, train_texts = load_split(Path(data_dir) / "train.txt")
    test_labels, test_texts = load_split(Path(data_dir) / "test.txt")
    if (Path(distance_dir) / "meta.json").exists():
        order, part, dist = neighbours_from_fast(distance_dir, len(test_labels), k)
    else:
        D = load_matrix(distance_dir, len(test_labels), len(train_labels))
        order, part, dist = neighbours_from_matrix(D, k)

    tied = tied_top_labels(order[:, :k], train_labels)
    tied_direct = tied_top_labels(part, train_labels)
    nearest1 = train_labels[order[:, 0]]
    train_set = set(train_texts)
    dedup = np.array([t not in train_set for t in test_texts])

    out = {"k": k,
           # k-th and (k+1)-th nearest at exactly the same distance: which one is
           # used depends on the sort routine
           "frac_exact_tie_at_k": float(np.mean(dist[:, k - 1] == dist[:, k])),
           "full": score(test_labels, tied, nearest1, np.ones(len(dedup), bool), tied_direct),
           "dedup": score(test_labels, tied, nearest1, dedup, tied_direct)}
    Path(out_json).write_text(json.dumps(out, indent=2))

    print(f"{'subset':6} {'n':>5} {'ties':>6} | {'original_direct':>15} | {'original':>15} | "
          f"{'fair_random':>15} | {'k=1':>15}")
    for subset in ("full", "dedup"):
        r = out[subset]
        if r["n_test"] == 0:
            print(f"{subset:6} {0:>5}  (no test items left)")
            continue
        cells = [f"{r[m]['acc']:.3f}±{r[m]['ci95']:.3f}/{r[m]['macro_f1']:.3f}"
                 for m in ("original_direct", "original", "fair_random", "k1")]
        print(f"{subset:6} {r['n_test']:>5} {r['frac_ties']:>6.3f} | " + " | ".join(cells))
    print("cells: accuracy ± 95% CI / macro-F1")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(a) for a in sys.argv[4:]))
