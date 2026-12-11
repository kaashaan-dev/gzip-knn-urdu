"""CPU baselines from Table 3: TF-IDF + logistic regression, and TextLength + kNN.

TF-IDF+LR (Table 2: tok + tfidf + dict + lower): sklearn TfidfVectorizer(lowercase=True) with default
unigram tokenization, LogisticRegression(max_iter=1000) with defaults otherwise (the paper gives no
hyperparameters). Trained on the full training set.

TextLength+kNN: the character length is the only feature, k=2, scored like gzip (the authors' optimistic
rule, fair random tie-breaking, k=1). Neighbours are the k nearest lengths; among equal distances the
earlier training row wins (stable order). Many texts share a length, so this choice matters; it is
documented rather than tuned.

Reports accuracy and macro-F1 on the full test set, on the test set with exact train duplicates removed,
and (with --sample <dir>) on the 1,000-item sample used for gzip. Writes results/baselines/<dataset>.json.

Usage: python -I src/baselines.py <dataset> [--sample <processed dir with test_sample_indices.npy>]
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from score_distances import load_split

ROOT = Path(__file__).resolve().parent.parent
K = 2


def metrics(gold, pred, mask):
    if not mask.any():
        return None
    return {"n": int(mask.sum()), "acc": float(np.mean(gold[mask] == pred[mask])),
            "macro_f1": float(f1_score(gold[mask], pred[mask], average="macro"))}


def textlength_neighbours(train_len, test_len, k=K):
    order = np.argsort(train_len, kind="stable")
    sorted_len = train_len[order]
    pos = np.searchsorted(sorted_len, test_len)
    out = []
    for p, length in zip(pos, test_len):
        # the k nearest in 1-D lie within k sorted positions on either side
        cand = order[max(0, p - k):p + k]
        diff = np.abs(train_len[cand] - length)
        out.append(cand[np.lexsort((cand, diff))[:k]])
    return np.array(out)


def knn_predictions(nearest, train_labels, gold):
    """Per test item: optimistic prediction, fair expected correctness, k=1 prediction."""
    optimistic, fair = [], []
    for row, g in zip(nearest, gold):
        counts = Counter(train_labels[row])
        top = max(counts.values())
        tied = sorted(lab for lab, c in counts.items() if c == top)
        optimistic.append(g if g in tied else tied[0])
        fair.append((g in tied) / len(tied))
    return np.array(optimistic), np.array(fair), train_labels[nearest[:, 0]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--sample")
    args = parser.parse_args()

    data = ROOT / "data" / "processed" / args.dataset
    train_labels, train_texts = load_split(data / "train.txt")
    test_labels, test_texts = load_split(data / "test.txt")
    train_set = set(train_texts)
    masks = {"full": np.ones(len(test_labels), bool),
             "dedup": np.array([t not in train_set for t in test_texts])}
    if args.sample:
        sample = np.zeros(len(test_labels), bool)
        sample[np.load(ROOT / "data" / "processed" / args.sample / "test_sample_indices.npy")] = True
        masks["sample"] = sample
    out = {"dataset": args.dataset, "n_train": len(train_labels), "n_test": len(test_labels)}

    t0 = time.time()
    vec = TfidfVectorizer(lowercase=True)
    X_train = vec.fit_transform(train_texts)
    X_test = vec.transform(test_texts)
    clf = LogisticRegression(max_iter=1000).fit(X_train, train_labels)
    pred = clf.predict(X_test)
    out["tfidf_lr"] = {m: metrics(test_labels, pred, mask) for m, mask in masks.items()}
    out["tfidf_lr"]["vocab_size"] = len(vec.vocabulary_)
    out["tfidf_lr"]["seconds"] = round(time.time() - t0, 1)

    train_len = np.array([len(t) for t in train_texts])
    test_len = np.array([len(t) for t in test_texts])
    nearest = textlength_neighbours(train_len, test_len)
    optimistic, fair, k1 = knn_predictions(nearest, train_labels, test_labels)
    out["textlength"] = {}
    for m, mask in masks.items():
        if not mask.any():
            continue
        out["textlength"][m] = {"n": int(mask.sum()),
                                "original_acc": float(np.mean(optimistic[mask] == test_labels[mask])),
                                "fair_acc": float(fair[mask].mean()),
                                "k1_acc": float(np.mean(k1[mask] == test_labels[mask]))}

    dest = ROOT / "results" / "baselines"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.dataset}.json").write_text(json.dumps(out, indent=2))
    t, l = out["tfidf_lr"], out["textlength"]
    sub = "sample" if args.sample else "full"
    print(f"{args.dataset}: TF-IDF+LR acc {t[sub]['acc']:.3f} macro-F1 {t[sub]['macro_f1']:.3f} "
          f"({t['seconds']}s, vocab {t['vocab_size']:,}) | TextLength orig {l[sub]['original_acc']:.3f} "
          f"fair {l[sub]['fair_acc']:.3f} k=1 {l[sub]['k1_acc']:.3f}  [{sub}]", flush=True)


if __name__ == "__main__":
    main()
