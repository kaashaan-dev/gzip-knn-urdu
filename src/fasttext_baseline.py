"""fastText baseline (Table 3, Table 5, Appendix D) with the official fastText library (fasttext-wheel 0.9.2).

The paper trains its own fastText-style PyTorch model (Appendix C: embedding 256, Adam); here the original
library's supervised mode is used instead: dim=256, wordNgrams=2 (Table 2: +ngram), lowercased text,
epochs 20 for full data, 80 for 5/10-shot and 50 for 50/100-shot (Appendix C).
Learning rate: the library default (0.1) leaves this model badly undertrained (20News 0.226, Sogou 100-shot
0.396), so it is chosen from {0.1, 0.5, 1.0} on a 10% held-out part of the training set (seed 0), then the
model is retrained on the full training set; the test set is never used for tuning (the paper tuned on the
test set, Appendix C). The best lr depends on the amount of data (full-data AG News / Sogou pick 0.1, which
undertrains their few-shot models), so few-shot runs choose it per (dataset, n): train on the seed-0 n-shot
sample with each lr and score on 1,000 training examples outside that sample (seed 0); that lr is then used
for all seeds. This spends extra labelled data on choosing one setting only.
Training uses all cores, so results can vary slightly between runs (fastText is not deterministic when
multithreaded).

  full mode:     train on data/processed/<dataset>/train.txt, report accuracy / macro-F1 on the full test set,
                 the dedup test set and optionally the gzip sample -> results/baselines/fasttext_<dataset>.json
  fewshot mode:  train on the gzip few-shot trial files data/processed/fewshot/<dataset>_<n>shot_seed<s>/ and
                 report mean ± 95% t-interval over seeds -> results/baselines/fasttext_fewshot.json

Usage: python -I src/fasttext_baseline.py full <dataset> [--sample <dir>]
       python -I src/fasttext_baseline.py fewshot <dataset> --shots 5 10 50 100 --seeds 0 1 2 3 4
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import fasttext
import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from fewshot import mean_ci
from score_distances import load_split

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "baselines"
LR_GRID = (0.1, 0.5, 1.0)
LR_FILE = OUT / "fasttext_lr.json"


def select_lr(train_labels, train_texts, epoch):
    idx = np.random.default_rng(0).permutation(len(train_labels))
    n_val = max(1, len(idx) // 10)
    val, fit = idx[:n_val], idx[n_val:]
    texts = np.array(train_texts, dtype=object)
    scores = {}
    for lr in LR_GRID:
        model = train(train_labels[fit], list(texts[fit]), epoch, lr)
        scores[lr] = float(np.mean(predict(model, list(texts[val])) == train_labels[val]))
    return max(LR_GRID, key=lambda lr: scores[lr]), scores


def train(train_labels, train_texts, epoch, lr):
    tmp_dir = OUT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=tmp_dir, delete=False, encoding="utf-8") as f:
        f.write("\n".join(f"__label__{l} {t.lower()}" for l, t in zip(train_labels, train_texts)) + "\n")
        path = f.name
    try:
        return fasttext.train_supervised(path, dim=256, wordNgrams=2, epoch=epoch, lr=lr,
                                         thread=os.cpu_count(), verbose=0)
    finally:
        os.remove(path)


def predict(model, texts):
    labels, _ = model.predict([t.lower() for t in texts])
    return np.array([l[0].removeprefix("__label__") for l in labels])


def evaluate(gold, pred, mask):
    if not mask.any():
        return None
    return {"n": int(mask.sum()), "acc": float(np.mean(gold[mask] == pred[mask])),
            "macro_f1": float(f1_score(gold[mask], pred[mask], average="macro"))}


def full(dataset, sample):
    data = ROOT / "data" / "processed" / dataset
    train_labels, train_texts = load_split(data / "train.txt")
    test_labels, test_texts = load_split(data / "test.txt")
    lr, val_scores = select_lr(train_labels, train_texts, epoch=20)
    chosen = json.loads(LR_FILE.read_text()) if LR_FILE.exists() else {}
    chosen[dataset] = {"lr": lr, "validation_acc": val_scores}
    LR_FILE.write_text(json.dumps(chosen, indent=2))
    pred = predict(train(train_labels, train_texts, 20, lr), test_texts)
    train_set = set(train_texts)
    masks = {"full": np.ones(len(test_labels), bool),
             "dedup": np.array([t not in train_set for t in test_texts])}
    if sample:
        m = np.zeros(len(test_labels), bool)
        m[np.load(ROOT / "data" / "processed" / sample / "test_sample_indices.npy")] = True
        masks["sample"] = m
    res = {"dataset": dataset, "lr": lr, **{k: evaluate(test_labels, pred, v) for k, v in masks.items()}}
    (OUT / f"fasttext_{dataset}.json").write_text(json.dumps(res, indent=2))
    sub = "sample" if sample else "full"
    print(f"{dataset}: fastText acc {res[sub]['acc']:.3f} macro-F1 {res[sub]['macro_f1']:.3f} "
          f"(lr {lr}) [{sub}]", flush=True)


def fewshot(dataset, shots, seeds):
    path = OUT / "fasttext_fewshot.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    base_labels, base_texts = load_split(ROOT / "data" / "processed" / dataset / "train.txt")
    for n in shots:
        epoch = 80 if n <= 10 else 50
        trial0 = ROOT / "data" / "processed" / "fewshot" / f"{dataset}_{n}shot_seed0"
        used = set(np.load(trial0 / "train_indices.npy").tolist())
        pool = np.array([i for i in range(len(base_labels)) if i not in used])
        val = np.random.default_rng(0).choice(pool, min(1000, len(pool)), replace=False)
        fit_labels, fit_texts = load_split(trial0 / "train.txt")
        val_scores = {}
        for cand in LR_GRID:
            model = train(fit_labels, fit_texts, epoch, cand)
            val_scores[cand] = float(np.mean(predict(model, [base_texts[i] for i in val]) == base_labels[val]))
        lr = max(LR_GRID, key=lambda c: val_scores[c])
        accs = []
        for seed in seeds:
            trial = ROOT / "data" / "processed" / "fewshot" / f"{dataset}_{n}shot_seed{seed}"
            train_labels, train_texts = load_split(trial / "train.txt")
            test_labels, test_texts = load_split(trial / "test.txt")
            model = train(train_labels, train_texts, epoch, lr)
            accs.append(float(np.mean(predict(model, test_texts) == test_labels)))
        results[f"{dataset}_{n}shot"] = {"lr": lr, "validation_acc": val_scores, "accs": accs,
                                         "mean_ci95": mean_ci(accs)}
        m, ci = mean_ci(accs)
        print(f"{dataset} {n}-shot: fastText {m:.3f} ± {ci:.3f} (lr {lr})", flush=True)
        path.write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["full", "fewshot"])
    parser.add_argument("dataset")
    parser.add_argument("--sample")
    parser.add_argument("--shots", nargs="+", type=int, default=[5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "full":
        full(args.dataset, args.sample)
    else:
        fewshot(args.dataset, args.shots, args.seeds)


if __name__ == "__main__":
    main()
