"""Few-shot gzip + kNN: Table 5 (5-shot column) and Appendix D (Tables 11-13).

For each (dataset, n, seed):
  - sample n training examples per class without replacement (numpy default_rng(seed); the
    authors' pick_n_sample_from_each_class_given_dataset does the same with an unseeded
    np.random.choice) from data/processed/<dataset>/train.txt, kept in original file order
  - test on the full test set (data/processed/<dataset>/test.txt, hard-linked, not copied)
  - run src/fast_ncd.py and src/score_distances.py (resumable; finished trials are skipped)
Trials live in data/processed/fewshot/<dataset>_<n>shot_seed<seed>/ and results/fewshot/<same>/.
Finally writes results/fewshot/summary.{json,md}: mean ± 95% t-interval over seeds (as the
authors' utils.mean_confidence_interval) for the original, fair and k=1 rules.

Compressor comparison (Section 6.1): --compressor bz2|lzma|zstd with --results-group
compressors/<name> writes to results/compressors/<name>/<trial>/ instead of results/fewshot/.

Usage: python -I src/fewshot.py --datasets ag_news dbpedia sogou --shots 5 10 50 100 \
           --seeds 0 1 2 3 4 [--workers N] [--compressor gzip] [--results-group fewshot] [--summary-only]
"""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.stats

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
RULES = ("original_direct", "original", "fair_random", "k1")


def read_lines(path):
    return open(path, encoding="utf-8").read().strip().split("\n")


def prepare_trial(dataset, n, seed):
    base = ROOT / "data" / "processed" / dataset
    trial = ROOT / "data" / "processed" / "fewshot" / f"{dataset}_{n}shot_seed{seed}"
    if (trial / "train.txt").exists():
        return trial
    lines = read_lines(base / "train.txt")
    by_label = defaultdict(list)
    for i, line in enumerate(lines):
        by_label[line.split("\t")[0]].append(i)
    rng = np.random.default_rng(seed)
    chosen = []
    for label in sorted(by_label):
        idx = by_label[label]
        assert len(idx) >= n, f"{dataset}: class {label} has only {len(idx)} training examples"
        chosen += [idx[j] for j in rng.choice(len(idx), n, replace=False)]
    chosen.sort()
    trial.mkdir(parents=True, exist_ok=True)
    np.save(trial / "train_indices.npy", np.array(chosen))
    (trial / "train.tmp").write_text("\n".join(lines[i] for i in chosen) + "\n", encoding="utf-8")
    if not (trial / "test.txt").exists():
        os.link(base / "test.txt", trial / "test.txt")
    os.replace(trial / "train.tmp", trial / "train.txt")
    return trial


def run_trial(trial, workers, compressor, group, byte_table=None):
    out = ROOT / "results" / group / trial.name
    scores = out / "scores.json"
    if scores.exists():
        return json.loads(scores.read_text())
    extra = ["--byte-table", str(byte_table)] if byte_table else []
    subprocess.run([PY, "-I", str(ROOT / "src" / "fast_ncd.py"), str(trial), str(out / "fast"),
                    "--workers", str(workers), "--chunk", "1000", "--compressor", compressor] + extra,
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PY, "-I", str(ROOT / "src" / "score_distances.py"), str(trial), str(out / "fast"),
                    str(scores)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(scores.read_text())


def mean_ci(values, confidence=0.95):
    a = np.array(values, dtype=float)
    if len(a) < 2:
        return float(a.mean()), float("nan")
    return float(a.mean()), float(scipy.stats.sem(a) * scipy.stats.t.ppf((1 + confidence) / 2, len(a) - 1))


def summarize(group):
    trials = defaultdict(list)
    for f in sorted((ROOT / "results" / group).glob("*/scores.json")):
        dataset, shot, seed = f.parent.name.rsplit("_", 2)
        trials[(dataset, int(shot.removesuffix("shot")))].append(json.loads(f.read_text()))
    summary = []
    for (dataset, n), runs in sorted(trials.items()):
        row = {"dataset": dataset, "shots": n, "trials": len(runs)}
        for subset in ("full", "dedup"):
            for rule in RULES:
                accs = [r[subset][rule]["acc"] for r in runs if r[subset]["n_test"]]
                row[f"{subset}_{rule}"] = mean_ci(accs) if accs else None
        summary.append(row)
    out = ROOT / "results" / group
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fmt = lambda v: "–" if v is None else f"{v[0]:.3f} ± {v[1]:.3f}"
    lines = [f"# Few-shot kNN (k=2), results/{group}: mean ± 95% t-interval over trials", "",
             "| Dataset | Shots | Trials | orig (--para) | orig (--score) | fair | k=1 | dedup fair |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['shots']} | {r['trials']} | " + " | ".join(
            fmt(r[f"full_{rule}"]) for rule in RULES) + f" | {fmt(r['dedup_fair_random'])} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=[])
    parser.add_argument("--shots", nargs="+", type=int, default=[5, 10, 50, 100])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--compressor", default="gzip")
    parser.add_argument("--results-group", default="fewshot")
    parser.add_argument("--byte-table", help="single-byte encoding table (Urdu novelty), passed to fast_ncd.py")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        for dataset in args.datasets:
            for n in args.shots:
                for seed in args.seeds:
                    trial = prepare_trial(dataset, n, seed)
                    acc = run_trial(trial, args.workers, args.compressor, args.results_group,
                                    args.byte_table)["full"]["original"]["acc"]
                    print(f"{trial.name}: original {acc:.3f}", flush=True)
    summarize(args.results_group)


if __name__ == "__main__":
    main()
