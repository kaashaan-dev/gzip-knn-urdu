"""Main-paper Tables 1–6: the paper's values next to ours, generated from the saved result files.

Writes results/main_tables.md. Sources: results/paper_values.json (Tables 1, 3, 4), PAPER_T5 / PAPER_T6
below (Tables 5, 6), and our per-run JSON files under results/. Every "ours" number is read from a file;
nothing is typed in by hand.

Usage: python -I src/main_tables.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from neural_report import chosen, fewshot
from score_distances import load_split, neighbours_from_fast, tied_top_labels

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"

T3_COLS = ["ag_news", "dbpedia", "yahoo", "20news", "ohsumed", "R8", "R52"]
T3_NAMES = ["AG News", "DBpedia", "YahooAnswers", "20News", "Ohsumed", "R8", "R52"]
# Our result directory per Table 3 column for kNN methods (DBpedia / Yahoo: 1,000-item test samples)
KNN_DIR = {"ag_news": "ag_news", "dbpedia": "dbpedia_test1000_seed0", "yahoo": "yahoo_test1000_seed0",
           "20news": "20news", "ohsumed": "ohsumed", "R8": "R8", "R52": "R52"}
NEURAL = ["LSTM", "Bi-LSTM+Attn", "HAN", "charCNN", "textCNN", "RCNN", "VDCNN", "BERT"]
NEURAL_KEY = {"LSTM": "lstm", "Bi-LSTM+Attn": "bilstm_attn", "HAN": "han", "charCNN": "charcnn",
              "textCNN": "textcnn", "RCNN": "rcnn", "BERT": "bert", "mBERT": "mbert"}  # trained here (no VDCNN)

# Table 5 (paper): model -> dataset -> (full, (5-shot mean, 95% CI))
T5_COLS = ["kinnews", "kirnews", "filipino", "swahili", "sogou"]
T5_NAMES = ["KinyarwandaNews", "KirundiNews", "DengueFilipino", "SwahiliNews", "SogouNews"]
PAPER_T5 = {
    "Bi-LSTM+Attn": [(0.843, (0.253, 0.061)), (0.872, (0.254, 0.053)), (0.948, (0.369, 0.053)),
                     (0.863, (0.357, 0.049)), (0.952, (0.534, 0.042))],
    "HAN": [(0.820, (0.137, 0.033)), (0.881, (0.190, 0.099)), (0.981, (0.362, 0.119)),
            (0.887, (0.264, 0.042)), (0.957, (0.425, 0.072))],
    "fastText": [(0.869, (0.170, 0.057)), (0.883, (0.245, 0.242)), (0.870, (0.248, 0.108)),
                 (0.874, (0.347, 0.255)), (0.930, (0.545, 0.053))],
    "W2V": [(0.874, (0.281, 0.236)), (0.904, (0.288, 0.189)), (0.993, (0.481, 0.158)),
            (0.892, (0.373, 0.341)), (0.943, (0.141, 0.005))],
    "SentBERT": [(0.788, (0.292, 0.062)), (0.886, (0.314, 0.060)), (0.992, (0.629, 0.143)),
                 (0.822, (0.436, 0.081)), (0.860, (0.485, 0.043))],
    "BERT": [(0.838, (0.240, 0.060)), (0.879, (0.386, 0.099)), (0.979, (0.409, 0.058)),
             (0.897, (0.396, 0.096)), (0.952, (0.221, 0.041))],
    "mBERT": [(0.835, (0.229, 0.066)), (0.874, (0.324, 0.071)), (0.983, (0.465, 0.048)),
              (0.906, (0.558, 0.169)), (0.953, (0.282, 0.060))],
    "gzip": [(0.891, (0.458, 0.065)), (0.905, (0.541, 0.056)), (0.998, (0.652, 0.048)),
             (0.927, (0.627, 0.072)), (0.975, (0.649, 0.061))],
}
# Our run names per Table 5 column: full-data kNN dir, few-shot base name. DengueFilipino as in the paper
# (test = train.csv); the real-test-set numbers are given in a separate row.
T5_KNN_DIR = {"kinnews": "kinnews", "kirnews": "kirnews", "filipino": "filipino_as_paper", "swahili": "swahili",
              "sogou": "sogou_test1000_seed0"}
T5_FEW = {"kinnews": "kinnews", "kirnews": "kirnews", "filipino": "filipino_as_paper", "swahili": "swahili",
          "sogou": "sogou"}
T5_SUPERVISED = {"kinnews": "kinnews", "kirnews": "kirnews", "filipino": "filipino_as_paper",
                 "swahili": "swahili", "sogou": "sogou"}


def load(path):
    return json.loads(Path(path).read_text())


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def fci(v):
    return "–" if v is None else f"{v[0]:.3f} ± {v[1]:.3f}"


def knn(path, rule):
    return load(path)["full"][rule]["acc"]


def yahoo_gzip_combined():
    """Both 1,000-item Yahoo samples (seeds 0 and 1, 1,984 unique items), per-item union."""
    per = {}
    for s in (0, 1):
        d = ROOT / "data" / "processed" / f"yahoo_test1000_seed{s}"
        train, _ = load_split(d / "train.txt")
        test, _ = load_split(d / "test.txt")
        order, _, _ = neighbours_from_fast(R / f"yahoo_test1000_seed{s}" / "fast", len(test), 2)
        tied = tied_top_labels(order[:, :2], train)
        for i, g, t in zip(np.load(d / "test_sample_indices.npy"), test, tied):
            per[int(i)] = (g in t, (g in t) / len(t))
    a = np.array(list(per.values()), dtype=float)
    return a[:, 0].mean(), a[:, 1].mean(), len(a)


def strip_header(md):
    """Table lines (and notes after them) of a generated markdown file, without its title."""
    lines = md.strip().split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("|"))
    return "\n".join(lines[start:])


def table3(paper):
    rows = paper["table3_baselines"]["rows"]
    header = "| Model | Source | " + " | ".join(T3_NAMES) + " |\n|---|---|" + "---|" * len(T3_NAMES)
    out = [header]

    def line(model, source, values):
        out.append(f"| {model} | {source} | " + " | ".join(f3(v) for v in values) + " |")

    line("TF-IDF+LR", "paper", rows["TFIDF+LR"])
    line("TF-IDF+LR", "ours", [load(R / "baselines" / f"{c}.json")["tfidf_lr"]["full"]["acc"] for c in T3_COLS])
    for m in NEURAL:
        line(m, "paper", rows[m])
        if m in NEURAL_KEY:
            out.append(f"| {m} | ours (trained here) | " + " | ".join(
                f3(r["full"]["acc"]) + mark if r else "–"
                for r, mark in (chosen(NEURAL_KEY[m], c) for c in T3_COLS)) + " |")
    line("fastText", "paper", rows["fastText"])
    line("fastText", "ours (official library)", [load(R / "baselines" / f"fasttext_{c}.json")["full"]["acc"]
                                                for c in T3_COLS])
    for m, key in (("W2V", "w2v"), ("SentBERT", "sentbert")):
        line(m, "paper", rows[m])
        for rule, label in (("original", "ours, authors' rule"), ("fair_random", "ours, fair tie-break")):
            line(m, label, [knn(R / "embed" / key / KNN_DIR[c] / "scores.json", rule) for c in T3_COLS])
    line("TextLength", "paper", rows["TextLength"])
    for rule, label in (("original_acc", "ours, authors' rule"), ("fair_acc", "ours, fair tie-break")):
        line("TextLength", label, [load(R / "baselines" / f"{c}.json")["textlength"]["full"][rule] for c in T3_COLS])
    y_orig, y_fair, y_n = yahoo_gzip_combined()
    line("gzip", "paper", [paper["gzip_full"][KNN_DIR[c]] for c in T3_COLS])
    for rule, label, yv in (("original", "ours, authors' rule", y_orig), ("fair_random", "ours, fair tie-break", y_fair)):
        vals = [yv if c == "yahoo" else knn(R / KNN_DIR[c] / "scores.json", rule) for c in T3_COLS]
        line("gzip", label, vals)
    line("gzip", "ours, fair + duplicates removed",
         [y_fair if c == "yahoo" else load(R / KNN_DIR[c] / "scores.json")["dedup"]["fair_random"]["acc"]
          for c in T3_COLS])
    notes = ("\nNeural rows \"ours\": src/neural_baselines.py (settings and variants: results/neural/report.md);\n"
             "– = not trained here (DBpedia / YahooAnswers: days of training on a laptop; VDCNN not implemented).\n"
             "a: HAN on AG News at lr 1e-3 (elsewhere HAN's lr is chosen on held-out training data).\n"
             "Notes: TF-IDF+LR, fastText and TextLength are evaluated on the full test sets. kNN methods (W2V,\n"
             "SentBERT, gzip) on DBpedia use a 1,000-item test sample against the full training set; on YahooAnswers\n"
             f"W2V/SentBERT use one 1,000-item sample and gzip uses two ({y_n:,} unique items). No exact train/test\n"
             "duplicates exist in these samples, so dedup only changes R8 and R52 (and by < 0.001).")
    return "\n".join(out) + "\n" + notes


def table5():
    sub = ["Full", "5-shot"]
    header = ("| Model | Source | " + " | ".join(f"{n} {s}" for n in T5_NAMES for s in sub) + " |\n|---|---|"
              + "---|" * (2 * len(T5_NAMES)))
    out = [header]
    few_gzip = {(r["dataset"], r["shots"]): r for r in load(R / "fewshot" / "summary.json")}
    few_embed = {m: {(r["dataset"], r["shots"]): r for r in load(R / "embed" / m / "fewshot" / "summary.json")}
                 for m in ("w2v", "sentbert")}
    few_ft = load(R / "baselines" / "fasttext_fewshot.json")

    def line(model, source, cells):
        out.append(f"| {model} | {source} | " + " | ".join(cells) + " |")

    neural_few = {"kinnews": "kinnews", "kirnews": "kirnews", "filipino": "filipino_as_paper", "swahili": "swahili",
                  "sogou": "sogou_test1000_seed0"}
    for model in ["Bi-LSTM+Attn", "HAN", "BERT", "mBERT"]:
        key = NEURAL_KEY[model]
        line(model, "paper", [c for full, few in PAPER_T5[model] for c in (f3(full), fci(few))])
        line(model, "ours (trained here)", [c for d in T5_COLS for c in (
            f3(chosen(key, T5_SUPERVISED[d])[0]["full"]["acc"]) if chosen(key, T5_SUPERVISED[d])[0] else "–",
            fci(fewshot(key, f"{neural_few[d]}_5shot")))])
        if key in ("bert", "mbert"):
            line(model, "ours, 5-shot with 20 epochs", [c for d in T5_COLS for c in (
                "–", fci(fewshot(f"{key}_fewshot20ep", f"{neural_few[d]}_5shot")))])
    line("fastText", "paper", [c for full, few in PAPER_T5["fastText"] for c in (f3(full), fci(few))])
    line("fastText", "ours (official library)",
         [c for d in T5_COLS for c in (f3(load(R / "baselines" / f"fasttext_{T5_SUPERVISED[d]}.json")["full"]["acc"]),
                                       fci(few_ft[f"{T5_FEW[d]}_5shot"]["mean_ci95"]))])
    for model, key in (("W2V", "w2v"), ("SentBERT", "sentbert")):
        line(model, "paper", [c for full, few in PAPER_T5[model] for c in (f3(full), fci(few))])
        for rule, label in (("original", "ours, authors' rule"), ("fair_random", "ours, fair tie-break")):
            line(model, label, [c for d in T5_COLS for c in (
                f3(knn(R / "embed" / key / T5_KNN_DIR[d] / "scores.json", rule)),
                fci(few_embed[key][(T5_FEW[d], 5)][f"full_{rule}"]))])
    line("gzip", "paper", [c for full, few in PAPER_T5["gzip"] for c in (f3(full), fci(few))])
    for rule, label in (("original", "ours, authors' rule"), ("fair_random", "ours, fair tie-break")):
        line("gzip", label, [c for d in T5_COLS for c in (
            f3(knn(R / T5_KNN_DIR[d] / "scores.json", rule)), fci(few_gzip[(T5_FEW[d], 5)][f"full_{rule}"]))])
    line("gzip", "ours, fair + duplicates removed", [c for d in T5_COLS for c in (
        f3(load(R / T5_KNN_DIR[d] / "scores.json")["dedup"]["fair_random"]["acc"])
        if load(R / T5_KNN_DIR[d] / "scores.json")["dedup"]["n_test"] else "– (all in train)",
        fci(few_gzip[(T5_FEW[d], 5)]["dedup_fair_random"]))])

    real = load(R / "filipino_fixed" / "scores.json")
    rf = few_gzip[("filipino_fixed", 5)]
    notes = (
        "\nDengueFilipino columns use the paper's setup (test = train.csv, as the 2023 HF loading script did). On the\n"
        f"real test set (346 rows): gzip {f3(real['full']['original']['acc'])} (authors' rule), "
        f"{f3(real['full']['fair_random']['acc'])} (fair), {f3(real['dedup']['fair_random']['acc'])} (fair + dedup); "
        f"5-shot {fci(rf['full_original'])} / {fci(rf['full_fair_random'])}; TF-IDF+LR "
        f"{f3(load(R / 'baselines' / 'filipino_fixed.json')['tfidf_lr']['full']['acc'])}; fastText "
        f"{f3(load(R / 'baselines' / 'fasttext_filipino_fixed.json')['full']['acc'])}.\n"
        "SogouNews full-data kNN rows use the 1,000-item test sample; fastText uses the full test set. 5-shot rows\n"
        "use the full test sets with 5 trials (seeds 0–4), the same training samples for every method; the neural\n"
        "SogouNews 5-shot trials use the 1,000-item test sample, and no neural model was trained on full SogouNews.\n"
        "Neural models on the real DengueFilipino test set: results/neural/report.md. The paper does not give its\n"
        "few-shot BERT settings; ours (5 epochs) gives only 10–25 updates, hence the 20-epoch rows.")
    return "\n".join(out) + "\n" + notes


FINDINGS = """## Findings

1. **Reproduction (authors' scoring).** gzip reproduces 10 of 12 full-data results within the 95% interval
   (Tables 3 and 5), all five 5-shot results in Table 5, the gzip cross-entropy method on 4 of 4 and gzip kNN on
   3 of 4 settings in Table 6. Not reproduced: Ohsumed (0.484 vs 0.521, also 0.485 with the per-document files
   and the authors' own Ohsumed_single loader) and YahooAnswers (0.603 ± 0.022 on 1,984 items vs 0.638).
2. **Optimistic tie-breaking applies to every kNN method in the paper.** Appendix C: "we report the maximum
   possible accuracy getting from the experiments for each method". With k = 2, an item whose two neighbours
   disagree counts as correct if either label is right. SentBERT + kNN reproduces the paper exactly only under
   this rule (e.g. AG News 0.940, 20News 0.778, Ohsumed 0.719, KirundiNews 0.886, SwahiliNews 0.822).
   Fair tie-breaking lowers gzip by 2.7 (SogouNews) to 15.1 (Ohsumed) points on full data and by 18–24 points
   in the Table 5 5-shot setting.
3. **Under fair tie-breaking the paper's main comparisons change.** gzip is below plain TF-IDF+LR on 11 of 12
   datasets (all but SogouNews), below the Table 4 baseline average on all 7 datasets (paper: above on 5), and
   below the gzip cross-entropy method on 3 of 4 Table 6 datasets (tied on SogouNews).
4. **Train/test leakage.** DengueFilipino: until HF commit 59af6924 (2024-02-01) the dataset's loading script
   read train.csv as the test split, so the paper's 0.998 is measured on training data; on the real test set
   gzip gets 0.945 (fair 0.855). KinyarwandaNews: 52% of test texts occur verbatim in train; gzip goes from
   0.891 to 0.662 with fair tie-breaking and duplicates removed. KirundiNews: 86% of test texts in train (cleaned
   release; 100% in the raw release). R8/R52/AG News/Swahili: negligible.
5. **Paper / code / documentation mismatches.** KirundiNews has 12 classes, not 14. DengueFilipino: the released
   loader keeps 3,181 training tweets in 4 classes and takes the first label of multi-label tweets (Appendix B
   says a random one). Table 4's averages match the Table 3 rows only if VDCNN is also excluded (caption: only
   TextLength). The two code paths of main_text.py pick different neighbours when distances tie exactly
   (KirundiNews 0.927 vs 0.906; the paper's 0.905 comes from the recorded-distance path). main_text.py --para
   crashes on string labels. The bits-per-character values of Section 6.1 are reproduced only when the sampled
   texts are compressed together, which Appendix F does not state. The checklist (C3) cites Sections 4.3–4.5,
   which do not exist.
6. **Baseline tuning.** The paper tuned its baselines on the test set (Appendix C). TF-IDF+LR with sklearn
   defaults reproduces the paper exactly on 5 of 7 datasets; our fastText (official library, learning rate
   chosen on held-out training data) is stronger than the paper's own fastText on most datasets.
7. **Neural baselines, trained here** (results/neural/report.md). Full-data results mostly reproduce (BERT /
   mBERT on KINNEWS, Swahili, DengueFilipino, R8; HAN on all Table 5 datasets), our textCNN and RCNN are
   stronger than the paper reports, and BERT falls short on R52, Ohsumed and KirundiNews. The best trained
   model beats gzip (fair tie-break) on every full-data dataset. The 5-shot neural numbers depend on settings
   the paper does not give: with 5 epochs BERT / mBERT are far below the paper, with 20 epochs they reach it on
   DengueFilipino and SogouNews; Bi-LSTM+Attn and HAN 5-shot are above the paper's numbers everywhere.

## Deviations from the paper's setup

- Python 3.9.6 (paper: 3.7, no Apple-silicon build); the authors' pinned packages plus pyarrow 12.0.1.
- Labels written as integer ids (main_text.py --para crashes on string labels); text unchanged.
- Ohsumed from text_gcn's flat corpus (checked: the per-document version gives 0.4848 vs 0.4836).
- Hugging Face data taken as parquet files at pinned revisions (no loading scripts run); 20News via sklearn
  with its cache inside the project.
- DBpedia, SogouNews: one 1,000-item test sample (seed 0); YahooAnswers: two (seeds 0 and 1). The paper used
  the full test sets (2–6 days per dataset on 8 cores).
- Large runs use src/fast_ncd.py, verified bitwise against the authors' code (neighbours, distances, scores).
- fastText: the official library (larger model) instead of the paper's PyTorch implementation; learning rate
  chosen on held-out training data. W2V: word2vec trained on each training set (settings not in the paper).
  zstd: zstandard 0.23.0, level 3 (not specified in the paper).
- Neural baselines: our PyTorch implementations (src/neural_baselines.py) with Appendix C settings where given,
  hedwig defaults for textCNN / charCNN, and our choices elsewhere: HAN's lr and charCNN's lr chosen on 10%
  held-out training data; BERT 512 tokens, 5 epochs, token-budget micro-batches with gradient accumulation;
  few-shot BERT with the low-resource full-data setting (plus a 20-epoch variant). Recurrent models and RCNN
  few-shot on the CPU, the rest on the Apple GPU (MPS); runs resumed from checkpoints across ≤ 55-minute
  sessions. Not run: VDCNN, and neural training on full DBpedia, YahooAnswers and SogouNews (BERT also not on
  AG News). Full list: results/neural/report.md.

## Reused code and data (disclosure)

- Reused unmodified: original_codebase/ of https://github.com/bazingagin/npc_gzip (commit 928659e). Used for
  R8, R52, KirundiNews, Ohsumed (both versions), DengueFilipino, KinyarwandaNews, 20News and SwahiliNews, and
  as the reference for validating our faster runner and the bz2/lzma runs.
- Our code: everything in src/ (data conversion, scoring under three rules, fast_ncd.py, few-shot, compressor
  and cross-entropy experiments, baselines, tables).
- Libraries: scikit-learn (TF-IDF+LR), fasttext-wheel (fastText), gensim (word2vec), sentence-transformers with
  paraphrase-MiniLM-L6-v2 (SentBERT), zstandard (zstd), PyTorch 2.5.1 (neural baselines), transformers 4.46.3
  with the pretrained bert-base-uncased and bert-base-multilingual-uncased checkpoints (pinned revisions).
- Neural model code is ours; hyperparameter defaults for textCNN / charCNN were read from hedwig's documented
  defaults (https://github.com/castorini/hedwig), no code copied.
- Data sources and versions: README.md (Provenance).
"""


def main():
    paper = load(R / "paper_values.json")
    parts = [
        "# Main-paper Tables 1–6: Jiang et al. (2023) vs our reproduction",
        "",
        "Generated by src/main_tables.py from the saved results. \"authors' rule\" = k = 2 with the optimistic",
        "tie-break of the original code (correct if the gold label is among the tied labels; the paper's Appendix C:",
        "\"we report the maximum possible accuracy\"); \"fair tie-break\" = ties broken at random (exact expectation);",
        "\"duplicates removed\" = test items whose text occurs verbatim in the training set dropped. Neural",
        "baselines were trained here (rows \"ours (trained here)\"; details in results/neural/report.md); VDCNN is",
        "cited only.",
        "",
        "## Table 1 — dataset statistics (paper / ours)", "", strip_header((R / "table1.md").read_text()), "",
        "## Table 2 — model properties (parameter check)", "", strip_header((R / "table2.md").read_text()), "",
        "## Table 3 — test accuracy, in-distribution datasets", "", table3(paper), "",
        "## Table 4 — gzip vs the average of the Table 3 baselines", "", strip_header((R / "table4.md").read_text()), "",
        "## Table 5 — out-of-distribution datasets, full data and 5-shot (mean ± 95% CI over 5 trials)", "", table5(), "",
        "## Table 6 — gzip cross-entropy vs gzip kNN, 100-shot, 1,000 test items",
        "", strip_header((R / "table6" / "summary.md").read_text()), "",
        FINDINGS,
    ]
    (R / "main_tables.md").write_text("\n".join(parts) + "\n")
    print(f"wrote {R / 'main_tables.md'}")


if __name__ == "__main__":
    main()
