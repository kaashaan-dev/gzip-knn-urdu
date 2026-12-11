"""Trained neural baselines (src/neural_baselines.py) vs the paper's Tables 3 and 5, and on Urdu.

Reads results/neural/<model>[_variant]/<dataset>.json and <...>/fewshot_summary.json; paper values from
results/paper_values.json (Table 3) and PAPER_T5 in src/main_tables.py (Table 5). Writes
results/neural/report.md. Every "ours" number is read from a file.

Which run is reported where a model has variants (chosen() below, also used by main_tables.py):
  HAN      lr chosen on 10% held-out training data (han_lrsel); AG News only has the lr 1e-3 run.
  charCNN  lr 1e-3 (hedwig default) or 1e-4, whichever has the higher held-out accuracy (ties: 1e-3);
           Urdu: the same choice made inside one run (charcnn_lrsel).

Usage: python -I src/neural_report.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
N = R / "neural"

MODELS = [("lstm", "LSTM"), ("bilstm_attn", "Bi-LSTM+Attn"), ("han", "HAN"), ("charcnn", "charCNN"),
          ("textcnn", "textCNN"), ("rcnn", "RCNN"), ("bert", "BERT"), ("mbert", "mBERT")]
NAME = dict(MODELS)
# full-data columns: (dataset, header, paper source); paper source = ("t3", index) or ("t5", index) or None
FULL = [("R8", "R8", ("t3", 5)), ("R52", "R52", ("t3", 6)), ("ohsumed", "Ohsumed", ("t3", 4)),
        ("20news", "20News", ("t3", 3)), ("ag_news", "AG News", ("t3", 0)),
        ("kinnews", "KINNEWS", ("t5", 0)), ("kirnews", "KIRNEWS", ("t5", 1)),
        ("filipino_as_paper", "Filipino (paper's test = train)", ("t5", 2)),
        ("filipino_fixed", "Filipino (real test)", None), ("swahili", "Swahili", ("t5", 3)),
        ("urdu_raw", "Urdu", None)]
# 5-shot columns (Table 5): (few-shot base, header, PAPER_T5 index)
FEW5 = [("kinnews", "KINNEWS", 0), ("kirnews", "KIRNEWS", 1), ("filipino_as_paper", "Filipino (paper's)", 2),
        ("filipino_fixed", "Filipino (real test)", None), ("swahili", "Swahili", 3),
        ("sogou_test1000_seed0", "Sogou", 4)]
URDU_SHOTS = (5, 10, 50, 100)


def load(path):
    return json.loads(Path(path).read_text())


def run(folder, dataset):
    path = N / folder / f"{dataset}.json"
    return load(path) if path.exists() else None


def chosen(model, dataset):
    """The full-data run reported for a model on a dataset (None if not run) and a footnote mark."""
    if model == "han":
        r = run("han_lrsel", dataset)
        return (r, "") if r else (run("han", dataset), "a")
    if model == "charcnn":
        r = run("charcnn_lrsel", dataset)
        if r:
            return r, ""
        runs = [r for r in (run("charcnn", dataset), run("charcnn_lr1e-4", dataset)) if r]
        return (max(runs, key=lambda r: r["best_heldout_acc"]) if runs else None), ""
    return run(model, dataset), ""


def fewshot(folder, key):
    """(mean, 95% CI) of few-shot accuracy, or None."""
    path = N / folder / "fewshot_summary.json"
    s = load(path) if path.exists() else {}
    return tuple(s[key]["acc"]) if key in s else None


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def fci(v):
    return "–" if v is None else f"{v[0]:.3f} ± {v[1]:.3f}"


def paper_full(model, source, t3_rows, paper_t5):
    if source is None:
        return None
    table, i = source
    if table == "t3":
        return t3_rows[NAME[model]][i] if NAME[model] in t3_rows else None
    return paper_t5[NAME[model]][i][0] if NAME[model] in paper_t5 else None


def full_tables(t3_rows, paper_t5):
    head = "| Model | " + " | ".join(h for _, h, _ in FULL) + " |\n|---|" + "---|" * len(FULL)
    acc, f1 = [head], [head]
    for model, name in MODELS:
        a, m = [], []
        for d, _, src in FULL:
            r, mark = chosen(model, d)
            p = paper_full(model, src, t3_rows, paper_t5)
            ours = "–" if r is None else f"{r['full']['acc']:.3f}{mark}"
            a.append(ours if p is None else f"{ours} / {p:.3f}")
            m.append("–" if r is None else f"{r['full']['macro_f1']:.3f}")
        acc.append(f"| {name} | " + " | ".join(a) + " |")
        f1.append(f"| {name} | " + " | ".join(m) + " |")
    return "\n".join(acc), "\n".join(f1)


def variants():
    lines = ["| Model | Dataset | Run | lr | Held-out acc | Test acc | Macro-F1 | Reported |", "|---|---|---|---|---|---|---|---|"]
    for d in ("R8", "R52", "ohsumed", "20news", "ag_news"):
        rep, _ = chosen("charcnn", d)
        for folder, label in (("charcnn", "hedwig defaults"), ("charcnn_lr1e-4", "lr 1e-4"),
                              ("charcnn_patience10", "patience 10")):
            r = run(folder, d)
            if r:
                lines.append(f"| charCNN | {d} | {label} | {r['config']['lr']:g} | {f3(r.get('best_heldout_acc'))} | "
                             f"{f3(r['full']['acc'])} | {f3(r['full']['macro_f1'])} | {'yes' if r == rep else ''} |")
    for d in ("R8", "R52", "ohsumed", "20news", "ag_news", "kinnews", "kirnews", "filipino_as_paper",
              "filipino_fixed", "swahili", "urdu_raw"):
        rep, _ = chosen("han", d)
        for folder, label in (("han", "lr 1e-3"), ("han_lrsel", "lr chosen on held-out")):
            r = run(folder, d)
            if r:
                held = r.get("lr_heldout_acc", {}).get(str(r["config"]["lr"]))
                lines.append(f"| HAN | {d} | {label} | {r['config']['lr']:g} | {f3(held)} | {f3(r['full']['acc'])} | "
                             f"{f3(r['full']['macro_f1'])} | {'yes' if r == rep else ''} |")
    r = run("charcnn_lrsel", "urdu_raw")
    held = ", ".join(f"{float(lr):g}: {a:.3f}" for lr, a in r["lr_heldout_acc"].items())
    lines.append(f"| charCNN | urdu_raw | lr chosen on held-out ({held}) | {r['config']['lr']:g} | "
                 f"{f3(r['lr_heldout_acc'][str(r['config']['lr'])])} | {f3(r['full']['acc'])} | "
                 f"{f3(r['full']['macro_f1'])} | yes |")
    return "\n".join(lines)


def fewshot_table(paper_t5):
    lines = ["| Model | Source | " + " | ".join(h for _, h, _ in FEW5) + " |", "|---|---|" + "---|" * len(FEW5)]
    for model in ("bilstm_attn", "han", "bert", "mbert"):
        lines.append(f"| {NAME[model]} | paper | " + " | ".join(
            "–" if i is None else fci(paper_t5[NAME[model]][i][1]) for _, _, i in FEW5) + " |")
        lines.append(f"| {NAME[model]} | ours | " + " | ".join(fci(fewshot(model, f"{b}_5shot")) for b, _, _ in FEW5) + " |")
        if model in ("bert", "mbert"):
            lines.append(f"| {NAME[model]} | ours, 20 epochs | " + " | ".join(
                fci(fewshot(f"{model}_fewshot20ep", f"{b}_5shot")) for b, _, _ in FEW5) + " |")
    return "\n".join(lines)


def urdu_table():
    lines = ["| Model | Full: acc / macro-F1 | " + " | ".join(f"{n}-shot" for n in URDU_SHOTS) + " |",
             "|---|---|" + "---|" * len(URDU_SHOTS)]
    for model, name in MODELS:
        r, _ = chosen(model, "urdu_raw")
        if r is None:
            continue
        full = f"{r['full']['acc']:.3f} / {r['full']['macro_f1']:.3f}"
        lines.append(f"| {name} | {full} | " + " | ".join(fci(fewshot(model, f"urdu_raw_{n}shot")) for n in URDU_SHOTS) + " |")
    lines.append("| mBERT, 20 epochs | – | " + " | ".join(
        fci(fewshot("mbert_fewshot20ep", f"urdu_raw_{n}shot")) for n in URDU_SHOTS) + " |")
    return "\n".join(lines)


def devices():
    lines = ["| Model | Full data | Few-shot |", "|---|---|---|"]
    for model, name in MODELS:
        folders = [f for f in N.iterdir() if f.is_dir() and (f.name == model or f.name.startswith(model + "_"))]
        full = sorted({load(p)["device"] for f in folders for p in f.glob("*.json") if p.name != "fewshot_summary.json"})
        few = sorted({load(p)["device"] for f in folders for p in (f / "fewshot").glob("*.json")} if folders else set())
        lines.append(f"| {name} | {', '.join(full) or '–'} | {', '.join(few) or '–'} |")
    return "\n".join(lines)


TEXT_SETTINGS = """## Settings (paper Appendix C where stated, "ours" otherwise)

- Training: Adam (BERT/mBERT: AdamW, linear decay, 10% warm-up); gradients clipped at 5 (BERT: 1). Full-data
  settings: LSTM / Bi-LSTM+Attn lr 1e-3, decay 0.9, batch 64, 20 epochs; HAN decay 0.5, batch 256, 6 epochs, lr
  chosen from {1e-3, 3e-3, 1e-2} on 10% held-out training data (the paper gives none); textCNN / charCNN: the
  defaults of hedwig (the repository the paper names: lr 1e-3, batch 32, at most 50 epochs, early stopping
  with patience 5 on 10% held-out training data); RCNN lr 1e-3, batch 64, same stopping; BERT lr 2e-5, batch
  128 (English, Sogou), lr 1e-5, batch 16 (low-resource languages, mBERT), 5 epochs, 512 tokens.
- Few-shot: LSTM-type lr 0.01, decay 0.99, batch 1, 80 epochs (5/10-shot) or 50; textCNN / charCNN lr 1e-4,
  RCNN lr 1e-3, batch 1, 60 epochs; BERT / mBERT the low-resource setting above (the paper gives none), plus a
  20-epoch variant. 5 trials (seeds 0–4) on the same training samples as gzip; full test sets except Sogou
  (the 1,000-item test sample).
- Inputs: lowercased word tokens, 50,000 most frequent training words, at most 512 tokens (HAN: 30 sentences
  of 50 words); charCNN the 256 most frequent characters, 1,014 characters; BERT WordPiece, 512 tokens.
- Hardware: Apple M5 (10-core GPU, 16 GB). Recurrent models ran on the CPU (measured 4–10× faster than the GPU
  at these sizes), the others on the GPU (MPS), RCNN few-shot (batch 1) on the CPU (4× faster). BERT
  micro-batches hold at most 2,048 padded tokens (8 × 512 tokens ran 4× slower in 16 GB); gradients are
  accumulated over the full batch, so the update is unchanged.
- Runs were split into sessions of at most 55 minutes and resumed from checkpoints (within an epoch for
  BERT). A resumed run uses a different shuffling / dropout random stream than an uninterrupted one would.
- Not run: VDCNN; DBpedia, YahooAnswers and SogouNews full-data training for all neural models (days of
  training on this laptop); BERT on AG News; mBERT on Table 3 (English) datasets."""

FINDINGS = """## Findings

1. **Full data mostly reproduces.** BERT/mBERT match or exceed the paper on KINNEWS, Swahili, Filipino and
   R8 and are within 3.2 points on 20News; HAN (lr chosen on held-out data) matches on all four Table 5
   datasets, Bi-LSTM+Attn on all but KIRNEWS (0.776 vs 0.872). Our textCNN and RCNN are *stronger* than the
   paper's on R8, R52 and 20News (RCNN: 0.968 vs 0.810 on R8), so the paper's Table 3 understates some
   baselines; RCNN beats the paper's gzip on R8, R52, Ohsumed and 20News.
2. **Short of the paper:** BERT on R52 (0.901 vs 0.960), Ohsumed (0.530 vs 0.741) and KIRNEWS (0.765 vs
   0.879), all with low macro-F1 (the small classes are rarely predicted). With batch 128 and 5 epochs, R52 and
   Ohsumed get only ~255 and ~135 updates; KIRNEWS (batch 16, ~1,150 updates) is not explained this way, and
   mBERT does better there (0.834). LSTM is below the paper on R8, R52, Ohsumed and 20News (above on AG News).
   HAN's chosen lr is the top of its grid (0.01) on most datasets, so a larger lr might do better still.
3. **charCNN is fragile.** At hedwig's lr 1e-3 it stays at chance on Ohsumed, 20News and AG News; lr 1e-4
   fixes AG News (0.892 vs paper 0.914) and 20News but hurts R8/R52; Ohsumed fails at both. Patience 10 does
   not help. We report the lr chosen on held-out training data per dataset.
4. **The paper's 5-shot neural numbers depend on unstated settings.** With 5 epochs, BERT/mBERT 5-shot is far
   below the paper (10–25 updates; predictions collapse to one class); with 20 epochs they reach the paper on
   Filipino and Sogou but stay far below on KIRNEWS. Bi-LSTM+Attn and HAN 5-shot means are *above* the
   paper's on every Table 5 dataset; Bi-LSTM+Attn on Sogou (0.634) is close to the paper's gzip (0.649,
   authors' rule).
5. **Against gzip with fair tie-breaking** (main_tables.md), the best trained model is higher on every
   full-data dataset (e.g. Ohsumed 0.570 vs 0.333, KINNEWS 0.859 vs 0.822). In 5-shot, BERT/mBERT are below
   gzip (fair) everywhere, while Bi-LSTM+Attn is above it on KINNEWS, Filipino, Swahili and Sogou (the
   neural Sogou trials use the 1,000-item test sample, gzip the full test set) and below on KIRNEWS.
6. **Urdu:** mBERT is the best trained model (0.668, macro-F1 0.625), still below TF-IDF+LR (0.679) and the
   one-line artifact rule (0.718). HAN and charCNN collapse to the majority class (held-out accuracy identical
   at every learning rate). Below 50 shots no model is clearly above the majority-class rate (0.573)."""


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from main_tables import PAPER_T5
    t3_rows = load(R / "paper_values.json")["table3_baselines"]["rows"]
    acc, f1 = full_tables(t3_rows, PAPER_T5)
    parts = [
        "# Neural baselines: trained here vs the paper (Tables 3 and 5) and on Urdu", "",
        "Generated by src/neural_report.py from results/neural/. Models and settings: src/neural_baselines.py;",
        "runner: src/run_neural.sh. Cells are \"ours / paper\" (test accuracy); \"–\" = not run or not reported.", "",
        "## Full data: test accuracy (ours / paper)", "", acc, "",
        "a: lr 1e-3 (no held-out lr selection was run for HAN on AG News).", "",
        "## Full data: macro-F1 (ours)", "", f1, "",
        "## HAN and charCNN variants (all runs kept; \"Reported\" = the row used above)", "", variants(), "",
        "## Table 5, 5-shot: mean ± 95% CI over 5 trials", "", fewshot_table(PAPER_T5), "",
        "## Urdu Fake News (262 test items; majority class 0.573)", "", urdu_table(), "",
        "## Devices used (from each result file)", "", devices(), "",
        TEXT_SETTINGS, "", FINDINGS,
    ]
    (N / "report.md").write_text("\n".join(parts) + "\n")
    print(f"wrote {N / 'report.md'}")


if __name__ == "__main__":
    main()
