"""Urdu novelty report: compression and accuracy of gzip + kNN on the four text versions, and baselines.

Reads results/urdu/<version>/{full,fewshot}/ (src/run_urdu.sh), results/baselines/*urdu*.json and the trained
neural baselines in results/neural/ (src/run_neural.sh urdu, mbert_urdu, bert_fewshot20).
Compression: every text compressed alone (as gzip + kNN sees it); bpc = 8 * compressed bytes / characters.
Paired comparison vs raw: every version uses the same test set and the same few-shot training samples
(seeds 0-4), so differences are paired per (shots, seed) and the mean difference gets a 95% t-interval over
the 20 few-shot runs; for the full split, McNemar's exact test on per-item k=1 correctness.
Artifact analysis: Arabic yeh (U+064A) and zero-width characters, which the normalization removes, occur
mostly in Fake articles; accuracy is also reported on the test articles without them.
Writes results/urdu/report.md.

Usage: python -I src/urdu_report.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from fast_ncd import gzip_len
from fewshot import mean_ci
from neural_report import urdu_table
from score_distances import load_split, neighbours_from_fast
from urdu_text import ByteTable

ROOT = Path(__file__).resolve().parent.parent
U = ROOT / "results" / "urdu"
VERSIONS = [("raw", "urdu_raw", False), ("normalized", "urdu_norm", False),
            ("encoded", "urdu_raw", True), ("both", "urdu_norm", True)]
RULES = [("original", "authors' rule"), ("fair_random", "fair"), ("k1", "k=1")]
SHOTS, SEEDS = (5, 10, 50, 100), (0, 1, 2, 3, 4)


def load(p):
    return json.loads(Path(p).read_text())


def compression(ds, encoded):
    data = ROOT / "data" / "processed" / ds
    to_bytes = ByteTable.load(data / "byte_table.json").encode if encoded else (lambda t: t.encode("utf-8"))
    texts = load_split(data / "train.txt")[1] + load_split(data / "test.txt")[1]
    raw = [to_bytes(t) for t in texts]
    chars, n_in, n_out = sum(map(len, texts)), sum(map(len, raw)), sum(gzip_len(b) for b in raw)
    return {"input_bytes_per_char": n_in / chars, "compressed_bytes_per_text": n_out / len(texts),
            "ratio": n_in / n_out, "bpc": 8 * n_out / chars}


def k1_correct(ds, version):
    data = ROOT / "data" / "processed" / ds
    train, _ = load_split(data / "train.txt")
    test, _ = load_split(data / "test.txt")
    order, _, _ = neighbours_from_fast(U / version / "full" / "fast", len(test), 2)
    return train[order[:, 0]] == test


def fewshot_accs(version, rule):
    ds = dict((v, d) for v, d, _ in VERSIONS)[version]
    return np.array([[load(U / version / "fewshot" / f"{ds}_{n}shot_seed{s}" / "scores.json")["full"][rule]["acc"]
                      for s in SEEDS] for n in SHOTS])


def has_artifact(text):
    return "ي" in text or any(0x200B <= ord(c) <= 0x200F or c == "﻿" for c in text)


def artifact_section():
    labels, texts = [], []
    for split in ("train", "test"):
        l, t = load_split(ROOT / "data" / "processed" / "urdu_raw" / f"{split}.txt")
        labels += list(l)
        texts += t
    labels = np.array(labels)
    art = np.array([has_artifact(t) for t in texts])
    lines = ["", "## Orthographic artifacts (raw text, train + test)", "",
             "| Property | Fake | Real |", "|---|---|---|"]
    props = [("Arabic yeh U+064A", lambda t: "ي" in t),
             ("zero-width / direction characters", lambda t: any(0x200B <= ord(c) <= 0x200F or c == "﻿" for c in t)),
             ("vowel marks (harakat)", lambda t: any(0x64B <= ord(c) <= 0x652 or c == "ٰ" for c in t)),
             ("either Arabic yeh or zero-width", has_artifact)]
    for name, pred in props:
        cells = []
        for lab in ("0", "1"):
            xs = [t for l, t in zip(labels, texts) if l == lab]
            k = sum(map(pred, xs))
            cells.append(f"{k} / {len(xs)} ({k / len(xs):.0%})")
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")

    test_labels, test_texts = load_split(ROOT / "data" / "processed" / "urdu_raw" / "test.txt")
    a = np.array([has_artifact(t) for t in test_texts])
    rule = np.where(a, "0", "1")
    clean = ~a
    lines += ["", f"Rule 'Arabic yeh or zero-width → Fake, else Real': test accuracy {np.mean(rule == test_labels):.3f}.",
              f"Test articles without these artifacts: {clean.sum()} of {len(a)} (majority class share "
              f"{np.mean(test_labels[clean] == '1'):.3f}).", "",
              "| Version | Fair: all | Fair: artifact-free | Fair: with artifacts | k=1: all | k=1: artifact-free |",
              "|---|---|---|---|---|---|"]
    for v, ds, _ in VERSIONS:
        train, _ = load_split(ROOT / "data" / "processed" / ds / "train.txt")
        test, _ = load_split(ROOT / "data" / "processed" / ds / "test.txt")
        order, _, _ = neighbours_from_fast(U / v / "full" / "fast", len(test), 2)
        from score_distances import tied_top_labels
        tied = tied_top_labels(order[:, :2], train)
        fair = np.array([(g in t) / len(t) for g, t in zip(test, tied)])
        k1 = train[order[:, 0]] == test
        lines.append(f"| {v} | {fair.mean():.3f} | {fair[clean].mean():.3f} | {fair[a].mean():.3f} | "
                     f"{k1.mean():.3f} | {k1[clean].mean():.3f} |")
    return lines


FINDINGS = """
## Findings

1. **Byte overhead is real.** Urdu text costs 1.77 UTF-8 bytes per character (77% of characters are Arabic
   script at 2 bytes). The single-byte encoding cuts the input to 1.00 byte per character and the gzip output
   by 23% (1,006 → 772 bytes per article; 5.05 → 3.87 bits per character).
2. **But the encoding does not change accuracy (null result).** Full split: k=1 accuracy 0.691 → 0.676, McNemar
   p = 0.65 (20 items fixed, 24 broken). Few-shot, fair tie-breaking: paired difference −0.0002 ± 0.0085 over
   20 runs. With articles of ~2.8 KB, a test+train pair (~5.6 KB) already fits in gzip's 32 KB window, and
   DEFLATE's Huffman stage adapts to the byte distribution, so halving the bytes leaves the *relative*
   distances, and so the neighbours, largely unchanged. A byte-level compressor is not measurably disadvantaged
   by UTF-8 Urdu at these text lengths.
3. **Normalization lowers accuracy significantly** (full split: 13 net items lost, p = 0.011; few-shot fair:
   −1.2 ± 0.6 points), because the characters it removes are label artifacts: Arabic yeh appears in 31% of Fake
   but 1% of Real articles, zero-width characters in 31% vs 2%. The fake articles were evidently typed with
   different tools, and gzip picks this up.
4. **The artifacts carry much of the signal.** The one-line rule "Arabic yeh or zero-width → Fake" scores
   0.718, above gzip (fair 0.645) and TF-IDF+LR (0.679). On the 210 artifact-free test articles gzip (fair
   0.638, k=1 0.695) is at or below the majority-class rate (0.681).
5. **Tie-breaking matters even more here:** gzip under the authors' rule scores 0.885, with fair tie-breaking
   0.645 (−24 points); in the binary few-shot setting the authors' rule gives ~0.8 at every shot count while the
   fair score stays near 0.53–0.58.
6. **Answer to the research question:** byte-level compression inflates Urdu's size but does not hurt gzip +
   kNN accuracy here, and the encoding fix leaves accuracy unchanged; the script-level normalization hurts because
   this dataset's orthographic noise is correlated with its labels. A dataset free of such artifacts (or with
   them removed from both classes before splitting) would be needed to test the encoding's effect on content.
7. **Trained neural models do not change the picture** (raw text). mBERT is the best of them (0.668, macro-F1
   0.625), Bi-LSTM+Attn and RCNN reach 0.649, i.e. about gzip with fair tie-breaking (0.645) and below
   TF-IDF+LR (0.679) and the artifact rule (0.718). HAN and charCNN only predict the majority class. In
   few-shot no model is clearly above the majority-class rate below 50 shots; at 100 shots Bi-LSTM+Attn
   (0.634), textCNN (0.629) and fastText (0.637) pass gzip with fair tie-breaking (0.581).
"""


def main():
    lines = ["# Urdu novelty: script-aware compression for gzip + kNN (Urdu Fake News)", "",
             "Data: Amjad et al. (2020), HF community-datasets/urdu_fake_news (revision 1ed7b98), 638 train / 262",
             "test, Fake vs Real (majority class 'Real' = 0.573 of test). 1 test text also occurs in train.", "",
             "## Compression (each text alone, train + test)", "",
             "| Version | Input bytes / char | Compressed bytes / text | Ratio | Bits per char |", "|---|---|---|---|---|"]
    for v, ds, enc in VERSIONS:
        c = compression(ds, enc)
        lines.append(f"| {v} | {c['input_bytes_per_char']:.3f} | {c['compressed_bytes_per_text']:.1f} | "
                     f"{c['ratio']:.3f} | {c['bpc']:.3f} |")

    lines += ["", "## gzip + kNN, full split (262 test items)", "",
              "| Version | Acc (authors' rule) | Acc (fair) | Acc (k=1) | Acc fair, dedup | Macro-F1 (rule / fair / k=1) |",
              "|---|---|---|---|---|---|"]
    for v, _, _ in VERSIONS:
        s = load(U / v / "full" / "scores.json")
        f = s["full"]
        lines.append(f"| {v} | {f['original']['acc']:.3f} ± {f['original']['ci95']:.3f} | "
                     f"{f['fair_random']['acc']:.3f} | {f['k1']['acc']:.3f} | {s['dedup']['fair_random']['acc']:.3f} | "
                     f"{f['original']['macro_f1']:.3f} / {f['fair_random']['macro_f1']:.3f} / {f['k1']['macro_f1']:.3f} |")
    base = k1_correct("urdu_raw", "raw")
    lines += ["", "McNemar exact test vs raw (per-item k=1 correctness, full split):", ""]
    for v, ds, _ in VERSIONS[1:]:
        other = k1_correct(ds, v)
        b, c = int(np.sum(base & ~other)), int(np.sum(~base & other))
        p = scipy.stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        lines.append(f"- {v}: {c} items fixed, {b} broken (net {c - b:+d}), p = {p:.3f}")

    lines += ["", "## gzip + kNN, few-shot (mean ± 95% t-interval over 5 trials, full test set)", "",
              "| Version | Rule | " + " | ".join(f"{n}-shot" for n in SHOTS) + " |", "|---|---|" + "---|" * len(SHOTS)]
    for v, _, _ in VERSIONS:
        for rule, label in RULES[:2]:
            a = fewshot_accs(v, rule)
            lines.append(f"| {v} | {label} | " + " | ".join(f"{m:.3f} ± {ci:.3f}" for m, ci in map(mean_ci, a)) + " |")
    lines += ["", "Paired difference vs raw over all 20 few-shot runs (same training samples and test set):", ""]
    for rule, label in RULES[:2]:
        raw = fewshot_accs("raw", rule).ravel()
        for v, _, _ in VERSIONS[1:]:
            m, ci = mean_ci(fewshot_accs(v, rule).ravel() - raw)
            lines.append(f"- {v} − raw ({label}): {m:+.4f} ± {ci:.4f}")

    lines += ["", "## Baselines (word-based, so unaffected by the byte encoding)", "",
              "| Text | TF-IDF+LR acc / macro-F1 | fastText acc / macro-F1 | fastText 5 / 10 / 50 / 100-shot | "
              "TextLength (rule / fair) |", "|---|---|---|---|---|"]
    ft_few = load(ROOT / "results" / "baselines" / "fasttext_fewshot.json")
    for v, ds in (("raw", "urdu_raw"), ("normalized", "urdu_norm")):
        b = load(ROOT / "results" / "baselines" / f"{ds}.json")
        ft = load(ROOT / "results" / "baselines" / f"fasttext_{ds}.json")["full"]
        few = " / ".join(f"{ft_few[f'{ds}_{n}shot']['mean_ci95'][0]:.3f}" for n in SHOTS)
        lines.append(f"| {v} | {b['tfidf_lr']['full']['acc']:.3f} / {b['tfidf_lr']['full']['macro_f1']:.3f} | "
                     f"{ft['acc']:.3f} / {ft['macro_f1']:.3f} | {few} | "
                     f"{b['textlength']['full']['original_acc']:.3f} / {b['textlength']['full']['fair_acc']:.3f} |")
    lines += ["", "## Trained neural baselines (raw text; settings in results/neural/report.md)", "",
              "Accuracy / macro-F1 on the full split; few-shot: mean ± 95% CI over the same 5 trials as gzip.", "",
              urdu_table()]
    lines += artifact_section()
    lines.append(FINDINGS)
    (U / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
