# Urdu novelty: script-aware compression for gzip + kNN (Urdu Fake News)

Data: Amjad et al. (2020), HF community-datasets/urdu_fake_news (revision 1ed7b98), 638 train / 262
test, Fake vs Real (majority class 'Real' = 0.573 of test). 1 test text also occurs in train.

## Compression (each text alone, train + test)

| Version | Input bytes / char | Compressed bytes / text | Ratio | Bits per char |
|---|---|---|---|---|
| raw | 1.773 | 1006.2 | 2.809 | 5.051 |
| normalized | 1.773 | 1000.6 | 2.817 | 5.034 |
| encoded | 1.000 | 771.7 | 2.065 | 3.874 |
| both | 1.000 | 766.6 | 2.074 | 3.857 |

## gzip + kNN, full split (262 test items)

| Version | Acc (authors' rule) | Acc (fair) | Acc (k=1) | Acc fair, dedup | Macro-F1 (rule / fair / k=1) |
|---|---|---|---|---|---|
| raw | 0.885 ± 0.039 | 0.645 | 0.691 | 0.646 | 0.882 / 0.640 / 0.681 |
| normalized | 0.855 ± 0.043 | 0.590 | 0.641 | 0.590 | 0.850 / 0.583 / 0.630 |
| encoded | 0.882 ± 0.039 | 0.626 | 0.676 | 0.626 | 0.879 / 0.617 / 0.665 |
| both | 0.851 ± 0.043 | 0.603 | 0.634 | 0.603 | 0.847 / 0.598 / 0.619 |

McNemar exact test vs raw (per-item k=1 correctness, full split):

- normalized: 5 items fixed, 18 broken (net -13), p = 0.011
- encoded: 20 items fixed, 24 broken (net -4), p = 0.652
- both: 14 items fixed, 29 broken (net -15), p = 0.032

## gzip + kNN, few-shot (mean ± 95% t-interval over 5 trials, full test set)

| Version | Rule | 5-shot | 10-shot | 50-shot | 100-shot |
|---|---|---|---|---|---|
| raw | authors' rule | 0.809 ± 0.062 | 0.785 ± 0.050 | 0.797 ± 0.017 | 0.797 ± 0.018 |
| raw | fair | 0.544 ± 0.011 | 0.533 ± 0.037 | 0.561 ± 0.012 | 0.581 ± 0.012 |
| normalized | authors' rule | 0.805 ± 0.052 | 0.777 ± 0.060 | 0.792 ± 0.034 | 0.779 ± 0.020 |
| normalized | fair | 0.538 ± 0.014 | 0.518 ± 0.033 | 0.555 ± 0.026 | 0.559 ± 0.016 |
| encoded | authors' rule | 0.783 ± 0.091 | 0.773 ± 0.065 | 0.808 ± 0.027 | 0.808 ± 0.042 |
| encoded | fair | 0.538 ± 0.019 | 0.524 ± 0.021 | 0.577 ± 0.019 | 0.579 ± 0.011 |
| both | authors' rule | 0.779 ± 0.091 | 0.756 ± 0.067 | 0.792 ± 0.031 | 0.783 ± 0.042 |
| both | fair | 0.529 ± 0.010 | 0.503 ± 0.022 | 0.560 ± 0.015 | 0.563 ± 0.019 |

Paired difference vs raw over all 20 few-shot runs (same training samples and test set):

- normalized − raw (authors' rule): -0.0086 ± 0.0097
- encoded − raw (authors' rule): -0.0042 ± 0.0160
- both − raw (authors' rule): -0.0197 ± 0.0129
- normalized − raw (fair): -0.0121 ± 0.0061
- encoded − raw (fair): -0.0002 ± 0.0085
- both − raw (fair): -0.0159 ± 0.0074

## Baselines (word-based, so unaffected by the byte encoding)

| Text | TF-IDF+LR acc / macro-F1 | fastText acc / macro-F1 | fastText 5 / 10 / 50 / 100-shot | TextLength (rule / fair) |
|---|---|---|---|---|
| raw | 0.679 / 0.608 | 0.634 / 0.509 | 0.534 / 0.561 / 0.582 / 0.637 | 0.767 / 0.523 |
| normalized | 0.656 / 0.580 | 0.660 / 0.592 | 0.526 / 0.550 / 0.587 / 0.608 | 0.771 / 0.510 |

## Trained neural baselines (raw text; settings in results/neural/report.md)

Accuracy / macro-F1 on the full split; few-shot: mean ± 95% CI over the same 5 trials as gzip.

| Model | Full: acc / macro-F1 | 5-shot | 10-shot | 50-shot | 100-shot |
|---|---|---|---|---|---|
| LSTM | 0.595 / 0.584 | 0.494 ± 0.065 | 0.495 ± 0.071 | 0.505 ± 0.041 | 0.534 ± 0.043 |
| Bi-LSTM+Attn | 0.649 / 0.613 | 0.522 ± 0.037 | 0.545 ± 0.044 | 0.579 ± 0.041 | 0.634 ± 0.033 |
| HAN | 0.573 / 0.364 | 0.582 ± 0.021 | 0.556 ± 0.097 | 0.589 ± 0.038 | 0.594 ± 0.068 |
| charCNN | 0.573 / 0.364 | 0.562 ± 0.017 | 0.531 ± 0.078 | 0.556 ± 0.115 | 0.535 ± 0.125 |
| textCNN | 0.611 / 0.455 | 0.502 ± 0.055 | 0.492 ± 0.077 | 0.578 ± 0.068 | 0.629 ± 0.036 |
| RCNN | 0.649 / 0.547 | 0.544 ± 0.090 | 0.535 ± 0.070 | 0.551 ± 0.021 | 0.613 ± 0.036 |
| mBERT | 0.668 / 0.625 | 0.515 ± 0.113 | 0.523 ± 0.075 | 0.602 ± 0.054 | 0.589 ± 0.045 |
| mBERT, 20 epochs | – | 0.530 ± 0.065 | 0.556 ± 0.066 | – | – |

## Orthographic artifacts (raw text, train + test)

| Property | Fake | Real |
|---|---|---|
| Arabic yeh U+064A | 123 / 400 (31%) | 6 / 500 (1%) |
| zero-width / direction characters | 123 / 400 (31%) | 8 / 500 (2%) |
| vowel marks (harakat) | 135 / 400 (34%) | 240 / 500 (48%) |
| either Arabic yeh or zero-width | 124 / 400 (31%) | 14 / 500 (3%) |

Rule 'Arabic yeh or zero-width → Fake, else Real': test accuracy 0.718.
Test articles without these artifacts: 210 of 262 (majority class share 0.681).

| Version | Fair: all | Fair: artifact-free | Fair: with artifacts | k=1: all | k=1: artifact-free |
|---|---|---|---|---|---|
| raw | 0.645 | 0.638 | 0.673 | 0.691 | 0.695 |
| normalized | 0.590 | 0.598 | 0.558 | 0.641 | 0.657 |
| encoded | 0.626 | 0.633 | 0.596 | 0.676 | 0.686 |
| both | 0.603 | 0.612 | 0.567 | 0.634 | 0.667 |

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

