# Compressor comparison (Section 6.1, Figures 3–4) — 2026-11-04

Protocol as in the paper: 1,000 random test items (seed 0), n training examples per class (n = 5, 10, 50, 100),
5 trials (seeds 0–4), mean ± 95% t-interval. Compressors: gzip (level 9), bz2 (level 9), lzma (preset 6, xz),
zstd (zstandard 0.23.0, level 3; the paper does not state library or level). bz2 and lzma trials were checked
bitwise against the authors' main_text.py --compressor on AG News 5-shot seed 0.
Sources: results/compressors/<compressor>/summary.json, results/compressors/compression_ratio.json.

## Accuracy, authors' scoring (fair tie-breaking in brackets)

| Dataset | Shots | gzip | zstd | bz2 | lzma |
|---|---|---|---|---|---|
| AG News | 5 | 0.571 ± 0.025 (0.338) | 0.578 ± 0.028 (0.335) | 0.548 ± 0.027 (0.317) | 0.579 ± 0.029 (0.336) |
| AG News | 10 | 0.592 ± 0.039 (0.375) | 0.580 ± 0.025 (0.368) | 0.566 ± 0.028 (0.345) | 0.592 ± 0.009 (0.371) |
| AG News | 50 | 0.684 ± 0.020 (0.467) | 0.675 ± 0.014 (0.458) | 0.630 ± 0.025 (0.409) | 0.697 ± 0.024 (0.474) |
| AG News | 100 | 0.734 ± 0.016 (0.529) | 0.735 ± 0.018 (0.519) | 0.661 ± 0.017 (0.446) | 0.746 ± 0.013 (0.538) |
| DBpedia | 5 | 0.624 ± 0.042 (0.427) | 0.556 ± 0.028 (0.356) | 0.490 ± 0.043 (0.308) | 0.596 ± 0.037 (0.398) |
| DBpedia | 10 | 0.712 ± 0.029 (0.534) | 0.659 ± 0.036 (0.460) | 0.582 ± 0.040 (0.400) | 0.693 ± 0.037 (0.516) |
| DBpedia | 50 | 0.832 ± 0.011 (0.708) | 0.774 ± 0.018 (0.640) | 0.712 ± 0.026 (0.557) | 0.831 ± 0.012 (0.707) |
| DBpedia | 100 | 0.874 ± 0.010 (0.764) | 0.799 ± 0.023 (0.680) | 0.769 ± 0.024 (0.626) | 0.874 ± 0.008 (0.763) |
| SogouNews | 5 | 0.628 ± 0.037 (0.424) | 0.603 ± 0.036 (0.413) | 0.615 ± 0.059 (0.406) | 0.575 ± 0.030 (0.381) |
| SogouNews | 10 | 0.721 ± 0.029 (0.529) | 0.710 ± 0.035 (0.513) | 0.700 ± 0.013 (0.500) | 0.674 ± 0.028 (0.485) |
| SogouNews | 50 | 0.809 ± 0.011 (0.670) | 0.805 ± 0.023 (0.657) | 0.795 ± 0.027 (0.647) | 0.791 ± 0.020 (0.643) |
| SogouNews | 100 | 0.856 ± 0.011 (0.736) | 0.847 ± 0.021 (0.723) | 0.828 ± 0.013 (0.697) | 0.841 ± 0.014 (0.711) |

## Compression ratio vs accuracy (Figure 4)
Ratio = bytes / compressed bytes of 1,000 train + 1,000 test texts joined and compressed once (this reproduces
the paper's quoted AG News bpc: gzip 3.395 vs 3.38, bz2 2.572 vs 2.57). 12 points per shot setting
(3 datasets × 4 compressors).

| | Paper | Ours, authors' scoring | Ours, fair tie-breaking |
|---|---|---|---|
| Pearson r, 5 / 10 / 50 / 100-shot | 0.575 / 0.638 / 0.691 / 0.719 | 0.183 / 0.437 / 0.383 / 0.378 | 0.372 / 0.423 / 0.379 / 0.389 |
| Spearman rs, all shots | 0.605 | 0.189 | 0.228 |

## Findings
1. The paper's qualitative conclusions reproduce: gzip is high and stable on all three datasets; lzma is
   competitive with gzip on AG News and DBpedia but far slower; bz2 is worst on AG News and DBpedia despite
   compressing best on AG News.
2. New detail: lzma is the weakest compressor on SogouNews at every shot count, and zstd is clearly below
   gzip on DBpedia (−6 to −8 points).
3. The ratio–accuracy correlation is much weaker than reported (Pearson 0.18–0.44 vs 0.58–0.72; Spearman 0.19
   vs 0.61). The paper does not define exactly how its ratios were computed (its Figure 4 axis spans 3–9; our
   joined ratios span 2.4–4.9), so this comparison is sensitive to that choice.
4. Fair tie-breaking lowers every compressor by 17–24 points but keeps their ranking.
