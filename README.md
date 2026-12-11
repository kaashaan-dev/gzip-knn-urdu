# Reproducing and Extending Compression-Based Text Classification for Urdu

CS 5316 (Natural Language Processing) course project, Lahore University of Management Sciences.

**Team:** Kaashaan Ali Karim (24030018), Farooq Ahmad (24030021), Musa Bin Kashif (25030012), Huzayfah Abid (27100271)

We reproduce *"Low-Resource" Text Classification: A Parameter-Free Classification Method with Compressors*
(Jiang et al., Findings of ACL 2023): gzip + k-nearest-neighbour classification with the Normalized
Compression Distance (NCD), on all 12 datasets of the paper, with its baselines. We then extend it to
**Urdu Fake News** with **script-aware compression**: Urdu normalization and a lossless single-byte encoding
that halves the bytes gzip sees.

## Method in one paragraph

For a test text *x* and each training text *y*, compress *x*, *y* and *x + " " + y* with gzip and compute
`NCD = (C(xy) − min(C(x), C(y))) / max(C(x), C(y))`. The k = 2 training texts with the smallest NCD vote on the label.
There is no training and there are no parameters. Our extension changes only which bytes reach the compressor:
Urdu letters take 2 bytes in UTF-8, so we map every character seen in training to one byte (0x80–0xFE; ASCII is unchanged;
unseen characters are escaped with 0xFF). The encoding is lossless.

## Main results

All gzip numbers use the original code's scoring rule (k = 2; the paper's "maximum possible accuracy", Appendix C).

| | Result |
|---|---|
| Reproduction, full data | 10 of 12 datasets within the 95% interval of the paper (Ohsumed 0.484 vs 0.521, YahooAnswers 0.603 vs 0.638) |
| Reproduction, few-shot | 16 of 17 settings (SogouNews 50-shot 0.813 vs 0.833) |
| Urdu, input size | 1.77 → 1.00 bytes per character; 1,006 → 772 compressed bytes per article (−23%) |
| Urdu, accuracy (full split) | raw 0.885, encoded 0.882, normalized 0.855, both 0.851 |
| Urdu, few-shot (paired, 20 runs) | encoded − raw = −0.004 ± 0.016 (no change); normalized − raw = −0.009 ± 0.010 |
| Urdu, baselines (full split) | TF-IDF+LR 0.679, mBERT 0.668, Bi-LSTM+Attn 0.649, majority class 0.573 |
| Urdu, why normalization hurts | Arabic yeh (ي) occurs in 31% of Fake vs 1% of Real articles, zero-width characters in 31% vs 2%: the "noise" is a label signal |

Full tables: [`results/main_tables.md`](results/main_tables.md) (paper Tables 1–6, paper vs ours),
[`results/urdu/report.md`](results/urdu/report.md) (Urdu), [`results/neural/report.md`](results/neural/report.md)
(neural baselines).

## Repository layout

```
src/                 our code (all of it; see "Code" below)
external/npc_gzip/   the authors' repository, as a git submodule at commit 928659e (reused, unmodified)
results/             result summaries (.md / .json / .csv); distance matrices and checkpoints are not included
requirements*.lock.txt   exact package versions of the two Python environments
```

Not in the repository (too large, all re-creatable): `data/` (7.9 GB of downloaded and converted datasets),
distance matrices, neighbour files and model checkpoints (14 GB).

## Setup

```bash
git clone --recurse-submodules <this repository>
cd <repository>

# Environment 1: gzip, the authors' code, TF-IDF, fastText (Python 3.9)
python3 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.lock.txt

# Environment 2: neural baselines, BERT/mBERT, Word2Vec, SentenceBERT (newer PyTorch)
python3 -m venv .venv-embed
.venv-embed/bin/pip install -r requirements-embed.lock.txt
```

`pyarrow==12.0.1` is pinned on top of the authors' requirements: newer pyarrow breaks `datasets==2.13.1`.

## How to run

Every dataset is first converted to `data/processed/<name>/{train,test}.txt`, one `label<TAB>text` per line,
which is the format of the authors' loaders.

```bash
# 1. Data (sources and pinned versions: see Provenance)
.venv/bin/python -I src/prepare_textgcn.py R8 R52
.venv/bin/python -I src/prepare_hf.py ag_news            # dbpedia / yahoo / sogou: add --test-sample 1000 --seed 0
.venv/bin/python -I src/prepare_urdu.py                  # urdu_raw, urdu_norm and their byte tables

# 2. gzip + kNN with the authors' unmodified code (records the distance matrix, then scores it)
src/run_record.sh R8 R8 8

# 2'. Same distances with our faster runner (large datasets), then scoring
src/run_fast.sh ag_news

# 3. Few-shot (n per class, seeds 0-4, full test set)
.venv/bin/python -I src/fewshot.py --datasets ag_news --shots 5 10 50 100

# 4. Urdu: 4 text versions x (full + few-shot), then the report
src/run_urdu.sh
.venv/bin/python -I src/urdu_report.py

# 5. Baselines
.venv/bin/python -I src/baselines.py urdu_raw             # TF-IDF+LR, TextLength+kNN on one dataset
src/run_neural.sh urdu                                   # neural models; steps listed in the script header

# 6. Tables
.venv/bin/python -I src/main_tables.py
```

Tests for the Urdu text code: `.venv/bin/python -I src/test_urdu_text.py`.

## Code

**gzip pipeline**
- `fast_ncd.py`: our re-implementation of the authors' NCD neighbour search. Same formula and same neighbour
  selection (`np.argsort` / `np.argpartition` on the full distance row), but C(train) is computed once, zlib is used
  instead of gzip (same length + 12 bytes, checked at start), all CPU cores are used and progress is saved in
  resumable chunks. `--byte-table` compresses the Urdu single-byte encoding instead of UTF-8;
  `--compressor bz2|lzma|zstd` swaps the compressor.
- `validate_fast.py`: checks `fast_ncd.py` against the authors' recorded matrices. Neighbours and distances are
  bitwise identical on R8, KIRNEWS, Ohsumed and Filipino (both versions).
- `score_distances.py`: scores recorded distances or `fast_ncd.py` neighbours with the authors' k = 2 rule
  (also computes other decision rules as diagnostics).
- `run_record.sh`, `run_original.sh`, `run_original_r8_r52.sh`: run the authors' unmodified `main_text.py`.
- `run_fast.sh`, `fewshot.py`: full-data and few-shot runs with `fast_ncd.py`.
- `gzip_ce.py` (paper Table 6, compressor cross-entropy), `compression_ratio.py` (Figure 4).

**Urdu extension**
- `urdu_text.py`: `normalize()` (NFC, Arabic look-alikes → Urdu letters, vowel marks and zero-width characters
  removed) and `ByteTable` (lossless single-byte encoding built from the training texts).
- `prepare_urdu.py`, `run_urdu.sh`, `urdu_report.py`, `test_urdu_text.py`.

**Data conversion**: `prepare_textgcn.py`, `prepare_20news.py`, `prepare_hf.py`, `prepare_kirnews.py`, `prepare_filipino.py`.

**Baselines**: `baselines.py` (TF-IDF+LR, TextLength+kNN), `fasttext_baseline.py`, `embed_knn.py` (Word2Vec+kNN,
SentenceBERT+kNN), `neural_baselines.py` (LSTM, Bi-LSTM+Attn, HAN, TextCNN, charCNN, RCNN, BERT, mBERT in PyTorch),
`run_neural.sh`, `run_fasttext_*.sh`, `run_embed_all.sh`.

**Tables and reports**: `main_tables.py`, `table1.py`, `table4.py`, `neural_report.py`, `summarize_results.py`.
Every number they write is read from a result file.

## Reused code and data (disclosure)

- **Reused unmodified:** `original_codebase/` of https://github.com/bazingagin/npc_gzip (commit 928659e),
  included as a submodule. We ran it directly on R8, R52, 20News, Ohsumed, KINNEWS, KIRNEWS, Filipino and Swahili,
  and used it as the reference to validate our faster runner.
- **Our code:** everything in `src/`.
- **Libraries:** scikit-learn, fastText (`fasttext-wheel`), gensim, sentence-transformers
  (paraphrase-MiniLM-L6-v2), PyTorch, Hugging Face transformers (bert-base-uncased, bert-base-multilingual-uncased).
  TextCNN / charCNN hyperparameters follow hedwig's documented defaults (https://github.com/castorini/hedwig);
  no code copied.

## Provenance

| What | Source | Version |
|---|---|---|
| Original code | https://github.com/bazingagin/npc_gzip `original_codebase/` | commit 928659e5f17c872fed96581583dc520ca1fd0769 |
| R8, R52, Ohsumed | https://github.com/yao8839836/text_gcn | commit 962223652e9bb164ac2d83cd09fc7b8845ce860b |
| 20News | scikit-learn 1.0.2 `fetch_20newsgroups` | 20news-bydate |
| AG News | https://huggingface.co/datasets/fancyzhx/ag_news | revision eb185aade064a813bc0b7f42de02595523103ca4 |
| DBpedia | https://huggingface.co/datasets/fancyzhx/dbpedia_14 (test: 1,000-item sample, seed 0) | revision 9abd46cf7fc8b4c64290f26993c540b92aa145ac |
| YahooAnswers | https://huggingface.co/datasets/community-datasets/yahoo_answers_topics (test: two 1,000-item samples, seeds 0 and 1) | revision 6652a1e7c94f7260a0bfd0c9092dd48e2d536ea1 |
| SogouNews | https://huggingface.co/datasets/community-datasets/sogou_news (test: 1,000-item sample, seed 0) | revision 99d1ad9fe1592fddc9da501f381b8ae2c8e2fc19 |
| KINNEWS, KIRNEWS | https://github.com/Andrews2017/KINNEWS-and-KIRNEWS-Corpus | repo commit 9b16fb5 |
| Swahili News | https://huggingface.co/datasets/community-datasets/swahili_news | revision e1bae765829a6b7ec2d3287f47012235dd15f323 |
| Dengue Filipino | https://huggingface.co/datasets/jcblaise/dengue_filipino `dengue_raw.zip` | revision 314fcfd5ac680b5169f71c24b90265d69cd5954e |
| Urdu Fake News | https://huggingface.co/datasets/community-datasets/urdu_fake_news (Amjad et al., 2020) | revision 1ed7b9853fdb4c87dc0a11bf653133afb41023b8 |
| BERT / mBERT | https://huggingface.co/google-bert/bert-base-uncased, bert-base-multilingual-uncased | revisions 86b5e09, 7cbf9a6 |

Filipino: until February 2024 the Hugging Face loading script read `train.csv` for the test split, so the paper's
test set equals its training set. `prepare_filipino.py` builds both that version (`filipino_as_paper`, as in the
paper) and the real split (`filipino_fixed`, gzip 0.945).

## Citation

Z. Jiang, M. Yang, M. Tsirlin, R. Tang, Y. Dai, and J. Lin. "Low-Resource" Text Classification: A Parameter-Free
Classification Method with Compressors. Findings of ACL 2023, pp. 6810–6828.
