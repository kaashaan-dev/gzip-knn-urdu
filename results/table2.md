# Table 2: model properties — check of the models we run (2026-11-04)

Table 2 is descriptive (training parameters estimated on AG News, pre-training, task-specific training,
external data, preprocessing). We checked the parameter counts of the models we actually run.

| Model | Paper # params (AG News) | Ours | Notes |
|---|---|---|---|
| TF-IDF+LR | 260K | **260,028** = 65,006 features × 4 classes + 4 biases | exact match (sklearn TfidfVectorizer defaults, lowercase) |
| fastText | 8.2M | 552,636,928 = (158,734 words + 2,000,000 bigram hash buckets) × 256 + 4 × 256 | official library (fasttext-wheel 0.9.2, dim 256, wordNgrams 2); the paper used its own smaller PyTorch model |
| TextLength + kNN | 0 | 0 | |
| gzip + kNN | 0 | 0 | |
| W2V + kNN, SentBERT + kNN | 0 (pre-trained, no task training) | pending | |
| LSTM, Bi-LSTM+Attn, HAN, charCNN, textCNN, RCNN, VDCNN, BERT | 5.2M – 109M | LSTM 12.9M, Bi-LSTM+Attn 13.0M, HAN 10.1M, charCNN 11.7M, textCNN 15.4M, RCNN 14.1M, BERT 109.5M (mBERT 167.4M); VDCNN not run | ours: src/neural_baselines.py built on AG News; the 50,000-word embedding tables (200–300-d) are most of the word models' parameters, charCNN's are in its fully connected layers; BERT matches the paper |

Preprocessing columns (Table 2) as we apply them: TF-IDF+LR tokenizes, lowercases and builds a vocabulary;
fastText lowercases and uses word bigrams; gzip and TextLength use the raw text with no preprocessing.
Source: src/table1.py (vocabulary), the parameter count was computed from the fitted TfidfVectorizer and a
fastText model's input/output matrices.
