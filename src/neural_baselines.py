"""Trained neural baselines (Tables 3 and 5) on the Mac GPU (PyTorch MPS). Runs in .venv-embed.

Models and settings, from the paper's Appendix C unless marked [ours] (the paper gives no code, tokenization,
maximum lengths or vocabulary limits, and tuned on the test set; we use its stated values and never tune on test):
  lstm         embedding 256, dropout 0.3, 1 layer, hidden 64; classifier on the last hidden state
  bilstm_attn  as lstm, bidirectional, additive attention over the outputs (attention size 128 [ours])
  han          word and sentence bi-GRUs, hidden 50 each, attention 100; embedding 200 [ours: Yang et al. 2016]
  textcnn      hedwig KimCNN "rand" (no pretrained vectors, Section C): embedding 300, filters 3/4/5 x 100,
               dropout 0.5
  charcnn      hedwig CharCNN (Zhang et al. 2015 small): 6 convolutions of 256 filters, two 1024-unit layers,
               dropout 0.5, 1,014 characters, one-hot over the 256 most frequent training characters [ours:
               a fixed English alphabet would make Urdu / Kinyarwanda text unknown]
  rcnn         embedding 256, bi-LSTM hidden 256, [left; word; right] -> 256 tanh -> max over time
  bert / mbert bert-base-uncased / bert-base-multilingual-uncased (transformers), 512 tokens [ours: DocBERT]

Training (Adam; "decay rate" = per-epoch exponential learning-rate decay [ours: our reading of Appendix C];
gradient norm clipped at 5 [ours, for the batch-size-1 few-shot runs]):
  full data    lstm, bilstm_attn: lr 1e-3, decay 0.9, batch 64, 20 epochs
               han: lr 1e-3 [ours], decay 0.5, batch 256, 6 epochs
               textcnn, charcnn: hedwig defaults, lr 1e-3, batch 32, at most 50 epochs, early stopping with
               patience 5 on a 10% held-out part of the training set (seed 0) [ours: hedwig uses a dev split;
               our datasets have none]; the best held-out epoch is kept
               rcnn: lr 1e-3, batch 64, same epochs / early stopping as the CNNs
               bert: AdamW, linear decay with 10% warm-up [ours], 5 epochs; lr 2e-5, batch 128 for English and
               SogouNews, lr 1e-5, batch 16 for the low-resource languages (gradients accumulated over
               micro-batches of at most 2,048 padded tokens, padded to a multiple of 64: 8 documents of 512
               tokens at once ran 4x slower on MPS (16 GB) than 4 of them, and fixed shapes run faster)
  few-shot     lstm, bilstm_attn, han [ours: han has no few-shot setting]: lr 0.01, decay 0.99, batch 1,
               80 epochs (5/10-shot) or 50 (50/100-shot)
               textcnn, charcnn: lr 1e-4, batch 1, 60 epochs; rcnn: lr 1e-3, batch 1, 60 epochs
               bert / mbert: the low-resource setting (lr 1e-5, batch 16, 5 epochs) [ours: not stated]
Word models: lowercased \\w+ tokens (as W2V+kNN), the 50,000 most frequent training words [ours], at most 512
tokens per text [ours]. Seed 0 for full data, the trial seed for few-shot. lstm, bilstm_attn and han train
on the CPU (measured 4-10x faster than MPS for these small recurrent models), the rest on MPS
(NEURAL_DEVICE=cpu|mps overrides). MPS kernels are not fully deterministic, so reruns can differ slightly.

Predictions are an argmax (no ties), so there is one accuracy per run; also macro-F1 and the dedup test set.
Runs and few-shot trials save a checkpoint after every epoch (results/neural/<model>/ckpt/) and resume from it. With
NEURAL_DEADLINE (Unix time) set, an epoch or few-shot trial is not started if, judging by the previous one, it
would end after the deadline; the run exits with code 3 and continues from its checkpoint when rerun.

Usage: python -I src/neural_baselines.py <model> full <dataset>                -> results/neural/<model>/<dataset>.json
       python -I src/neural_baselines.py <model> fewshot <base> --shots 5 [10 50 100] [--seeds 0 1 2 3 4]
                                       -> results/neural/<model>/fewshot/<trial>.json and fewshot_summary.json
       --epochs N --out DIR  override epochs / output folder (smoke tests only)
Variants (full mode, written to their own folder with --out, the plain runs are kept):
       --lr-grid 0.001 0.003 0.01   choose the learning rate on 10% held-out training data (seed 0), then
                                    retrain on the whole training set (used for HAN, whose lr the paper omits)
       --patience N                 longer early-stopping patience (used for charCNN on Ohsumed / 20News)
       --lr X                       fixed learning rate (charCNN 1e-4: the 1e-3 default never left chance level
                                    on AG News, Ohsumed and 20News)
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves src/ off sys.path
from fewshot import mean_ci
from score_distances import load_split

ROOT = Path(__file__).resolve().parent.parent
HF_CACHE = ROOT / "data" / "raw" / "hf_cache"
DEADLINE = float(os.environ.get("NEURAL_DEADLINE", "inf"))  # Unix time set by run_neural.sh (one-hour sessions)
PAUSED = 3                                    # exit code: stopped at an epoch boundary, rerun to continue
CPU_MODELS = {"lstm", "bilstm_attn", "han"}  # small recurrent models: measured 4-10x faster on the CPU than MPS
DEVICE = None                                 # set in main()
TOKEN = re.compile(r"\w+")
SENT = re.compile(r"(?<=[.!?۔؟])\s+|\n")  # also the Urdu full stop and question mark
MAX_VOCAB, MAX_WORDS, MAX_SENTS, MAX_SENT_WORDS, CHAR_LEN, N_CHARS = 50000, 512, 30, 50, 1014, 256
PAD, UNK = 0, 1
ENGLISH = {"R8", "R52", "ohsumed", "20news", "ag_news", "dbpedia", "yahoo"}
BERT_NAMES = {"bert": "bert-base-uncased", "mbert": "bert-base-multilingual-uncased"}


# ---------------------------------------------------------------- settings

def full_config(model, dataset):
    if model in ("lstm", "bilstm_attn"):
        return dict(lr=1e-3, gamma=0.9, batch=64, epochs=20)
    if model == "han":
        return dict(lr=1e-3, gamma=0.5, batch=256, epochs=6)
    if model in ("textcnn", "charcnn"):
        return dict(lr=1e-3, gamma=1.0, batch=32, epochs=50, patience=5)
    if model == "rcnn":
        return dict(lr=1e-3, gamma=1.0, batch=64, epochs=50, patience=5)
    english = dataset in ENGLISH or dataset.startswith(("sogou", "ag_news", "dbpedia", "yahoo"))
    return dict(lr=2e-5, batch=128, epochs=5) if english else dict(lr=1e-5, batch=16, epochs=5)


def fewshot_config(model, n):
    if model in ("lstm", "bilstm_attn", "han"):
        return dict(lr=1e-2, gamma=0.99, batch=1, epochs=80 if n <= 10 else 50)
    if model in ("textcnn", "charcnn"):
        return dict(lr=1e-4, gamma=1.0, batch=1, epochs=60)
    if model == "rcnn":
        return dict(lr=1e-3, gamma=1.0, batch=1, epochs=60)
    return dict(lr=1e-5, batch=16, epochs=5)


# ---------------------------------------------------------------- text encoding

def words(text):
    return TOKEN.findall(text.lower())


class WordEncoder:
    def __init__(self, train_texts):
        counts = Counter(w for t in train_texts for w in words(t))
        self.vocab = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(MAX_VOCAB))}
        self.size = len(self.vocab) + 2

    def ids(self, text):
        return [self.vocab.get(w, UNK) for w in words(text)[:MAX_WORDS]] or [UNK]

    def sentences(self, text):
        sents = [s for s in (words(p)[:MAX_SENT_WORDS] for p in SENT.split(text)) if s][:MAX_SENTS]
        return [[self.vocab.get(w, UNK) for w in s] for s in sents] or [[UNK]]


class CharEncoder:
    def __init__(self, train_texts):
        counts = Counter(c for t in train_texts for c in t.lower())
        self.vocab = {c: i + 2 for i, (c, _) in enumerate(counts.most_common(N_CHARS - 2))}
        self.size = N_CHARS

    def ids(self, text):
        return [self.vocab.get(c, UNK) for c in text.lower()[:CHAR_LEN]] or [UNK]


def pad(seqs, min_len=1, length=None):
    width = length or max(min_len, max(len(s) for s in seqs))
    out = torch.zeros(len(seqs), width, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s[:width])
    return out


def collate(model, items):
    """items: encoded texts -> tensors for one batch."""
    if model == "han":
        n_sent = max(len(d) for d in items)
        n_word = max(len(s) for d in items for s in d)
        x = torch.zeros(len(items), n_sent, n_word, dtype=torch.long)
        for i, d in enumerate(items):
            for j, s in enumerate(d):
                x[i, j, :len(s)] = torch.tensor(s)
        return (x,)
    if model == "charcnn":
        return (pad(items, length=CHAR_LEN),)
    lengths = torch.tensor([len(s) for s in items])
    return pad(items, min_len=5), lengths


# ---------------------------------------------------------------- models

class Attention(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.proj, self.v = nn.Linear(dim, hidden), nn.Linear(hidden, 1, bias=False)

    def forward(self, h, mask):
        score = self.v(torch.tanh(self.proj(h))).squeeze(-1).masked_fill(~mask, -1e9)
        return (F.softmax(score, dim=-1).unsqueeze(-1) * h).sum(1)


def run_rnn(rnn, x, lengths):
    packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out, h = rnn(packed)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
    return out, h


class LSTM(nn.Module):
    def __init__(self, vocab, classes, attention=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, 256, padding_idx=PAD)
        self.rnn = nn.LSTM(256, 64, batch_first=True, bidirectional=attention)
        self.attn = Attention(128, 128) if attention else None
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128 if attention else 64, classes)

    def forward(self, x, lengths):
        out, (h, _) = run_rnn(self.rnn, self.drop(self.emb(x)), lengths)
        if self.attn is None:
            return self.out(self.drop(h[-1]))
        mask = torch.arange(x.size(1), device=x.device)[None] < lengths.to(x.device)[:, None]
        return self.out(self.drop(self.attn(out, mask)))


class HAN(nn.Module):
    def __init__(self, vocab, classes):
        super().__init__()
        self.emb = nn.Embedding(vocab, 200, padding_idx=PAD)
        self.word_rnn, self.word_attn = nn.GRU(200, 50, batch_first=True, bidirectional=True), Attention(100, 100)
        self.sent_rnn, self.sent_attn = nn.GRU(100, 50, batch_first=True, bidirectional=True), Attention(100, 100)
        self.out = nn.Linear(100, classes)

    def forward(self, x):
        b, s, w = x.shape
        word_len = (x != PAD).sum(-1)                              # (b, s)
        valid = word_len > 0
        sents = x[valid]                                           # only real sentences
        lengths = word_len[valid]
        out, _ = run_rnn(self.word_rnn, self.emb(sents), lengths)
        mask = torch.arange(w, device=x.device)[None] < lengths[:, None]
        sent_vec = torch.zeros(b, s, 100, device=x.device)
        sent_vec[valid] = self.word_attn(out, mask)
        n_sent = valid.sum(-1)
        out, _ = run_rnn(self.sent_rnn, sent_vec, n_sent)
        return self.out(self.sent_attn(out, valid))


class TextCNN(nn.Module):
    def __init__(self, vocab, classes):
        super().__init__()
        self.emb = nn.Embedding(vocab, 300, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(300, 100, k) for k in (3, 4, 5))
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(300, classes)

    def forward(self, x, lengths):
        e = self.emb(x).transpose(1, 2)
        return self.out(self.drop(torch.cat([F.relu(c(e)).max(-1).values for c in self.convs], 1)))


class CharCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        conv = lambda i, k: nn.Sequential(nn.Conv1d(i, 256, k), nn.ReLU())
        self.features = nn.Sequential(conv(N_CHARS, 7), nn.MaxPool1d(3), conv(256, 7), nn.MaxPool1d(3),
                                      conv(256, 3), conv(256, 3), conv(256, 3), conv(256, 3), nn.MaxPool1d(3))
        self.fc = nn.Sequential(nn.Linear(256 * 34, 1024), nn.ReLU(), nn.Dropout(0.5),
                                nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.5), nn.Linear(1024, classes))

    def forward(self, x):
        onehot = F.one_hot(x, N_CHARS).float()
        onehot[..., PAD] = 0                                      # padding is all zeros, as in Zhang et al.
        return self.fc(self.features(onehot.transpose(1, 2)).flatten(1))


class RCNN(nn.Module):
    def __init__(self, vocab, classes):
        super().__init__()
        self.emb = nn.Embedding(vocab, 256, padding_idx=PAD)
        self.rnn = nn.LSTM(256, 256, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(256 * 3, 256)
        self.out = nn.Linear(256, classes)

    def forward(self, x, lengths):
        e = self.emb(x)
        out, _ = run_rnn(self.rnn, e, lengths)
        y = torch.tanh(self.proj(torch.cat([out[..., :256], e, out[..., 256:]], -1)))
        mask = torch.arange(x.size(1), device=x.device)[None] < lengths.to(x.device)[:, None]
        return self.out(y.masked_fill(~mask[..., None], -1e9).max(1).values)


def build(model, train_texts, classes):
    if model == "charcnn":
        enc = CharEncoder(train_texts)
        return enc, enc.ids, CharCNN(classes)
    enc = WordEncoder(train_texts)
    net = {"lstm": lambda: LSTM(enc.size, classes), "bilstm_attn": lambda: LSTM(enc.size, classes, True),
           "han": lambda: HAN(enc.size, classes), "textcnn": lambda: TextCNN(enc.size, classes),
           "rcnn": lambda: RCNN(enc.size, classes)}[model]()
    return enc, (enc.sentences if model == "han" else enc.ids), net


# ---------------------------------------------------------------- training

class Paused(Exception):
    pass


def check_deadline(seconds_needed):
    """Stop before work that is expected to end after the session deadline (its checkpoint is already saved)."""
    if time.time() + seconds_needed > DEADLINE:
        raise Paused


def save_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def predict_scratch(model, net, encoded, batch=128):
    net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(encoded), batch):
            inputs = collate(model, encoded[i:i + batch])
            preds.append(net(*[t.to(DEVICE) if t.dim() > 1 else t for t in inputs]).argmax(-1).cpu())
    return torch.cat(preds).numpy()


def train_scratch(model, train_texts, y, cfg, seed, ckpt):
    """Train a non-pretrained model; returns a predict(texts) function and the number of epochs run."""
    torch.manual_seed(seed)
    classes = int(y.max()) + 1
    enc, encode, net = build(model, train_texts, classes)
    net.to(DEVICE)
    encoded = [encode(t) for t in train_texts]
    fit_idx, val_idx = np.arange(len(y)), None
    if "patience" in cfg:                       # hedwig-style early stopping on 10% of the training set
        perm = np.random.default_rng(0).permutation(len(y))
        n_val = max(1, len(y) // 10)
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        val_encoded = [encoded[i] for i in val_idx]
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, cfg["gamma"])
    state = {"epoch": 0, "best_acc": -1.0, "best_epoch": 0, "best": None}
    if ckpt and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(saved["net"]); opt.load_state_dict(saved["opt"]); sched.load_state_dict(saved["sched"])
        state = saved["state"]
        print(f"  resumed after epoch {state['epoch']}", flush=True)
    rng = np.random.default_rng([seed, state["epoch"]])
    while state["epoch"] < cfg["epochs"]:
        check_deadline(state.get("epoch_seconds", 0))
        epoch_start = time.time()
        net.train()
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), cfg["batch"]):
            idx = order[i:i + cfg["batch"]]
            inputs = collate(model, [encoded[j] for j in idx])
            logits = net(*[t.to(DEVICE) if t.dim() > 1 else t for t in inputs])
            loss = F.cross_entropy(logits, torch.from_numpy(y[idx]).to(DEVICE))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()
        state["epoch"] += 1
        stop = False
        if val_idx is not None:
            acc = float(np.mean(predict_scratch(model, net, val_encoded) == y[val_idx]))
            if acc > state["best_acc"]:
                state.update(best_acc=acc, best_epoch=state["epoch"],
                             best={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
            stop = state["epoch"] - state["best_epoch"] >= cfg["patience"]
            print(f"  epoch {state['epoch']}: held-out acc {acc:.3f}", flush=True)
        state["epoch_seconds"] = time.time() - epoch_start
        if ckpt:
            save_atomic({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "state": state}, ckpt)
        if stop:
            break
    if state["best"] is not None:
        net.load_state_dict(state["best"])
    return (lambda texts: predict_scratch(model, net, [encode(t) for t in texts])), state


def bert_tokenizer_and_model(model, classes):
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"          # the checkpoint is downloaded once, beforehand, at a pinned revision
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = BERT_NAMES[model]
    revision = (HF_CACHE / f"{model.upper()}_REVISION").read_text().strip()
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    net = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, num_labels=classes)
    return tok, net


def micro_batches(idx, lengths, budget=2048):
    """Split a batch, in order, into micro-batches of at most `budget` padded tokens (lengths padded to 64)."""
    parts, start = [], 0
    for end in range(1, len(idx) + 1):
        width = -(-max(lengths[k] for k in idx[start:end]) // 64) * 64
        if end - start > 1 and (end - start) * width > budget:
            parts.append(idx[start:end - 1])
            start = end - 1
    parts.append(idx[start:])
    return parts


def train_bert(model, train_texts, y, cfg, seed, ckpt, save_every=600):
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    tok, net = bert_tokenizer_and_model(model, int(y.max()) + 1)
    net.to(DEVICE)
    encode = lambda texts: tok(list(texts), truncation=True, max_length=512)["input_ids"]
    encoded = encode(train_texts)
    lengths = [len(s) for s in encoded]
    steps_per_epoch = -(-len(y) // cfg["batch"])
    no_decay = ("bias", "LayerNorm.weight")
    groups = [{"params": [p for n, p in net.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in net.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    total = steps_per_epoch * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    state = {"epoch": 0, "step": 0}              # step: batches done in the current epoch
    if ckpt and ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(saved["net"]); opt.load_state_dict(saved["opt"]); sched.load_state_dict(saved["sched"])
        state = saved["state"]
        print(f"  resumed at epoch {state['epoch'] + 1}, batch {state['step']}", flush=True)

    def batch_tensors(seqs):
        ids = pad(seqs, length=-(-max(len(s) for s in seqs) // 64) * 64)
        return ids.to(DEVICE), (ids != tok.pad_token_id).long().to(DEVICE)

    def save():
        if ckpt:
            save_atomic({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "state": state}, ckpt)

    # an epoch of KINNEWS / Swahili takes ~40-50 min, so the deadline is checked and progress saved within epochs
    last_save, batch_seconds = time.time(), 0.0
    while state["epoch"] < cfg["epochs"]:
        net.train()
        order = np.random.default_rng([seed, state["epoch"]]).permutation(len(y))   # same order on resume
        batches = range(0, len(order), cfg["batch"])
        for b, i in enumerate(batches):
            if b < state["step"]:
                continue
            if ckpt and time.time() + batch_seconds + 120 > DEADLINE:   # leave time to save the checkpoint
                save()
                raise Paused
            batch_start = time.time()
            idx = order[i:i + cfg["batch"]]
            opt.zero_grad()
            for part in micro_batches(idx, lengths):
                ids, mask = batch_tensors([encoded[k] for k in part])
                loss = F.cross_entropy(net(input_ids=ids, attention_mask=mask).logits,
                                       torch.from_numpy(y[part]).to(DEVICE), reduction="sum") / len(idx)
                loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            state["step"] = b + 1
            batch_seconds = time.time() - batch_start
            if time.time() - last_save > save_every:
                save()
                last_save = time.time()
        state["epoch"] += 1
        state["step"] = 0
        print(f"  epoch {state['epoch']} done", flush=True)
        save()
        last_save = time.time()

    def predict(texts):
        net.eval()
        seqs, preds = encode(texts), []
        order = np.argsort([len(s) for s in seqs])                   # similar lengths together: less padding
        with torch.no_grad():
            for part in micro_batches(order, [len(s) for s in seqs], budget=8192):
                ids, mask = batch_tensors([seqs[k] for k in part])
                preds.append(net(input_ids=ids, attention_mask=mask).logits.argmax(-1).cpu())
        out = np.empty(len(seqs), dtype=np.int64)
        out[order] = torch.cat(preds).numpy()
        return out

    return predict, state


def train_and_predict(model, train_dir, cfg, seed, ckpt):
    train_labels, train_texts = load_split(train_dir / "train.txt")
    test_labels, test_texts = load_split(train_dir / "test.txt")
    names = sorted(set(train_labels))
    y = np.array([names.index(l) for l in train_labels], dtype=np.int64)
    start = time.time()
    trainer = train_bert if model in BERT_NAMES else train_scratch
    predict, state = trainer(model, train_texts, y, cfg, seed, ckpt)
    if model in BERT_NAMES and ckpt:
        check_deadline(0.05 * len(test_texts))   # BERT prediction ~20 docs/s; the trained model is saved
    pred = np.array(names)[predict(test_texts)]
    info = {"epochs_run": state["epoch"], "seconds": round(time.time() - start, 1)}
    if "best_epoch" in state and state.get("best") is not None:
        info.update(best_epoch=state["best_epoch"], best_heldout_acc=state["best_acc"])
    return train_texts, test_labels, test_texts, pred, info


def evaluate(gold, pred, mask):
    if not mask.any():
        return None
    return {"n": int(mask.sum()), "acc": float(np.mean(gold[mask] == pred[mask])),
            "macro_f1": float(f1_score(gold[mask], pred[mask], average="macro"))}


def scores(train_texts, test_labels, test_texts, pred):
    train_set = set(train_texts)
    return {"full": evaluate(test_labels, pred, np.ones(len(test_labels), bool)),
            "dedup": evaluate(test_labels, pred, np.array([t not in train_set for t in test_texts]))}


# ---------------------------------------------------------------- modes

def select_lr(model, dataset, cfg, grid):
    """Pick the learning rate on a 10% held-out part of the training set (seed 0), as for fastText."""
    labels, texts = load_split(ROOT / "data" / "processed" / dataset / "train.txt")
    names = sorted(set(labels))
    y = np.array([names.index(l) for l in labels], dtype=np.int64)
    perm = np.random.default_rng(0).permutation(len(y))
    n_val = max(1, len(y) // 10)
    val, fit = perm[:n_val], perm[n_val:]
    scores_by_lr = {}
    for lr in grid:
        predict, _ = train_scratch(model, [texts[i] for i in fit], y[fit], {**cfg, "lr": lr}, 0, None)
        scores_by_lr[lr] = float(np.mean(predict([texts[i] for i in val]) == y[val]))
        print(f"  lr {lr}: held-out acc {scores_by_lr[lr]:.3f}", flush=True)
    return max(grid, key=lambda lr: scores_by_lr[lr]), scores_by_lr


def full(model, dataset, out, epochs, lr_grid=None, patience=None, lr=None):
    path = out / f"{dataset}.json"
    if path.exists():
        print(f"{model} {dataset}: done already", flush=True)
        return
    cfg = full_config(model, dataset)
    if epochs:
        cfg["epochs"] = epochs
    if patience:
        cfg["patience"] = patience
    if lr:
        cfg["lr"] = lr
    selection = {}
    if lr_grid:
        cfg["lr"], val_scores = select_lr(model, dataset, cfg, lr_grid)
        selection = {"lr_grid": lr_grid, "lr_heldout_acc": val_scores}
    ckpt = out / "ckpt" / f"{dataset}.pt"
    train_texts, test_labels, test_texts, pred, info = train_and_predict(
        model, ROOT / "data" / "processed" / dataset, cfg, 0, ckpt)
    res = {"model": model, "dataset": dataset, "config": cfg, **selection, "device": str(DEVICE), **info,
           **scores(train_texts, test_labels, test_texts, pred)}
    path.write_text(json.dumps(res, indent=2))
    if ckpt.exists():
        ckpt.unlink()
    print(f"{model} {dataset}: acc {res['full']['acc']:.3f} macro-F1 {res['full']['macro_f1']:.3f} "
          f"({info['epochs_run']} epochs, {info['seconds'] / 60:.1f} min)", flush=True)


def fewshot(model, base, shots, seeds, out, epochs):
    last_trial = 0
    for n in shots:
        cfg = fewshot_config(model, n)
        if epochs:
            cfg["epochs"] = epochs
        for seed in seeds:
            trial = f"{base}_{n}shot_seed{seed}"
            path = out / "fewshot" / f"{trial}.json"
            if path.exists():
                continue
            ckpt = out / "ckpt" / f"{trial}.pt"   # long trials (RCNN 100-shot) can outlast a session
            if not ckpt.exists():
                check_deadline(last_trial)       # don't start a fresh trial that won't fit
            train_texts, test_labels, test_texts, pred, info = train_and_predict(
                model, ROOT / "data" / "processed" / "fewshot" / trial, cfg, seed, ckpt)
            last_trial = info["seconds"]
            res = {"model": model, "trial": trial, "config": cfg, "device": str(DEVICE), **info,
                   **scores(train_texts, test_labels, test_texts, pred)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=2))
            if ckpt.exists():
                ckpt.unlink()
            print(f"{model} {trial}: acc {res['full']['acc']:.3f} ({info['seconds']:.0f} s)", flush=True)
    summary = {}
    for f in sorted((out / "fewshot").glob("*.json")):
        b, shot, _ = f.stem.rsplit("_", 2)
        summary.setdefault(f"{b}_{shot}", []).append(json.loads(f.read_text()))
    summary = {k: {"trials": len(v), "acc": mean_ci([r["full"]["acc"] for r in v]),
                   "macro_f1": mean_ci([r["full"]["macro_f1"] for r in v])} for k, v in summary.items()}
    (out / "fewshot_summary.json").write_text(json.dumps(summary, indent=2))
    for n in shots:
        k = f"{base}_{n}shot"
        if k in summary:
            m, ci = summary[k]["acc"]
            print(f"{model} {k}: {m:.3f} ± {ci:.3f} over {summary[k]['trials']} trials", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["lstm", "bilstm_attn", "han", "textcnn", "charcnn", "rcnn", "bert", "mbert"])
    parser.add_argument("mode", choices=["full", "fewshot"])
    parser.add_argument("dataset")
    parser.add_argument("--shots", nargs="+", type=int, default=[5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, help="override (smoke tests; bert_fewshot20 sensitivity check)")
    parser.add_argument("--out", help="override output folder (smoke tests and variants)")
    parser.add_argument("--lr-grid", nargs="+", type=float, help="full mode: choose lr on 10%% held-out training data")
    parser.add_argument("--patience", type=int, help="full mode: override early-stopping patience")
    parser.add_argument("--lr", type=float, help="full mode: override the learning rate")
    args = parser.parse_args()
    global DEVICE
    # RCNN few-shot (batch 1): measured ~4x faster on the CPU (Urdu 50-shot, 3 epochs: 28 s vs 115 s on MPS)
    on_cpu = args.model in CPU_MODELS or (args.model == "rcnn" and args.mode == "fewshot")
    default = "cpu" if on_cpu or not torch.backends.mps.is_available() else "mps"
    DEVICE = torch.device(os.environ.get("NEURAL_DEVICE") or default)
    out = Path(args.out) if args.out else ROOT / "results" / "neural" / args.model
    out.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "full":
            full(args.model, args.dataset, out, args.epochs, args.lr_grid, args.patience, args.lr)
        else:
            fewshot(args.model, args.dataset, args.shots, args.seeds, out, args.epochs)
    except Paused:
        print(f"{args.model} {args.dataset}: paused at the session time limit (rerun to continue)", flush=True)
        sys.exit(PAUSED)


if __name__ == "__main__":
    main()
