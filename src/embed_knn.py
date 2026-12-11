"""W2V + kNN and SentBERT + kNN baselines (Tables 3 and 5). Runs in .venv-embed (newer torch).

  sentbert  sentence-transformers/paraphrase-MiniLM-L6-v2 (Appendix C), revision pinned in
            data/raw/hf_cache/MINILM_REVISION, HF_HOME inside the project; texts encoded once and cached by
            the SHA-256 of their file (results/embed/sentbert/cache/).
  w2v       gensim Word2Vec (vector_size 100, window 5, min_count 1, CBOW, 5 epochs, seed 0) trained on the
            run's own training texts (Table 2: no external data; Section 5.3: test words unseen in training
            are out of vocabulary); lowercased \\w+ tokens; a document is the mean of its word vectors.

kNN uses cosine distance with k = 2. Neighbours are chosen on the full distance row with the same
np.argsort / np.argpartition calls as the gzip runs and written in fast_ncd.py's chunk format, so
score_distances.py scores them identically (authors' rule, fair tie-breaking, k=1, dedup).

Usage: python -I src/embed_knn.py <sentbert|w2v> full <dataset>          -> results/embed/<method>/<dataset>/
       python -I src/embed_knn.py <sentbert|w2v> fewshot <base> --shots 5 [--seeds 0 1 2 3 4]
                                                                       -> results/embed/<method>/fewshot/<trial>/
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOPK, K_PART, CHUNK = 100, 2, 200
TOKEN = re.compile(r"\w+")


def read_split(path):
    """Parse exactly as fast_ncd.py / the authors' load_custom_dataset."""
    labels, texts = [], []
    for line in open(path, encoding="utf-8").read().strip().split("\n"):
        label, text = line.split("\t")
        labels.append(label)
        texts.append(text)
    return labels, texts


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


_model = None


def sentbert_encode(path):
    """Embeddings of every text in a split file, cached by the file's SHA-256."""
    global _model
    cache = ROOT / "results" / "embed" / "sentbert" / "cache" / f"{sha256(path)}.npy"
    if cache.exists():
        return np.load(cache)
    if _model is None:
        os.environ["HF_HOME"] = str(ROOT / "data" / "raw" / "hf_cache")
        import torch
        from sentence_transformers import SentenceTransformer
        revision = (ROOT / "data" / "raw" / "hf_cache" / "MINILM_REVISION").read_text().strip()
        _model = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L6-v2", revision=revision,
                                     device="mps" if torch.backends.mps.is_available() else "cpu")
    _, texts = read_split(path)
    emb = _model.encode(texts, batch_size=256, show_progress_bar=False).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache) + ".tmp.npy", emb)
    os.replace(str(cache) + ".tmp.npy", cache)
    return emb


def w2v_encode(train_texts, test_texts):
    from gensim.models import Word2Vec
    tokenize = lambda t: TOKEN.findall(t.lower())
    train_tok = [tokenize(t) for t in train_texts]
    model = Word2Vec(sentences=train_tok, vector_size=100, window=5, min_count=1, sg=0, epochs=5,
                     seed=0, workers=os.cpu_count())

    def embed(tokens_list):
        out = np.zeros((len(tokens_list), 100), dtype=np.float32)
        for i, tokens in enumerate(tokens_list):
            known = [model.wv[w] for w in tokens if w in model.wv]
            if known:
                out[i] = np.mean(known, axis=0)
        return out

    return embed(train_tok), embed([tokenize(t) for t in test_texts])


def normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def write_neighbours(train_emb, test_emb, data_dir, out_dir):
    """Cosine-distance neighbours per test item, in fast_ncd.py's chunk format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    topk = min(TOPK, len(train_emb))
    meta = {"train_sha256": sha256(data_dir / "train.txt"), "test_sha256": sha256(data_dir / "test.txt"),
            "n_train": len(train_emb), "n_test": len(test_emb), "topk": topk, "chunk": CHUNK, "k_part": K_PART,
            "compressor": "cosine"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    X, T = normalize(train_emb).astype(np.float64), normalize(test_emb).astype(np.float64)
    rows = max(1, int(3.5e7 // len(X)))  # distance block of ~280 MB (Yahoo: 25 test rows x 1.4M)
    for s in range(0, len(T), CHUNK):
        if (out_dir / f"chunk_{s:08d}.npz").exists():
            continue
        parts = {"sort_idx": [], "sort_dist": [], "part_idx": []}
        for b in range(s, min(s + CHUNK, len(T)), rows):
            D = 1.0 - T[b:min(b + rows, s + CHUNK)] @ X.T
            order = np.argsort(D, axis=1)[:, :topk]
            parts["sort_idx"].append(order)
            parts["sort_dist"].append(np.take_along_axis(D, order, axis=1))
            parts["part_idx"].append(np.array([np.argpartition(row, range(K_PART))[:K_PART] for row in D]))
        e = min(s + CHUNK, len(T))
        np.savez(out_dir / f"chunk_{s:08d}.tmp.npz", test_idx=np.arange(s, e),
                 **{k: np.concatenate(v) for k, v in parts.items()})
        os.replace(out_dir / f"chunk_{s:08d}.tmp.npz", out_dir / f"chunk_{s:08d}.npz")


def score(data_dir, out_dir):
    subprocess.run([sys.executable.replace(".venv-embed", ".venv"), "-I", str(ROOT / "src" / "score_distances.py"),
                    str(data_dir), str(out_dir), str(out_dir / "scores.json")], check=True)


def embed_pair(method, data_dir, train_texts, test_texts):
    if method == "sentbert":
        return sentbert_encode(data_dir / "train.txt"), sentbert_encode(data_dir / "test.txt")
    return w2v_encode(train_texts, test_texts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["sentbert", "w2v"])
    parser.add_argument("mode", choices=["full", "fewshot"])
    parser.add_argument("dataset")
    parser.add_argument("--shots", nargs="+", type=int, default=[5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    if args.mode == "full":
        runs = [(ROOT / "data" / "processed" / args.dataset,
                 ROOT / "results" / "embed" / args.method / args.dataset)]
    else:
        runs = [(ROOT / "data" / "processed" / "fewshot" / f"{args.dataset}_{n}shot_seed{s}",
                 ROOT / "results" / "embed" / args.method / "fewshot" / f"{args.dataset}_{n}shot_seed{s}")
                for n in args.shots for s in args.seeds]
    for data_dir, out_dir in runs:
        if (out_dir / "scores.json").exists():
            continue
        assert (data_dir / "train.txt").exists(), f"{data_dir} missing (gzip few-shot trials create it)"
        _, train_texts = read_split(data_dir / "train.txt")
        _, test_texts = read_split(data_dir / "test.txt")
        train_emb, test_emb = embed_pair(args.method, data_dir, train_texts, test_texts)
        write_neighbours(train_emb, test_emb, data_dir, out_dir)
        score(data_dir, out_dir)
        acc = json.loads((out_dir / "scores.json").read_text())["full"]
        print(f"{args.method} {out_dir.name}: original {acc['original']['acc']:.3f} "
              f"fair {acc['fair_random']['acc']:.3f} k=1 {acc['k1']['acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
