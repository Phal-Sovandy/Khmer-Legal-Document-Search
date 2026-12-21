"""Build search indexes from data/processed/articles.jsonl.

  python src/build_index.py            # BM25 keyword index + dense embeddings
  python src/build_index.py --no-dense # BM25 only (no torch / GPU needed)

Outputs in data/index/:
  bm25.pkl            postings, idf, doc lengths
  dense.npy           float16 L2-normalised chunk embeddings   (optional)
  dense_chunks.json   chunk -> article row mapping + model name (optional)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenize_km import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "data" / "processed" / "articles.jsonl"
INDEX = ROOT / "data" / "index"

DEFAULT_MODEL = "BAAI/bge-m3"
K1, B = 1.2, 0.75


def load_articles() -> list[dict]:
    with open(ARTICLES, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def context_header(a: dict) -> str:
    """This just produce strings of concated metatdata of a documents"""
    parts = [a["title_km"]]
    parts += [a[k] for k in ("book", "chapter", "section", "subsection") if a.get(k)]
    head = "" if a.get("kind") == "annex" else f"មាត្រា {a['article_no']}"
    if a.get("article_title"):
        head += f" {a['article_title']}"
    parts.append(head)
    return " | ".join(parts)


def searchable_text(a: dict) -> str:
    """This function produces all text combined of it metadata and the content inside it, that can be saerch by user query"""
    # article title counted twice = a small boost for title matches
    title = a.get("article_title") or ""
    return "\n".join([context_header(a), title, a["text"]])


# ------------------------------------------------------------------ BM25
def build_bm25(articles: list[dict]) -> None:
    t0 = time.time()
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list) #inverted index
    doc_len = np.zeros(len(articles), dtype=np.float32)
    for i, a in enumerate(articles):
        tf = Counter(tokenize(searchable_text(a)))
        doc_len[i] = sum(tf.values())
        for tok, c in tf.items():
            postings[tok].append((i, c))

    n = len(articles)
    index = {"n_docs": n, "avgdl": float(doc_len.mean()), "doc_len": doc_len,
             "k1": K1, "b": B, "idf": {}, "post_ids": {}, "post_tf": {}}
    for tok, plist in postings.items():
        df = len(plist)
        index["idf"][tok] = math.log(1 + (n - df + 0.5) / (df + 0.5))
        index["post_ids"][tok] = np.fromiter((d for d, _ in plist), dtype=np.int32, count=df)
        index["post_tf"][tok] = np.fromiter((c for _, c in plist), dtype=np.float32, count=df)

    with open(INDEX / "bm25.pkl", "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"BM25: {n} docs, {len(postings):,} terms, {time.time() - t0:.1f}s")


# ------------------------------------------------------------------ dense
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        # prefer to cut at a paragraph / sentence boundary
        if end < len(text):
            cut = max(text.rfind("\n", start + size // 2, end), text.rfind("។", start + size // 2, end))
            if cut > start:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


def build_dense(articles: list[dict], model_name: str, chunk_chars: int, batch: int) -> None:
    from sentence_transformers import SentenceTransformer
    import torch

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Dense: loading {model_name} on {device} ...")
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()
    model.max_seq_length = 1024

    passages, owner = [], []
    for i, a in enumerate(articles):
        head = context_header(a)
        for ch in chunk_text(a["text"], chunk_chars, overlap=150):
            passages.append(f"{head}\n{ch}")
            owner.append(i)
    print(f"Dense: {len(passages)} chunks from {len(articles)} articles")

    # sort by length so batches are similar-sized (much faster)
    order = sorted(range(len(passages)), key=lambda j: len(passages[j]))
    t0 = time.time()
    emb_sorted = model.encode([passages[j] for j in order], batch_size=batch,
                              normalize_embeddings=True, show_progress_bar=True,
                              convert_to_numpy=True)
    emb = np.empty_like(emb_sorted)
    emb[order] = emb_sorted
    np.save(INDEX / "dense.npy", emb.astype(np.float16))
    (INDEX / "dense_chunks.json").write_text(
        json.dumps({"model": model_name, "owner": owner}), encoding="utf-8")
    print(f"Dense: {emb.shape} saved, {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true", help="skip embedding index")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--chunk-chars", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    INDEX.mkdir(parents=True, exist_ok=True)
    articles = load_articles()
    build_bm25(articles)
    if args.no_dense:
        return
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("Dense: sentence-transformers not installed -> skipped (keyword index only)")
        return
    build_dense(articles, args.model, args.chunk_chars, args.batch)


if __name__ == "__main__":
    main()
