"""Web API + UI for Khmer legal search.

  python app/server.py            -> http://127.0.0.1:8000
  python app/server.py --bm25     (skip loading the embedding model)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

from search import Searcher  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Khmer Legal Document Search")
searcher: Searcher | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    return {
        "n_articles": len(searcher.articles),
        "dense": searcher.dense is not None,
        "bm25": {"k1": searcher.bm25["k1"], "b": searcher.bm25["b"]},
        "laws": [{"law_id": l["law_id"], "title": l["title_km"], "year": l["year"],
                  "category": l["category"], "n_articles": l["n_articles"]}
                 for l in searcher.laws],
    }


@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=500),
           k: int = Query(20, ge=1, le=100),
           mode: str = Query("hybrid", pattern="^(hybrid|bm25|dense)$"),
           law: str | None = None,
           category: int | None = None,
           k1: float | None = Query(None, ge=0, le=10, description="BM25 term-frequency saturation"),
           b: float | None = Query(None, ge=0, le=1, description="BM25 length normalisation")):
    results = searcher.search(q, k=k, mode=mode, law_id=law or None, category=category, k1=k1, b=b)
    for r in results:
        r.pop("text", None)  # full text via /api/article
    return {"query": q, "mode": mode if searcher.dense else "bm25", "results": results,
            "k1": searcher.bm25["k1"] if k1 is None else k1,
            "b": searcher.bm25["b"] if b is None else b}


@app.get("/api/law")
def law_articles(id: str,
                 offset: int = Query(0, ge=0),
                 limit: int = Query(50, ge=1, le=200)):
    """Browse a law: its articles in order, without needing a query."""
    page = searcher.law_articles(id, offset=offset, limit=limit)
    if page is None:
        raise HTTPException(404, "law not found")
    total, results = page
    for r in results:
        r.pop("text", None)  # full text via /api/article
    return {"law_id": id, "total": total, "offset": offset, "results": results}


@app.get("/api/article")
def article(id: str):
    a = searcher.article(id)
    if a is None:
        raise HTTPException(404, "article not found")
    return a


def main():
    global searcher
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bm25", action="store_true", help="keyword search only")
    args = ap.parse_args()
    print("Loading index ...")
    searcher = Searcher(load_dense=not args.bm25)
    print(f"Ready: {len(searcher.articles)} articles, dense={'on' if searcher.dense else 'off'}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
