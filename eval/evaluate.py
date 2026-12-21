"""Evaluate retrieval (BM25 / dense / hybrid) against a labelled query set.

  python eval/evaluate.py                       # all modes, k = 5 and 10
  python eval/evaluate.py --modes bm25          # BM25 only (no embedding model needed)
  python eval/evaluate.py --ks 1,3,5,10 --depth 100

Test set: eval/queries.jsonl, one JSON object per line:
  {"qid": "q001", "query": "...", "relevant": {"<article id>": 2, ...}, ...}
  relevance grades: 2 = answers the question, 1 = related / partly helpful.
  Grades are used by nDCG; every other metric treats grade >= 1 as relevant.

Writes:
  eval/results/summary.csv     one row per mode, all metrics
  eval/results/per_query.csv   one row per (mode, query): find the failures here
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from search import Searcher  # noqa: E402

EVAL = Path(__file__).resolve().parent


# ------------------------------------------------------------------ metrics
# `ranked` is the list of article ids returned by the search, best first.
# `rel` maps relevant article id -> grade (>= 1).

def precision_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """Fraction of the top k that is relevant."""
    return sum(1 for d in ranked[:k] if d in rel) / k


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """Fraction of all relevant articles found in the top k."""
    return sum(1 for d in ranked[:k] if d in rel) / len(rel)


def f1_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    p, r = precision_at_k(ranked, rel, k), recall_at_k(ranked, rel, k)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def hit_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """1 if at least one relevant article is in the top k (a.k.a. success@k)."""
    return 1.0 if any(d in rel for d in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], rel: dict[str, int]) -> float:
    """1 / rank of the first relevant article; 0 if none retrieved. Mean over queries = MRR."""
    for i, d in enumerate(ranked, 1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked: list[str], rel: dict[str, int]) -> float:
    """Mean of precision@i over every rank i holding a relevant article,
    divided by ALL relevant articles (missed ones count as 0). Mean over queries = MAP."""
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """DCG of the ranking / DCG of the ideal ranking. Gain = 2^grade - 1, discount = log2(rank + 1)."""
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def first_rank(ranked: list[str], rel: dict[str, int]) -> int | None:
    for i, d in enumerate(ranked, 1):
        if d in rel:
            return i
    return None


def score_query(ranked: list[str], rel: dict[str, int], ks: list[int]) -> dict[str, float]:
    m: dict[str, float] = {}
    for k in ks:
        m[f"P@{k}"] = precision_at_k(ranked, rel, k)
        m[f"R@{k}"] = recall_at_k(ranked, rel, k)
        m[f"F1@{k}"] = f1_at_k(ranked, rel, k)
        m[f"Hit@{k}"] = hit_at_k(ranked, rel, k)
        m[f"nDCG@{k}"] = ndcg_at_k(ranked, rel, k)
    m["MRR"] = reciprocal_rank(ranked, rel)
    m["MAP"] = average_precision(ranked, rel)
    return m


# ------------------------------------------------------------------ main

def load_queries(path: Path) -> list[dict]:
    qs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            q = json.loads(line)
            q["relevant"] = {d: int(g) for d, g in q["relevant"].items() if int(g) > 0}
            if not q["relevant"]:
                print(f"skip line {n}: no relevant articles", file=sys.stderr)
                continue
            qs.append(q)
    return qs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(EVAL / "queries.jsonl"))
    ap.add_argument("--modes", default="bm25,dense,hybrid")
    ap.add_argument("--ks", default="5,10", help="cutoffs for P/R/F1/Hit/nDCG")
    ap.add_argument("--depth", type=int, default=100, help="results retrieved per query (for MRR/MAP)")
    ap.add_argument("--out", default=str(EVAL / "results"))
    args = ap.parse_args()

    ks = [int(k) for k in args.ks.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    queries = load_queries(Path(args.queries))

    searcher = Searcher(load_dense=any(m in ("dense", "hybrid") for m in modes))
    known = {a["id"] for a in searcher.articles}
    for q in queries:
        missing = [d for d in q["relevant"] if d not in known]
        if missing:
            print(f"warning {q['qid']}: unknown article ids {missing}", file=sys.stderr)
    if searcher.dense is None and any(m != "bm25" for m in modes):
        print("dense index not loaded -> evaluating bm25 only", file=sys.stderr)
        modes = ["bm25"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, per_query = [], []

    for mode in modes:
        t0 = time.time()
        rows = []
        for q in queries:
            ranked = [r["id"] for r in searcher.search(q["query"], k=args.depth, mode=mode)]
            m = score_query(ranked, q["relevant"], ks)
            fr = first_rank(ranked, q["relevant"])
            rows.append(m)
            per_query.append({"mode": mode, "qid": q["qid"], "query": q["query"],
                              "first_relevant_rank": fr if fr else f">{args.depth}",
                              "top1": ranked[0] if ranked else "",
                              **{k: round(v, 4) for k, v in m.items()}})
        ms = (time.time() - t0) / len(queries) * 1000
        avg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
        summary.append({"mode": mode, "n_queries": len(queries), "ms_per_query": round(ms, 1),
                        **{k: round(v, 4) for k, v in avg.items()}})

    # ---- print table
    cols = ["MRR", "MAP"] + [f"{m}@{k}" for k in ks for m in ("nDCG", "Hit", "P", "R", "F1")]
    print(f"\n{len(queries)} queries, depth {args.depth}\n")
    print(f"{'mode':<8}" + "".join(f"{c:>9}" for c in cols) + f"{'ms/q':>8}")
    for s in summary:
        print(f"{s['mode']:<8}" + "".join(f"{s[c]:>9.3f}" for c in cols) + f"{s['ms_per_query']:>8.0f}")

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    with open(out / "per_query.csv", "w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel shows Khmer
        w = csv.DictWriter(f, fieldnames=list(per_query[0]))
        w.writeheader(); w.writerows(per_query)
    print(f"\nwrote {out / 'summary.csv'} and {out / 'per_query.csv'}")


if __name__ == "__main__":
    main()
