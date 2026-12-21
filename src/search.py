"""Search the Khmer law articles.

  python src/search.py "សិទ្ធិរបស់ជនជាប់ចោទ"
  python src/search.py "ពន្ធលើប្រាក់ចំណូល" --mode bm25 -k 5

Modes: hybrid (default; BM25 + dense fused with RRF), bm25, dense.
Dense/hybrid need the embedding index; otherwise falls back to bm25.
"""
from __future__ import annotations

import argparse
import html
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenize_km import TOKEN_RE, KH_DIGITS, _COENG_RO, tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "data" / "processed" / "articles.jsonl"
LAWS = ROOT / "data" / "processed" / "laws.json"
INDEX = ROOT / "data" / "index"
RRF_K = 60
ANNEX_DEMOTE = 5  # annex/glossary records sit this many places lower (0 = off, -1 = exclude)


def _norm_same_length(text: str) -> str:
    """Normalisation that keeps every character position (for highlighting)."""
    text = text.replace("ឲ", "ឱ្យ")
    text = _COENG_RO.sub("្\\1្រ", text)
    return text.translate(KH_DIGITS).lower()


class Searcher:
    def __init__(self, load_dense: bool = True):
        with open(ARTICLES, encoding="utf-8") as f:
            self.articles = [json.loads(line) for line in f]
        self.laws = json.loads(LAWS.read_text(encoding="utf-8"))
        with open(INDEX / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.law_of = np.array([a["law_id"] for a in self.articles])
        self.is_annex = np.array([a.get("kind") == "annex" for a in self.articles])
        self.cat_of = np.array([a["category"] if a["category"] is not None else -1
                                for a in self.articles])
        # law_id -> article rows in reading order (for browsing a whole law)
        self.rows_of_law: dict[str, list[int]] = {}
        for i, a in enumerate(self.articles):
            self.rows_of_law.setdefault(a["law_id"], []).append(i)
        for rows in self.rows_of_law.values():
            rows.sort(key=lambda i: self.articles[i]["seq"])

        self.dense = None
        if load_dense and (INDEX / "dense.npy").exists():
            try:
                self._load_dense()
            except ImportError as e:
                print(f"[search] dense disabled ({e}); using BM25 only", file=sys.stderr)

    # ---------------------------------------------------------------- dense
    def _load_dense(self):
        from sentence_transformers import SentenceTransformer
        import torch
        meta = json.loads((INDEX / "dense_chunks.json").read_text(encoding="utf-8"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(meta["model"], device=device)
        if device == "cuda":
            model.half()
        self.dense = {
            "model": model,
            "emb": np.load(INDEX / "dense.npy").astype(np.float32),
            "owner": np.array(meta["owner"], dtype=np.int32),
        }

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.dense["model"].encode([query], normalize_embeddings=True)[0]
        chunk_scores = self.dense["emb"] @ q.astype(np.float32)
        scores = np.full(len(self.articles), -1.0, dtype=np.float32)
        np.maximum.at(scores, self.dense["owner"], chunk_scores)  # best chunk per article
        return scores

    # ---------------------------------------------------------------- bm25
    def _bm25_scores(self, query: str, k1: float | None = None, b: float | None = None) -> np.ndarray:
        """k1 / b are query-time knobs: the index only stores raw tf, idf and doc lengths,
        so they can change per request without rebuilding. None -> index defaults."""
        idx = self.bm25
        k1 = idx["k1"] if k1 is None else k1
        b = idx["b"] if b is None else b
        scores = np.zeros(idx["n_docs"], dtype=np.float32)
        norm = k1 * (1 - b + b * idx["doc_len"] / idx["avgdl"])
        for tok in set(tokenize(query)):
            if tok not in idx["idf"]:
                continue
            ids, tf = idx["post_ids"][tok], idx["post_tf"][tok]
            w = idx["idf"][tok] * (1.0 if "_" in tok else 0.3)  # bigrams count more
            scores[ids] += w * tf * (k1 + 1) / (tf + norm[ids])
        return scores

    # ---------------------------------------------------------------- api
    def search(self, query: str, k: int = 10, mode: str = "hybrid",
               law_id: str | None = None, category: int | None = None,
               k1: float | None = None, b: float | None = None,
               annex_demote: int | None = None) -> list[dict]:
        """annex_demote: push annex/glossary records this many places down
        (default ANNEX_DEMOTE); 0 = rank them like articles, -1 = leave them out."""
        query = query.strip()
        demote = ANNEX_DEMOTE if annex_demote is None else annex_demote
        if not query:
            return []
        if mode in ("hybrid", "dense") and self.dense is None:
            mode = "bm25"

        mask = np.ones(len(self.articles), dtype=bool)
        if law_id:
            mask &= self.law_of == law_id
        if category is not None:
            mask &= self.cat_of == category
        if demote < 0:
            mask &= ~self.is_annex
        n = k + max(demote, 0)  # fetch extra so demoted annexes can be replaced

        def ranked(scores, positive_only):
            s = np.where(mask, scores, -np.inf)
            order = np.argsort(-s)
            if positive_only:
                order = order[s[order] > 0]
            else:
                order = order[np.isfinite(s[order])]
            return order

        if mode == "bm25":
            sc = self._bm25_scores(query, k1, b)
            order = ranked(sc, True)[:n]
            hits = [(int(i), float(sc[i])) for i in order]
        elif mode == "dense":
            sc = self._dense_scores(query)
            order = ranked(sc, False)[:n]
            hits = [(int(i), float(sc[i])) for i in order]
        else:  # hybrid: reciprocal rank fusion of the top 200 from each
            fused: dict[int, float] = {}
            for order in (ranked(self._bm25_scores(query, k1, b), True)[:200],
                          ranked(self._dense_scores(query), False)[:200]):
                for r, i in enumerate(order):
                    fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + r + 1)
            hits = sorted(fused.items(), key=lambda x: -x[1])[:n]

        if demote > 0:  # stable sort: an annex at rank r now sorts as rank r + demote
            pos = {i: r + (demote if self.is_annex[i] else 0) for r, (i, _) in enumerate(hits)}
            hits = sorted(hits, key=lambda h: pos[h[0]])
        return [self._result(i, score, query) for i, score in hits[:k]]

    def _result(self, i: int, score: float, query: str) -> dict:
        a = self.articles[i]
        return {
            "id": a["id"], "score": round(score, 4),
            "law_id": a["law_id"], "law_title": a["title_km"], "year": a["year"],
            "category": a["category"], "article_no": a["article_no"],
            "kind": a.get("kind", "article"),
            "article_title": a.get("article_title"),
            "path": [a[k] for k in ("book", "chapter", "section", "subsection", "paragraph") if a.get(k)],
            "snippet_html": snippet(a["text"], query),
            "text": a["text"],
        }

    def law_articles(self, law_id: str, offset: int = 0, limit: int = 50) -> tuple[int, list[dict]] | None:
        """All articles of one law in reading order, paged. None if the law is unknown."""
        rows = self.rows_of_law.get(law_id)
        if rows is None:
            return None
        page = rows[offset:offset + limit]
        return len(rows), [self._result(i, 0.0, "") for i in page]

    def article(self, article_id: str) -> dict | None:
        law, _, seq = article_id.rpartition("#")
        for a in self.articles:
            if a["law_id"] == law and str(a["seq"]) == seq:
                return a
        return None


# -------------------------------------------------------------------- snippets
def _match_spans(text: str, query: str) -> list[tuple[int, int]]:
    norm = _norm_same_length(text)
    terms = set()
    for run in re.split(r"\s+", _norm_same_length(query)):
        cs = TOKEN_RE.findall(run)
        if not cs:
            continue
        terms.add("".join(cs))                       # the whole word as typed
        # partial matches: cluster trigrams for long words (bigrams like "ការ"
        # are too common to be useful highlights), bigrams for short ones
        n = 3 if len(cs) >= 4 else 2
        terms.update("".join(cs[j:j + n]) for j in range(len(cs) - n + 1))
    spans = []
    for t in terms:
        # only whole clusters: not after a coeng, not followed by a vowel/sign/coeng
        for m in re.finditer(r"(?<!្)" + re.escape(t) + r"(?![឴-៓៝])", norm):
            spans.append((m.start(), m.end()))
    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def snippet(text: str, query: str, width: int = 260) -> str:
    spans = _match_spans(text, query)
    if not spans:
        start, end = 0, min(len(text), width)
    else:
        # window with the most matched characters
        best, best_start = -1, 0
        for s, _ in spans:
            w0 = max(0, s - width // 4)
            cov = sum(min(e, w0 + width) - max(s2, w0) for s2, e in spans
                      if e > w0 and s2 < w0 + width)
            if cov > best:
                best, best_start = cov, w0
        start, end = best_start, min(len(text), best_start + width)
    out, pos = [], start
    for s, e in spans:
        if e <= start or s >= end:
            continue
        s, e = max(s, start), min(e, end)
        out.append(html.escape(text[pos:s]))
        out.append("<mark>" + html.escape(text[s:e]) + "</mark>")
        pos = e
    out.append(html.escape(text[pos:end]))
    body = "".join(out).replace("\n", " ")
    return ("… " if start > 0 else "") + body + (" …" if end < len(text) else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    ap.add_argument("--law", default=None, help="law_id to restrict to")
    args = ap.parse_args()

    s = Searcher(load_dense=args.mode != "bm25")
    for r in s.search(" ".join(args.query), k=args.k, mode=args.mode, law_id=args.law):
        plain = re.sub(r"</?mark>", "**", html.unescape(r["snippet_html"]))
        label = "ឧបសម្ព័ន្ធ" if r["kind"] == "annex" else f"មាត្រា {r['article_no']}"
        print(f"[{r['score']}] {r['law_title']} ({r['year']}) — {label}"
              f"{' ' + r['article_title'] if r['article_title'] else ''}")
        if r["path"]:
            print("   " + " › ".join(r["path"]))
        print("   " + plain + "\n")


if __name__ == "__main__":
    main()
