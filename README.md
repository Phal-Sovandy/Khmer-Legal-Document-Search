# Khmer Legal Document Search

Search Cambodian laws (in Khmer) article by article (មាត្រា), using keyword
search, meaning-based (semantic) search, or both combined.

## Data source & disclaimer

The legal texts come from
**[cambodia-law-dataset](https://github.com/rinn7e/cambodia-law-dataset)**;
only the Khmer-language files are used. All credit for collecting the texts
goes to that dataset's authors.

This is a learning project for practising information retrieval: parsing,
tokenization, indexing and ranking. It is **not** an official legal source and
not legal advice. We do not verify the legal texts and are not responsible for
any errors, omissions or out-of-date information they contain (see also the
known data issues below). Always check the official published version of a law
before relying on it.

## Layout

```
data/
  raw/                 64 Khmer law files (.md) from cambodia-law-dataset
  processed/
    articles.jsonl     one record per article (law, chapter path, article no, text)
    laws.json          one entry per law with article counts
  index/               built search indexes (bm25.pkl, dense.npy, dense_chunks.json)
src/
  parse.py             raw .md  -> articles.jsonl
  tokenize_km.py       Khmer normalization + character-cluster tokenizer
  build_index.py       articles.jsonl -> BM25 index (+ BGE-M3 embeddings)
  search.py            Searcher class + command-line search
app/
  server.py            FastAPI backend (/api/search, /api/article, /api/info)
  static/index.html    search UI
notebooks/             experiments
```

## Setup

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The project currently runs **keyword search only**. Semantic search is built
in but needs about 6 GB of extra downloads (PyTorch + the BGE-M3 model); see
the comments in `requirements.txt`. Once those packages are installed,
`build_index.py` builds the semantic index automatically, and the app switches
to hybrid search.

## Pipeline

```bash
python src/parse.py                 # 1. split laws into articles
python src/build_index.py           # 2. build indexes
python src/search.py "សិទ្ធិរបស់ជនជាប់ចោទ"   # 3a. search from the terminal
python app/server.py                # 3b. web UI at http://127.0.0.1:8000
```

Re-run steps 1–2 whenever files in `data/raw/` change.

## How it works

- **Article splitting.** Article headers come in many formats (`មាត្រា ១.-`,
  `### មាត្រា១២ ._`, `**មាត្រា ៣..**`, ...). Table-of-contents and back-of-book
  index entries are detected and dropped. Each article keeps its place in the
  hierarchy: គន្ថី › ជំពូក › ផ្នែក › អនុផ្នែក/កថាភាគ › កថាខណ្ឌ.
- **Keyword search (BM25).** Khmer has no spaces between words, so text is split
  into character clusters (roughly syllables), and pairs of neighbouring
  clusters are indexed. These pairs act like short phrases. Common spelling
  variants are normalised first: ឲ/ឱ, `ស្រ្ត`/`ស្ត្រ`, Khmer/Arabic digits,
  and zero-width spaces.
- **Semantic search.** [BGE-M3](https://huggingface.co/BAAI/bge-m3)
  multilingual embeddings. Long articles are split into overlapping chunks of
  about 1200 characters, and an article's score is its best chunk's score.
- **Hybrid (the default).** The BM25 and semantic result lists are combined
  with reciprocal rank fusion (RRF).

## Known data issues (in the source files)

- `5-law-on-insolvency`: articles 65–67 and 85–94 are missing from the source.
- `5-law-on-road-traffic`, `7-law-on-inland-waterway`: some article numbers
  repeat across chapters. Every article still gets a unique `id` (`law_id#seq`).
- The constitution and the 2025 nationality law contain amended ("ថ្មី") and
  annexed texts, so article numbers repeat. All versions are kept.
- The last article of some laws includes the law's annex tables.
