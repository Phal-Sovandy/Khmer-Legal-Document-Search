# Contributing

Thanks for your interest in improving Khmer Legal Document Search. Bug
reports, better search results, data fixes, new evaluation questions and
documentation improvements are all welcome.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to help

- **Report a bug:** open an issue with the steps to reproduce it.
- **Report a bad search result:** open a "Search quality" issue with the Khmer
  query, the result you got and the article you expected.
- **Fix data problems:** many problems in the source laws are listed under
  "Known data issues" in the [README](README.md).
- **Add or check evaluation questions:** the labels in `eval/queries.jsonl`
  were written by an LLM. Checks by Khmer speakers, and especially by people
  with legal training, are very valuable.
- **Improve the docs:** typos, unclear steps, translations.

## Development setup

```bash
git clone https://github.com/Phal-Sovandy/Khmer-Legal-Document-Search.git
cd Khmer-Legal-Document-Search
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/parse.py
python src/build_index.py --no-dense
```

For semantic search, the EDA script and the RAG notebook, install the optional
packages listed in `requirements.txt`.

## Workflow

1. Fork the repository and create a branch from `main`:
   `git checkout -b fix/short-description`.
2. Make your change and keep it focused on one thing.
3. Run the checks that apply (see below).
4. Commit with a short message in the imperative mood, for example
   `Fix TOC detection for dot leaders`.
5. Push your branch and open a pull request. Fill in the template.

## Project rules

These keep the data and the evaluation trustworthy.

- **Never edit files in `data/raw/`.** All cleaning belongs in
  `src/parse.py`, so it can be repeated. Preview a parser change with
  `python src/parse.py --dry-run` and check `data/processed/parse_diff.md`.
- **Keep the evaluation labels valid.** Article ids are
  `<law_id>#<position in the law>`, so a parser change that adds or removes
  records shifts ids. Run the remap after re-parsing:

  ```bash
  cp data/processed/articles.jsonl /tmp/articles.old.jsonl
  python src/parse.py
  python eval/remap_ids.py /tmp/articles.old.jsonl
  ```

- **Show the effect of ranking changes.** If you change tokenization,
  indexing or ranking, run `python eval/evaluate.py` and paste the before and
  after numbers from `eval/results/summary.csv` into the pull request.
- **Don't commit generated indexes.** `data/index/` is rebuilt by
  `src/build_index.py` and is ignored by git.
- **Keep Khmer text as Unicode.** Don't convert Khmer digits or characters by
  hand; normalization is done in `src/tokenize_km.py`.

## Code style

- Python 3.9 or newer. Keep `from __future__ import annotations` at the top of
  files that use type hints such as `list[str]` or `str | None`.
- Follow PEP 8, and add type hints to new functions.
- Prefer small, readable functions and short comments that explain why.

## Licensing of contributions

By contributing, you agree that your code and documentation are released
under the project's [MIT License](LICENSE). Changes to files in `data/`
stay under the GPL-2.0 license of the source dataset.
