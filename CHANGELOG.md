# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Demo GIF, features list and quick start in the README.
- License, code of conduct, contributing guide, security policy, and issue
  and pull request templates.

## [0.1.0] - 2026-12-25

### Added

- Parser that splits 64 Khmer laws into 8,104 article and annex records, with
  data cleaning for tables of contents, annexes and conversion leftovers.
- Khmer tokenizer with spelling normalization and character-cluster bigrams.
- BM25 keyword search, BGE-M3 semantic search and hybrid search with
  reciprocal rank fusion.
- FastAPI backend and web search UI.
- Evaluation set of 100 Khmer questions with graded relevance labels, and an
  evaluation script for MRR, MAP, nDCG, P/R/F1@k and Hit@k.
- Exploratory data analysis report and RAG smoke-test notebook.

[Unreleased]: https://github.com/Phal-Sovandy/Khmer-Legal-Document-Search/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Phal-Sovandy/Khmer-Legal-Document-Search/releases/tag/v0.1.0
