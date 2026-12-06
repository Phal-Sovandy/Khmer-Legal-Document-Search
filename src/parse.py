"""Split the Khmer law markdown files into one record per article (មាត្រា).

Usage:  python src/parse.py            (reads data/raw, writes data/processed)

Outputs
  data/processed/articles.jsonl  one JSON object per article
  data/processed/laws.json       one entry per law with article counts
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

KH_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

# ---------------------------------------------------------------- line cleanup
MD_PREFIX = re.compile(r"^\s*(?:#{1,6}\s*|>\s*|[-*+]\s+)*")
BOLD = re.compile(r"\*\*|__")


def clean(line: str) -> str:
    """Remove markdown heading/list/bold markers."""
    return BOLD.sub("", MD_PREFIX.sub("", line)).strip()


# ---------------------------------------------------------------- article header
# Matches e.g. "មាត្រា ១.-", "មាត្រា១២ ._", "មាត្រា ៣..", "មាត្រា ៤:", "មាត្រា ៥", "មាត្រាទី ៦"
ARTICLE = re.compile(
    r"^មាត្រា\s*(?:ទី\s*)?"
    r"(?P<no>[០-៩0-9]+(?:\s*(?:ថ្មី|bis|ter|[ក-អ](?=[\s.\-_:។]|$)))?)"
    r"\s*(?P<sep>[.\-_:។]+|$)\s*(?P<rest>.*)$"
)

# ---------------------------------------------------------------- hierarchy
LEVELS = [
    ("book", r"គន្ថី|ភាគ"),
    ("chapter", r"ជំពូក"),
    ("section", r"ផ្នែក"),
    ("subsection", r"អនុផ្នែក|កថាភាគ"),
    ("paragraph", r"កថាខណ្ឌ"),
]
LEVEL_NAMES = [n for n, _ in LEVELS]
HIER = re.compile(
    r"^(?P<kind>" + "|".join(p for _, p in LEVELS) + r")\s*ទី\s*"
    r"(?P<no>[០-៩0-9IVXLivxl]+(?:\s*[ក-អ](?=[\s.\-:។]|$))?)\s*[.\-:។]*\s*(?P<title>.*)$"
)
KIND_TO_LEVEL = {}
for name, pat in LEVELS:
    for k in pat.split("|"):
        KIND_TO_LEVEL[k] = name


def parse_filename(path: Path) -> dict:
    """'3-law-on-taxation-ច្បាប់ស្តីពីសារពើពន្ធ-2023.md' -> metadata."""
    stem = path.stem
    m = re.match(r"^(?P<cat>\d+)-(?P<rest>.+)$", stem)
    cat, rest = (int(m["cat"]), m["rest"]) if m else (None, stem)
    year = None
    ym = re.search(r"-(\d{4})$", rest)
    if ym:
        year = int(ym[1])
        rest = rest[: ym.start()]
    km = re.search(r"[ក-៿]", rest)
    if km:
        slug = rest[: km.start()].rstrip("-")
        title_km = rest[km.start():].replace("_", " ").strip("-")
    else:
        slug, title_km = rest, rest
    return {"law_id": stem, "category": cat, "slug": slug, "title_km": title_km, "year": year}


def is_article_header(cleaned: str) -> re.Match | None:
    m = ARTICLE.match(cleaned)
    if not m:
        return None
    if "...." in cleaned or "……" in cleaned:
        return None
    if re.search(r"\.{2,}\s*[០-៩0-9]+\s*$", m["rest"]):  # "title..៣២" = index w/ page no.
        return None
    return m


def parse_file(path: Path) -> list[dict]:
    meta = parse_filename(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    path_titles: dict[str, str] = {}
    pending_title_for: str | None = None  # level waiting for a title on next line
    articles: list[dict] = []
    cur: dict | None = None

    def flush():
        nonlocal cur
        if cur is None:
            return
        text = "\n".join(cur.pop("_lines")).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        rest = cur.pop("_rest")
        # Text on the header line: a short one is the article's title,
        # a long one (or a full sentence ending in ។) is body text.
        if rest and (len(rest) > 80 or rest.endswith("។")):
            text = (rest + "\n" + text).strip()
            cur["article_title"] = None
        else:
            cur["article_title"] = rest or None
        if text:  # no body => table-of-contents entry, drop it
            cur["text"] = text
            articles.append(cur)
        cur = None

    for raw in lines:
        c = clean(raw)
        if not c:
            if cur is not None:
                cur["_lines"].append("")
            continue

        # hierarchy heading?
        h = HIER.match(c)
        if h and ("(មាត្រា" in c or "...." in c):
            # table-of-contents line: ends any (TOC) article, never body text
            flush()
            pending_title_for = None
            continue
        if h:
            level = KIND_TO_LEVEL[h["kind"]]
            idx = LEVEL_NAMES.index(level)
            for lower in LEVEL_NAMES[idx:]:
                path_titles.pop(lower, None)
            label = f"{h['kind']}ទី{h['no'].strip()}"
            title = h["title"].strip()
            path_titles[level] = f"{label} {title}".strip()
            # bare heading, or only an amendment marker ("ថ្មី") -> real title is on next line
            bare = not title or re.fullmatch(r"\(?ថ្មី\)?", title)
            pending_title_for = level if bare else None
            flush()
            continue

        # title line following a bare "ជំពូកទី ១" heading
        if pending_title_for and not ARTICLE.match(c):
            path_titles[pending_title_for] += " " + c
            pending_title_for = None
            continue
        pending_title_for = None

        a = is_article_header(c)
        if not a and ARTICLE.match(c):
            flush()  # TOC/index line: close current article, don't absorb it
            continue
        if a:
            flush()
            no = a["no"].replace(" ", "")
            rest = a["rest"].strip()
            cur = {
                **meta,
                "seq": len(articles),
                "article_no": no,
                "article_no_int": int(re.match(r"\d+", no.translate(KH_DIGITS))[0]),
                **{lvl: path_titles.get(lvl) for lvl in LEVEL_NAMES},
                "_rest": rest,
                "_lines": [],
            }
            continue

        if cur is not None:
            cur["_lines"].append(BOLD.sub("", raw.strip()))

    flush()

    # Drop leftover TOC entries (wrapped titles): an article with no hierarchy
    # context whose number reappears later inside a chapter/section.
    def has_ctx(a):
        return any(a[l] for l in LEVEL_NAMES)
    later_with_ctx = set()
    keep = []
    for a in reversed(articles):
        if not has_ctx(a) and a["article_no"] in later_with_ctx:
            continue
        if has_ctx(a):
            later_with_ctx.add(a["article_no"])
        keep.append(a)
    articles = keep[::-1]

    for i, art in enumerate(articles):
        art["seq"] = i
        art["id"] = f"{meta['law_id']}#{i}"
    return articles


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("*.md"))
    if not files:
        sys.exit(f"No .md files in {RAW}")
    laws, total = [], 0
    with open(OUT / "articles.jsonl", "w", encoding="utf-8") as f:
        for p in files:
            arts = parse_file(p)
            for a in arts:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
            meta = parse_filename(p)
            meta["n_articles"] = len(arts)
            meta["max_article_no"] = max((a["article_no_int"] for a in arts), default=0)
            laws.append(meta)
            total += len(arts)
    (OUT / "laws.json").write_text(json.dumps(laws, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Parsed {len(files)} files -> {total} articles")
    for l in laws:
        flag = "  <-- check" if l["n_articles"] < max(1, l["max_article_no"]) * 0.9 else ""
        print(f"{l['n_articles']:5d} arts (max no {l['max_article_no']:4d})  {l['law_id'][:70]}{flag}")


if __name__ == "__main__":
    main()
