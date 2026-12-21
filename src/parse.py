"""Split the Khmer law markdown files into one record per article (មាត្រា).

Usage:  python src/parse.py            (reads data/raw, writes data/processed)
        python src/parse.py --dry-run  (writes nothing; lists what would change
                                        versus the current articles.jsonl in
                                        data/processed/parse_diff.md)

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


# Lines that are artifacts of the PDF -> markdown conversion, not law text.
NOISE = re.compile(
    r"^<!--.*-->$"                      # converter comments: <!-- Blank Page -->
    r"|^</?div\b[^>]*>$"                # stray HTML
    r"|^\[IMAGE:.*\]$"                  # [IMAGE: Seal of the Ministry of Royal Palace]
    r"|^Current (?:Article number|Page):\s*\d+\.?$"  # converter position markers
    r'|^\d{3,4}:\s*".*"(?:\s*\(.*\))?\.?$'  # translator footnotes: 1055: "..." (honest manager).
)
KHMER = re.compile(r"[\u1780-\u17FF]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def is_noise(raw: str) -> bool:
    s = BOLD.sub("", raw).strip()
    if NOISE.match(s):
        return True
    # an English sentence fragment inside Khmer text (no Khmer, ends with ".")
    return not KHMER.search(s) and len(LATIN_WORD.findall(s)) >= 5 and s.endswith(".")


def is_foreign_heading(raw: str, cleaned: str) -> bool:
    """A markdown heading with no Khmer, e.g. an English table of contents
    appended after the last article ("### Road Traffic Law")."""
    return raw.lstrip().startswith("#") and bool(LATIN_WORD.search(cleaned)) and not KHMER.search(cleaned)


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


# A markdown heading that starts an annex or glossary at the end of a law.
# Without this, the annex text is glued onto the law's last article.
ANNEX = re.compile(r"ឧបសម្ព័ន្ធ|ឧបសម្ពន្ធ|សទ្ទានុក្រម|សន្ទានុក្រម")  # both glossary spellings occur


def is_annex_heading(raw: str, cleaned: str) -> bool:
    return raw.lstrip().startswith("#") and bool(ANNEX.search(cleaned)) and not ARTICLE.match(cleaned)


# Headings that close an annex: the law's title block (some files put the annex
# before the law text) or a table of contents placed after the annex.
ANNEX_END = {"ច្បាប់", "ព្រះរាជក្រម", "ក្រម", "អនុក្រឹត្យ", "មាតិកា"}


def ends_annex(raw: str, cleaned: str) -> bool:
    if is_article_header(cleaned) or HIER.match(cleaned):
        return True
    return raw.lstrip().startswith("#") and cleaned in ANNEX_END


def is_article_header(cleaned: str) -> re.Match | None:
    m = ARTICLE.match(cleaned)
    if not m:
        return None
    if "...." in cleaned or "……" in cleaned:
        return None
    if re.search(r"\.{2,}\s*[០-៩0-9]+\s*$", m["rest"]):  # "title..៣២" = index w/ page no.
        return None
    return m


def parse_file(path: Path, cleanup: bool = True) -> list[dict]:
    """cleanup=False reproduces the original parser, before the data cleaning
    listed in the README (noise lines, annex records, TOC duplicates). Used by
    eda/eda.py to compare the data before and after cleaning."""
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
        cur["_header_only"] = not text  # nothing below the header line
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

    annex: dict | None = None  # current annex block, once one has started
    annexes: list[dict] = []

    for raw in lines:
        if cleanup and is_noise(raw):
            continue
        c = clean(raw)
        if cleanup and c and is_foreign_heading(raw, c):
            flush()  # English text after the Khmer law: skip until the next article
            annex = None
            pending_title_for = None
            continue

        if cleanup and c and is_annex_heading(raw, c):
            flush()
            pending_title_for = None
            # an annex before any article is a front-matter copy (e.g. in the TOC)
            annex = {"title": c, "lines": [], "front": not articles}
            annexes.append(annex)
            continue
        if annex is not None:
            if c and ends_annex(raw, c):
                annex = None  # normal parsing resumes with this line
            else:
                annex["lines"].append(BOLD.sub("", raw.strip()))
                continue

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

    # Drop TOC entries whose long title was taken as body text: nothing below
    # the header line, and the same article number exists with a real body.
    if cleanup:
        with_body = {a["article_no"] for a in articles if not a["_header_only"]}
        articles = [a for a in articles if not (a["_header_only"] and a["article_no"] in with_body)]
    for a in articles:
        del a["_header_only"]

    # Annexes / glossaries become their own records. Drop front-matter copies
    # when the law also has the annex at the end.
    if any(not ax["front"] for ax in annexes):
        annexes = [ax for ax in annexes if not ax["front"]]
    for ax in annexes:
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(ax["lines"]).strip())
        if len(text) < 100:  # heading only, e.g. a flag/emblem image page
            continue
        articles.append({
            **meta, "seq": 0, "article_no": "ឧបសម្ព័ន្ធ", "article_no_int": 0,
            **{lvl: None for lvl in LEVEL_NAMES},
            "article_title": ax["title"], "text": text, "kind": "annex",
        })

    for i, art in enumerate(articles):
        art["seq"] = i
        art["id"] = f"{meta['law_id']}#{i}"
    return articles


def dry_run(files: list[Path]) -> None:
    """Parse without writing; report what changes versus the current articles.jsonl."""
    old = [json.loads(l) for l in open(OUT / "articles.jsonl", encoding="utf-8")]
    new = [a for p in files for a in parse_file(p)]

    def key(a):  # exact match; the constitution repeats article numbers across amendments
        return (a["law_id"], a["article_no"], a["text"])
    new_keys = {key(a) for a in new}
    old_keys = {key(a) for a in old}
    new_by_no = {}
    for a in new:
        new_by_no.setdefault((a["law_id"], a["article_no"]), []).append(a)

    removed, shrunk, matched_new = [], [], set()
    for a in old:
        if key(a) in new_keys:
            continue
        # same article with an annex cut off the end?
        n = next((x for x in new_by_no.get((a["law_id"], a["article_no"]), [])
                  if key(x) not in old_keys and a["text"].startswith(x["text"])), None)
        if n:
            shrunk.append((a, n))
            matched_new.add(n["id"])
        else:
            removed.append(a)
    added = [a for a in new if key(a) not in old_keys and a["id"] not in matched_new]

    def short(law_id):
        return law_id.split("-ច្បាប់")[0].split("-ក្រម")[0][:40]

    out = ["# Parser cleanup preview", "",
           f"Articles now: {len(old)} → after cleanup: {len(new)}", ""]
    out += [f"## Removed ({len(removed)})", "",
            "| old id | law | art. | chars | text |", "|---|---|---|---|---|"]
    for a in removed:
        t = a["text"][:90].replace("\n", " ").replace("|", "/")
        out.append(f"| #{a['seq']} | {short(a['law_id'])} | {a['article_no']} | {len(a['text'])} | {t} |")
    out += ["", f"## Annex split off the last article ({len(shrunk)})", "",
            "| law | art. | chars before → after |", "|---|---|---|"]
    for a, n in shrunk:
        out.append(f"| {short(a['law_id'])} | {a['article_no']} | {len(a['text'])} → {len(n['text'])} |")
    out += ["", f"## New records ({len(added)})", "",
            "| law | art. | title | chars |", "|---|---|---|---|"]
    for a in added:
        out.append(f"| {short(a['law_id'])} | {a['article_no']} | {(a['article_title'] or '')[:60]} | {len(a['text'])} |")

    # Eval labels point at old ids; show which ones would break.
    qpath = ROOT / "eval" / "queries.jsonl"
    if qpath.exists():
        removed_ids = {a["id"] for a in removed}
        hits = []
        for line in open(qpath, encoding="utf-8"):
            q = json.loads(line)
            for aid in set(q["relevant"]) | set(q.get("judged", [])):
                if aid in removed_ids:
                    hits.append(f"- {q['qid']}: {aid} (grade {q['relevant'].get(aid, 0)})")
        out += ["", f"## Eval labels on removed records ({len(hits)})", ""] + (hits or ["none"])
        out += ["", "Ids after a removed record in the same law shift down; "
                "the rebuild remaps eval/queries.jsonl by (law, article no., text)."]

    dest = OUT / "parse_diff.md"
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(old)} -> {len(new)} articles; removed {len(removed)}, "
          f"annex split {len(shrunk)}, new {len(added)}. Preview: {dest}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("*.md"))
    if not files:
        sys.exit(f"No .md files in {RAW}")
    if "--dry-run" in sys.argv:
        dry_run(files)
        return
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
