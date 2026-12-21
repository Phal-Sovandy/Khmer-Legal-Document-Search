"""Exploratory data analysis of the Khmer law corpus, before and after cleaning.

  python eda/eda.py

Parses data/raw twice in memory, with the original parser ("before") and the
current one ("after", the same records as data/processed/articles.jsonl). Nothing
in data/ is written. Output:

  eda/report.md       tables and findings (open it in an editor: Khmer renders there)
  eda/figures/*.png   charts (labels use the English law slugs: matplotlib cannot
                      shape Khmer script)
  eda/stats.json      the headline numbers, for comparing future runs
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import parse  # noqa: E402
from build_index import chunk_text  # noqa: E402
from tokenize_km import clusters, normalize, tokenize  # noqa: E402

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
CHUNK_CHARS, OVERLAP = 1200, 150  # same as build_index.py defaults

# ---------------------------------------------------------------- chart style
# Validated default palette (light surface): slot 1 = after, slot 2 = before.
AFTER, BEFORE = "#257de0", "#f47230"
TEXT, TEXT2, MUTED, GRID = "#191919", "#666666", "#9a9a9a", "#ececec"
SOURCE = "Source: cambodia-law-dataset, 64 Khmer law files · eda/eda.py"
plt.rcParams.update({
    # Hiragino Sans ships separate regular/bold files; .ttc families (Avenir, Helvetica Neue) only
    # expose one weight to matplotlib.
    "font.family": ["Hiragino Sans", "DejaVu Sans"], "font.size": 9.5,
    "figure.dpi": 150, "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#cfcfcf", "axes.linewidth": 0.8, "axes.labelcolor": TEXT2, "axes.labelsize": 9,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6,
    "legend.frameon": False, "legend.fontsize": 9, "legend.handlelength": 1.4,
})


def frame(fig, ax, title: str, subtitle: str, legend: bool = False, source_gap: int = 46) -> None:
    """Title + one-line takeaway above the plot, source note below the x label.
    Offsets are in points so spacing is identical whatever the chart's height."""
    top = 26 if legend else 8  # room for the legend row
    kw = dict(xy=(0, 1), xycoords="axes fraction", textcoords="offset points", va="bottom")
    ax.annotate(subtitle, xytext=(0, top), fontsize=9.5, color=TEXT2, **kw)
    ax.annotate(title, xytext=(0, top + 17), fontsize=13, fontweight="bold", color=TEXT, **kw)
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.3,
                  handletextpad=0.5, columnspacing=1.8, labelcolor=TEXT)
    ax.annotate(SOURCE, xy=(0, 0), xycoords="axes fraction", xytext=(0, -source_gap), textcoords="offset points",
                fontsize=7.5, color=MUTED, va="top")


def thousands(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    return f"figures/{name}"


# ---------------------------------------------------------------- data
def load(cleanup: bool) -> pd.DataFrame:
    rows = []
    for p in sorted(parse.RAW.glob("*.md")):
        for a in parse.parse_file(p, cleanup=cleanup):
            rows.append(a)
    df = pd.DataFrame(rows)
    df["kind"] = df.get("kind", pd.Series(index=df.index, dtype=object)).fillna("article")
    df["slug"] = df["slug"].str.replace(r"^law-on-", "", regex=True).str[:32]
    df["chars"] = df["text"].str.len()
    df["clusters"] = df["text"].map(lambda t: len(clusters(normalize(t))))
    df["chunks"] = df["text"].map(lambda t: len(chunk_text(t, CHUNK_CHARS, OVERLAP)))
    df["depth"] = df[parse.LEVEL_NAMES].notna().sum(axis=1)
    df["latin_share"] = df["text"].map(
        lambda t: len(re.findall(r"[A-Za-z]", t)) / max(1, len(re.findall(r"\S", t))))
    return df


def chunk_lengths(df: pd.DataFrame) -> np.ndarray:
    return np.array([len(c) for t in df["text"] for c in chunk_text(t, CHUNK_CHARS, OVERLAP)])


def noise_counts(df: pd.DataFrame) -> dict[str, int]:
    """Lines and records that the cleaning step targets."""
    lines = [l.strip() for t in df["text"] for l in t.split("\n")]
    return {
        "`[IMAGE: …]` lines": sum(l.startswith("[IMAGE") for l in lines),
        "`<!-- … -->` comment lines": sum(l.startswith("<!--") for l in lines),
        "`Current Article number/Page` lines": sum(l.startswith("Current ") for l in lines),
        'translator footnotes (`1055: "…"`)': sum(bool(re.match(r'^\d{3,4}:\s*"', l)) for l in lines),
        "other English-only lines (5+ words)": sum(
            not parse.KHMER.search(l) and len(parse.LATIN_WORD.findall(l)) >= 5
            and not l.startswith(("[IMAGE", "<!--", "Current")) for l in lines),
        "records over 10,000 chars": int((df["chars"] > 10_000).sum()),
        "records under 30 chars": int((df["chars"] < 30).sum()),
        "records with >5% Latin letters": int((df["latin_share"] > 0.05).sum()),
        "exact duplicate texts (extra copies)": int(df.duplicated(["law_id", "text"]).sum()),
    }


def describe(s: pd.Series) -> dict[str, float]:
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"min": s.min(), "p5": q[0.05], "p25": q[0.25], "median": q[0.5], "mean": s.mean(),
            "p75": q[0.75], "p95": q[0.95], "p99": q[0.99], "max": s.max()}


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.0f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v).replace("|", "/").replace("\n", " "))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- figures
def step_area(ax, values, bins, color, label, fill=True):
    counts, edges = np.histogram(values, bins=bins)
    if fill:
        ax.stairs(counts, edges, fill=True, color=color, alpha=0.10, linewidth=0)
    ax.stairs(counts, edges, color=color, linewidth=1.8, label=label)


def fig_length_hist(b, a, col, title, xlabel, name):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    lo = max(1, min(b[col].min(), a[col].min()))
    bins = np.logspace(np.log10(lo), np.log10(max(b[col].max(), a[col].max())), 50)
    step_area(ax, b[col], bins, BEFORE, f"Before cleaning · {len(b):,} records", fill=False)
    step_area(ax, a[col], bins, AFTER, f"After cleaning · {len(a):,} records")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="x", visible=False)
    med = a[col].median()
    ax.axvline(med, color=TEXT2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.text(med / 1.06, ax.get_ylim()[1] * 0.98, f"median {med:,.0f}", color=TEXT2, va="top", ha="right",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"))
    ax.set_xlabel(xlabel + " (log scale)")
    ax.set_ylabel("records")
    frame(fig, ax, title, "Most articles are a few hundred characters; the two curves almost coincide, "
          "since cleaning only touches the tails.", legend=True)
    return save(fig, name)


def fig_articles_per_law(a):
    per = a[a.kind == "article"].groupby("slug").size().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(per))
    ax.vlines(x, 0, per.values, color="#d6d6d6", linewidth=1)
    ax.scatter(x, per.values, s=26, color=AFTER, zorder=3, edgecolor="white", linewidth=0.8)
    short = [n if len(n) <= 10 else n[:10] + "…" for n in per.index]  # long slugs cut at 10 chars
    ax.set_xticks(x, short, rotation=90, fontsize=7.5)
    ax.set_xlim(-0.8, len(per) - 0.2)
    ax.set_ylim(0, per.max() * 1.1)
    ax.grid(axis="x", visible=False)
    thousands(ax, "y")
    for i in list(range(5)) + list(range(len(per) - 3, len(per))):  # label only the extremes
        ax.text(i, per.values[i] + per.max() * 0.025, f"{per.values[i]:,}", ha="center", va="bottom",
                color=TEXT2, fontsize=7.5)
    ax.set_ylabel("articles")
    top5 = per.values[:5].sum() / per.sum()
    frame(fig, ax, f"Articles per law ({len(per)} laws)",
          f"Very uneven: the 5 largest codes hold {top5:.0%} of all articles.",
          source_gap=80)  # below the rotated law names
    return save(fig, "articles_per_law.png")


def fig_chunk_lengths(cb, ca):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bins = np.linspace(0, CHUNK_CHARS + 50, 50)
    step_area(ax, cb, bins, BEFORE, f"Before · {len(cb):,} chunks", fill=False)
    step_area(ax, ca, bins, AFTER, f"After · {len(ca):,} chunks")
    ax.axvline(CHUNK_CHARS, color=TEXT2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.text(CHUNK_CHARS - 12, ax.get_ylim()[1] * 0.97, f"chunk limit {CHUNK_CHARS:,}", ha="right",
            va="top", color=TEXT2, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    thousands(ax, "x")
    ax.set_xlabel("chunk length (characters)")
    ax.set_ylabel("chunks")
    frame(fig, ax, "Chunk length: what the embedding model sees",
          "Most chunks are whole short articles; the bump near the limit is pieces cut from long ones.",
          legend=True)
    return save(fig, "chunk_lengths.png")


def fig_years(laws):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = laws.dropna(subset=["year"]).groupby("year").size()
    ax.bar(y.index.astype(int), y.values, color=AFTER, width=0.62)
    ax.grid(axis="x", visible=False)
    ax.set_yticks(range(0, int(y.max()) + 1, 2))
    ax.set_ylabel("laws")
    since = (laws.year >= 2014).sum() / laws.year.notna().sum()
    frame(fig, ax, "Laws by year (from the file name)",
          f"{since:.0%} of dated laws are from 2014 or later; {laws['year'].isna().sum()} files carry no year.")
    return save(fig, "laws_by_year.png")


def fig_zipf(counts: Counter, name: str, title: str):
    f = np.array(sorted(counts.values(), reverse=True))
    r = np.arange(1, len(f) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.fill_between(r, f, 0.8, color=AFTER, alpha=0.08, linewidth=0)
    ax.loglog(r, f, color=AFTER, linewidth=1.8)
    ax.set_ylim(0.8, f.max() * 1.6)
    once = int((f == 1).sum())
    ax.annotate(f"{once:,} bigrams appear only once", xy=(r[f == 1][0] * 1.3, 1), xytext=(150, 2.2),
                color=TEXT2, fontsize=8.5, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=4, shrinkB=2))
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.annotate(f"top bigram: {f[0]:,}×", xy=(1, f[0]), xytext=(2.2, f[0] * 0.9), color=TEXT2, fontsize=8.5, va="center")
    ax.set_xlabel("rank (log scale)")
    ax.set_ylabel("occurrences (log scale)")
    frame(fig, ax, title, f"{len(f):,} distinct bigrams; a few function words dominate, then a long tail of rare legal terms.")
    return save(fig, name)


def fig_depth(a):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    x = np.arange(0, 6)  # cleaning barely changes nesting, so only "after" is drawn
    da = a[a.kind == "article"]["depth"].value_counts()
    vals = [da.get(i, 0) for i in x]
    ax.bar(x, vals, width=0.55, color=AFTER)
    for i, v in zip(x, vals):
        ax.text(i, v + max(vals) * 0.02, f"{v:,}", ha="center", va="bottom", color=TEXT2, fontsize=8.5)
    ax.set_xticks(x, ["none", "1", "2", "3", "4", "5"])
    ax.set_yticks([])
    ax.set_ylim(0, max(vals) * 1.15)  # headroom for the value labels
    ax.grid(visible=False)
    ax.set_xlabel("hierarchy levels above the article (book › chapter › section › …)")
    two = sum(vals[1:3]) / sum(vals)
    frame(fig, ax, "How deeply articles are nested",
          f"{two:.0%} of articles sit one or two levels deep, typically chapter or chapter › section.")
    return save(fig, "hierarchy_depth.png")


# ---------------------------------------------------------------- report
def main() -> None:
    print("parsing before / after ...")
    b, a = load(cleanup=False), load(cleanup=True)
    laws = a.groupby("law_id").agg(slug=("slug", "first"), title=("title_km", "first"),
                                   year=("year", "first"), category=("category", "first")).reset_index()
    raw = {p.stem: p for p in parse.RAW.glob("*.md")}
    cb, ca = chunk_lengths(b), chunk_lengths(a)

    print("tokenizing ...")
    uni, bi = Counter(), Counter()
    for t in a["text"]:
        toks = tokenize(t)
        uni.update(x for x in toks if "_" not in x)
        bi.update(x for x in toks if "_" in x)
    uni_b = Counter(x for t in b["text"] for x in tokenize(t) if "_" not in x)

    R = []  # report lines
    w = R.append
    w("# EDA: Khmer law corpus\n")
    w("Generated by `python eda/eda.py`. **Before** = the original parser; **after** = the current "
      "parser with the cleaning described in the README (same records as "
      "`data/processed/articles.jsonl`). Both are parsed from the same 64 raw files.\n")

    # 1. overview
    def overview(df, uni_counter):
        art = df[df.kind == "article"]
        return {
            "laws": df.law_id.nunique(), "records": len(df), "articles": len(art),
            "annex records": int((df.kind == "annex").sum()),
            "total chars": int(df.chars.sum()), "total Khmer clusters": int(df.clusters.sum()),
            "median chars / record": float(df.chars.median()), "mean chars / record": float(df.chars.mean()),
            "longest record (chars)": int(df.chars.max()),
            "embedding chunks": int(df.chunks.sum()),
            "records needing >1 chunk": int((df.chunks > 1).sum()),
            "distinct clusters (unigrams)": len(uni_counter),
        }
    ob, oa = overview(b, uni_b), overview(a, uni)
    ov = pd.DataFrame({"metric": list(ob), "before": list(ob.values()), "after": list(oa.values())})
    ov["change"] = ov["after"] - ov["before"]
    w("## 1. Overview\n")
    w(md_table(ov) + "\n")
    # where did the text change? per law, after minus before
    diff = pd.DataFrame({"before": b.groupby("slug").chars.sum(), "after": a.groupby("slug").chars.sum(),
                         "records before": b.groupby("slug").size(), "records after": a.groupby("slug").size()})
    diff["chars change"] = diff["after"] - diff["before"]
    gained, lost = diff[diff["chars change"] > 0], diff[diff["chars change"] < 0]
    w(f"Cleaning changes the record count by {oa['records'] - ob['records']:+,} and the text by "
      f"{oa['total chars'] - ob['total chars']:+,} characters. These two effects pull in opposite directions:\n")
    w(f"- **Recovered: {gained['chars change'].sum():,} chars in {len(gained)} laws.** The original parser "
      "silently dropped some annexes and glossaries: their text sat after a table-of-contents entry or a "
      "heading, where no article was open to receive it. They are now annex records.\n"
      f"- **Removed: {-lost['chars change'].sum():,} chars in {len(lost)} laws.** Noise lines, TOC "
      "duplicates, front-matter copies of annexes, and English text.\n")
    w("Laws whose text changed most:\n")
    top = diff.reindex(diff["chars change"].abs().sort_values(ascending=False).index).head(12).reset_index()
    w(md_table(top[["slug", "records before", "records after", "before", "after", "chars change"]]) + "\n")

    # 2. laws
    w("## 2. Laws\n")
    cat = a.groupby("category").agg(laws=("law_id", "nunique"), articles=("kind", lambda k: (k == "article").sum()),
                                    chars=("chars", "sum")).reset_index()
    cat["category"] = cat["category"].astype(int)
    w("By category (the leading digit of the file name):\n")
    w(md_table(cat) + "\n")
    w(f"![laws by year]({fig_years(laws)})\n")
    w(f"![articles per law]({fig_articles_per_law(a)})\n")
    per = a[a.kind == "article"].groupby(["law_id", "slug"]).agg(
        articles=("text", "size"), chars=("chars", "sum"), median_chars=("chars", "median"),
        max_no=("article_no_int", "max")).reset_index()
    per["year"] = per.law_id.map(laws.set_index("law_id").year).astype("Int64")
    per["title"] = per.law_id.map(laws.set_index("law_id").title).str[:45]
    per["annexes"] = per.law_id.map(a[a.kind == "annex"].groupby("law_id").size()).fillna(0).astype(int)
    per["raw KB"] = per.law_id.map(lambda l: round(raw[l].stat().st_size / 1024))
    per["articles before"] = per.law_id.map(b.groupby("law_id").size()).fillna(0).astype(int)
    # numbering: which numbers 1..max never appear (a gap = missing in the source, or a parse miss)
    nums = a[a.kind == "article"].groupby("law_id").article_no_int.apply(set)
    per["missing nos"] = per.apply(lambda r: len(set(range(1, r.max_no + 1)) - nums[r.law_id]), axis=1)
    per["repeated nos"] = per.law_id.map(
        a[a.kind == "article"].groupby("law_id").article_no.apply(lambda s: int(s.duplicated().sum())))
    per = per.sort_values("articles", ascending=False)
    w("Per law (sorted by size). `missing nos` = numbers between 1 and the highest article number that "
      "never occur; `repeated nos` = extra records sharing a number (amendments, renumbered chapters):\n")
    w(md_table(per[["title", "slug", "year", "articles", "articles before", "annexes", "chars",
                    "median_chars", "max_no", "missing nos", "repeated nos", "raw KB"]]) + "\n")
    gaps = per[per["missing nos"] > 0]
    w(f"{len(gaps)} laws have numbering gaps and {int((per['repeated nos'] > 0).sum())} have repeated "
      "numbers. Gaps usually mean the article is missing from the source file (see the README's known "
      "data issues) or its header is in a format the parser does not recognise.\n")

    # 3. lengths
    w("## 3. Record length\n")
    d = pd.DataFrame({"stat": list(describe(b.chars)), "before (chars)": list(describe(b.chars).values()),
                      "after (chars)": list(describe(a.chars).values()),
                      "after (Khmer clusters)": list(describe(a.clusters).values())})
    w(md_table(d) + "\n")
    w(f"![record length]({fig_length_hist(b, a, 'chars', 'Record length, before vs after cleaning', 'characters per record', 'record_length.png')})\n")
    w("A Khmer cluster is roughly a syllable: the unit the BM25 tokenizer works with.\n")
    w("Longest records **before** cleaning (most are annexes glued to the last article):\n")
    w(md_table(b.nlargest(10, "chars")[["slug", "article_no", "article_title", "chars"]]) + "\n")
    w("Longest records **after** cleaning:\n")
    w(md_table(a.nlargest(10, "chars")[["slug", "kind", "article_no", "article_title", "chars"]]) + "\n")
    short = a[(a.kind == "article") & (a.chars < 40)]
    w(f"Shortest articles after cleaning ({len(short)} under 40 chars; these are genuine one-line articles):\n")
    w(md_table(short[["slug", "article_no", "text"]].head(15)) + "\n")

    # 4. chunks
    w("## 4. Embedding chunks\n")
    w(f"The semantic index splits records into {CHUNK_CHARS}-character chunks with {OVERLAP} characters of "
      "overlap, cutting at a line break or ។ where possible. An article's score is its best chunk's score, "
      "so a record that needs many chunks is one the model only ever sees in pieces.\n")
    cd = pd.DataFrame({"stat": list(describe(pd.Series(cb))), "before": list(describe(pd.Series(cb)).values()),
                       "after": list(describe(pd.Series(ca)).values())})
    w("Chunk length in characters:\n")
    w(md_table(cd) + "\n")
    cap = 8
    kb, ka = b.chunks.clip(upper=cap).value_counts(), a.chunks.clip(upper=cap).value_counts()
    kt = pd.DataFrame({"chunks per record": [str(i) for i in range(1, cap)] + [f"{cap}+"],
                       "records before": [int(kb.get(i, 0)) for i in range(1, cap + 1)],
                       "records after": [int(ka.get(i, 0)) for i in range(1, cap + 1)]})
    w(md_table(kt) + "\n")
    big = a.nlargest(5, "chunks")[["slug", "kind", "article_title", "chars", "chunks"]]
    w("Records split into the most chunks (after cleaning):\n")
    w(md_table(big) + "\n")
    w(f"![chunk lengths]({fig_chunk_lengths(cb, ca)})\n")
    one = (a.chunks == 1).mean()
    w(f"After cleaning, {one:.1%} of records fit in one chunk. The large peak on the left is whole "
      f"short articles; the bump just under {CHUNK_CHARS} is full-size pieces cut from longer records.\n")

    # 5. structure
    w("## 5. Structure\n")
    art_a, art_b = a[a.kind == "article"], b[b.kind == "article"]
    st = pd.DataFrame({
        "field": ["article_title present"] + [f"{l} present" for l in parse.LEVEL_NAMES],
        "before": [art_b.article_title.notna().mean()] + [art_b[l].notna().mean() for l in parse.LEVEL_NAMES],
        "after": [art_a.article_title.notna().mean()] + [art_a[l].notna().mean() for l in parse.LEVEL_NAMES],
    })
    w(md_table(st, floatfmt="{:.1%}") + "\n")
    w(f"![hierarchy depth]({fig_depth(a)})\n")
    no_title = art_a[art_a.article_title.isna()].groupby("slug").size().sort_values(ascending=False).head(8)
    w("Laws with the most untitled articles (their headers carry no title, e.g. `មាត្រា ១.-` followed "
      "directly by text):\n")
    w(md_table(no_title.rename("untitled articles").reset_index()) + "\n")

    # 6. noise
    w("## 6. Data quality: what cleaning removed\n")
    nb, na = noise_counts(b), noise_counts(a)
    nq = pd.DataFrame({"check": list(nb), "before": list(nb.values()), "after": list(na.values())})
    w(md_table(nq) + "\n")
    w("English-only lines go **up** after cleaning because the two recovered glossaries (environment code, "
      "Civil Code) give each term in English and French. Those lines are content, not noise. The extra record "
      "over 10,000 characters is also a recovered glossary.\n")
    w("The remaining records with >5% Latin letters are mostly legitimate: the drug annex's chemical "
      "names, the Eng./Fr. terms in the Civil Code glossary, and abbreviations such as UNSCR. "
      "Records sharing the same text in one law are kept on purpose (repeated amendment texts in the "
      "constitution and the nationality law).\n")
    latin = a[a.latin_share > 0.05].sort_values("latin_share", ascending=False)
    w(md_table(latin[["slug", "kind", "article_no", "latin_share", "chars"]].head(10), floatfmt="{:.2f}") + "\n")

    # 7. annexes
    w("## 7. Annex records (after cleaning)\n")
    ax_ = a[a.kind == "annex"].sort_values("chars", ascending=False)
    w(md_table(ax_[["slug", "article_title", "chars", "chunks"]]) + "\n")

    # 8. vocabulary
    w("## 8. Vocabulary (BM25 tokens, after cleaning)\n")
    n_uni, n_bi = sum(uni.values()), sum(bi.values())
    w(f"- {n_uni:,} cluster tokens, {len(uni):,} distinct; {n_bi:,} bigram tokens, {len(bi):,} distinct.\n"
      f"- {sum(1 for v in bi.values() if v == 1):,} bigrams ({sum(1 for v in bi.values() if v == 1) / len(bi):.0%}) "
      "occur only once: the long tail that makes BM25 precise for rare legal terms.\n")
    top = pd.DataFrame({"rank": range(1, 21),
                        "cluster": [k for k, _ in uni.most_common(20)], "count": [v for _, v in uni.most_common(20)],
                        "bigram": [k.replace("_", " + ") for k, _ in bi.most_common(20)],
                        "count ": [v for _, v in bi.most_common(20)]})
    w(md_table(top) + "\n")
    w("Clusters are smaller than syllables: a final consonant is its own cluster (ការ = កា + រ), so single "
      "clusters carry little meaning. The most frequent bigrams are whole function words (ការ, ដែល, និង, "
      "ត្រូវ, បាន, មាន, ក្នុង). They appear in most articles, so their BM25 idf weight is close to zero, "
      "which is how BM25 discounts them without a stopword list.\n")
    w(f"![zipf]({fig_zipf(bi, 'zipf_bigrams.png', 'Bigram frequency by rank')})\n")

    # 9. eval set
    qpath = ROOT / "eval" / "queries.jsonl"
    if qpath.exists():
        w("## 9. Evaluation set\n")
        Q = pd.DataFrame([json.loads(l) for l in open(qpath, encoding="utf-8")])
        Q["chars"] = Q["query"].str.len()
        Q["n_rel"] = Q["relevant"].map(lambda r: sum(1 for g in r.values() if g > 0))
        Q["n2"] = Q["relevant"].map(lambda r: sum(1 for g in r.values() if g == 2))
        w(f"- {len(Q)} questions, {Q.chars.median():.0f} chars median length "
          f"(articles: {a.chars.median():.0f}).\n"
          f"- relevant articles per question: median {Q.n_rel.median():.0f}, max {Q.n_rel.max()}; "
          f"{int((Q.n_rel == 1).sum())} questions have a single relevant article.\n")
        ids = a.set_index("id")
        law_of = lambda i: ids.slug.get(i)  # noqa: E731
        qlaw = Q["relevant"].map(lambda r: law_of(next((i for i, g in r.items() if g == 2), next(iter(r)))))
        cov = pd.DataFrame({"questions": qlaw.value_counts()})
        cov.index.name = "law"
        cov["corpus articles"] = a[a.kind == "article"].groupby("slug").size()
        cov["corpus share"] = cov["corpus articles"] / len(a[a.kind == "article"])
        cov = cov.reset_index()
        big = cov.sort_values("corpus articles", ascending=False).iloc[0]
        w(f"Questions cover {len(cov)} of {a.law_id.nunique()} laws (the sample took at most 8 articles per "
          f"law). {a.law_id.nunique() - len(cov)} laws have no question at all, so the metrics say nothing "
          f"about them. The largest covered law, {big.law}, holds {big['corpus share']:.0%} of the corpus "
          f"but {big.questions / len(Q):.0%} of the questions:\n")
        w(md_table(cov, floatfmt="{:.1%}") + "\n")

    (OUT / "report.md").write_text("\n".join(R), encoding="utf-8")
    stats = {"before": ob, "after": oa, "noise_before": nb, "noise_after": na}
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"wrote {OUT / 'report.md'}, {OUT / 'stats.json'} and {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
