"""Remap article ids in eval/queries.jsonl after articles.jsonl was re-parsed.

Ids are "<law_id>#<seq>", so removing a record shifts later ids in that law.
Old records are matched to new ones by (law, article no., text):
  1. exact text (in order, since the constitution repeats identical articles)
  2. the new text is a prefix of the old one (annex cut off the end)
  3. same law and article number (text was cleaned, or the old record was a TOC duplicate)

  python eval/remap_ids.py OLD_articles.jsonl
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
old = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
new = [json.loads(l) for l in open(ROOT / "data/processed/articles.jsonl", encoding="utf-8")]

by_text = defaultdict(list)
by_no = defaultdict(list)
for a in new:
    by_text[(a["law_id"], a["article_no"], a["text"])].append(a["id"])
    by_no[(a["law_id"], a["article_no"])].append(a)

mapping, how = {}, {}
for a in old:
    k = (a["law_id"], a["article_no"], a["text"])
    if by_text[k]:
        mapping[a["id"]] = by_text[k].pop(0)
        how[a["id"]] = "exact"
        continue
    cands = by_no[(a["law_id"], a["article_no"])]
    pre = [x for x in cands if a["text"].startswith(x["text"])]
    if pre:
        mapping[a["id"]], how[a["id"]] = pre[0]["id"], "annex-trimmed"
    elif cands:
        mapping[a["id"]], how[a["id"]] = cands[0]["id"], "same law + article no."
    else:
        mapping[a["id"]], how[a["id"]] = None, "dropped"

qpath = ROOT / "eval/queries.jsonl"
out, log = [], []
for line in open(qpath, encoding="utf-8"):
    q = json.loads(line)
    rel = {}
    for aid, g in q["relevant"].items():
        nid = mapping.get(aid)
        if nid is None:
            log.append(f"{q['qid']}: {aid} grade {g} dropped (no new record)")
            continue
        if how[aid] != "exact":
            log.append(f"{q['qid']}: {aid} -> {nid} grade {g} ({how[aid]})")
        rel[nid] = max(g, rel.get(nid, 0))  # merged duplicates keep the higher grade
    q["relevant"] = rel
    if "judged" in q:
        q["judged"] = list(dict.fromkeys(mapping[i] for i in q["judged"] if mapping.get(i)))
    out.append(json.dumps(q, ensure_ascii=False))
qpath.write_text("\n".join(out) + "\n", encoding="utf-8")

changed = sum(1 for a in old if mapping[a["id"]] != a["id"])
print(f"{len(old)} old ids, {changed} changed id; {len(log)} relevance labels needed more than an exact match")
print("\n".join(log))
