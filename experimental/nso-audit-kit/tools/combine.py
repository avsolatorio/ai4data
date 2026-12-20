#!/usr/bin/env python3
"""Combine two audits of the same office into one profile, so the reports cover every check.

    python3 tools/combine.py --base audits/RWA-20261217/profile.json \
        --add audits/RWA-20261220/profile.json --out audits/RWA-20261220/profile-combined.json \
        --supersede F10=F3 --headline "..." --lede "..."

Typical use: the kit 1.1 audit ran the 36 earlier checks and a later kit 1.3 run added the
eight operational checks. Nothing is re-graded; every check keeps the status, evidence and
date of the run that made it.

- The audit block (id, date, kit version) comes from --add; --headline and --lede replace its
  text, and notes say which run each part came from.
- Evidence from --base keeps its ids; evidence from --add is renumbered after it, and its
  note starts with "From audit <id>". Stored copies keep their paths, so write the combined
  profile next to the --add profile (its snapshots/ folder).
- Portals from --add that have the same address as a --base portal are mapped onto it.
- A check run in --add replaces the same check in --base; a check marked not_run in --add
  keeps --base's result.
- --supersede OLD=NEW drops a --base finding that a newer --add finding replaces (ids are the
  ids in each source). Questions that pointed to the old finding point to the new one.
- Findings are re-sorted in the validator's order and renumbered F1..Fn; questions Q1..Qn.
- Dimension summaries: the --add headline where only --add ran checks in that dimension,
  the --base headline where only --base did, and both joined where both did.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

KIND_ORDER = ["strength", "gap", "risk", "inconsistency"]
SEV_ORDER = ["high", "medium", "low", "none"]


def _norm_url(u):
    return re.sub(r"^https?://(www\.)?", "", (u or "").strip().lower()).rstrip("/")


def _remap(ids, m):
    return [m.get(i, i) for i in (ids or [])]


def combine(base, add, supersede=(), headline=None, lede=None):
    base, add = copy.deepcopy(base), copy.deepcopy(add)
    out = copy.deepcopy(add)
    bid, aid = base["audit"]["id"], add["audit"]["id"]

    # evidence
    ev = list(base["evidence"])
    for e in ev:
        e["note"] = (f"From audit {bid}. " + (e.get("note") or "")).strip()
    emap, n = {}, len(ev)
    for e in add["evidence"]:
        n += 1
        new = f"E{n}"
        emap[e["id"]] = new
        e["id"] = new
        e["note"] = (f"From audit {aid}. " + (e.get("note") or "")).strip()
        ev.append(e)

    # portals
    est = list(base["estate"])
    by_url = {_norm_url(p["url"]): p["id"] for p in est}
    pmap, n = {}, len(est)
    for p in add["estate"]:
        k = _norm_url(p["url"])
        if k in by_url:
            pmap[p["id"]] = by_url[k]
            bp = next(x for x in est if x["id"] == by_url[k])
            bp["evidence_ids"] = bp.get("evidence_ids", []) + _remap(p.get("evidence_ids"), emap)
            if p.get("platform") and not bp.get("platform"):
                bp["platform"] = p["platform"]
            continue
        n += 1
        pmap[p["id"]] = f"P{n}"
        p["id"] = f"P{n}"
        p["evidence_ids"] = _remap(p.get("evidence_ids"), emap)
        est.append(p)

    # checks
    ck = {c["id"]: c for c in base["checks"]}
    from_add = set()
    for c in add["checks"]:
        if c["status"] == "not_run" and c["id"] in ck:
            continue
        c["evidence_ids"] = _remap(c.get("evidence_ids"), emap)
        if c.get("portal_ids"):
            c["portal_ids"] = _remap(c["portal_ids"], pmap)
        ck[c["id"]] = c
        if c["status"] != "not_run":
            from_add.add(c["id"])
    order = {cid: i for i, cid in enumerate(ak.CHECK_ORDER)}
    checks = sorted(ck.values(), key=lambda c: order.get(c["id"], 999))

    # findings
    sup = dict(s.split("=", 1) for s in supersede)
    fb = [f for f in base["findings"] if f["id"] not in sup]
    for f in fb:
        f["_src"] = ("b", f["id"])
    fa = add["findings"]
    for f in fa:
        f["_src"] = ("a", f["id"])
        f["evidence_ids"] = _remap(f.get("evidence_ids"), emap)
    allf = fb + fa
    allf.sort(key=lambda f: (KIND_ORDER.index(f["kind"]) if f["kind"] in KIND_ORDER else 9,
                             SEV_ORDER.index(f["severity"]) if f["severity"] in SEV_ORDER else 9, f["dimension"]))
    fmap_b, fmap_a = {}, {}
    for i, f in enumerate(allf, 1):
        src, old = f.pop("_src")
        (fmap_b if src == "b" else fmap_a)[old] = f"F{i}"
        f["id"] = f"F{i}"
    for old, new in sup.items():
        fmap_b[old] = fmap_a[new]

    # questions
    qs = []
    for src, items, fm in (("b", base.get("mission_questions", []), fmap_b), ("a", add.get("mission_questions", []), fmap_a)):
        for q in items:
            rel = []
            for r in q.get("related_ids", []):
                r2 = fm.get(r) if r.startswith("F") else (emap.get(r, r) if src == "a" and r.startswith("E") else
                                                          (pmap.get(r, r) if src == "a" and r.startswith("P") else r))
                if r2 and r2 not in rel:
                    rel.append(r2)
            q["related_ids"] = rel
            q["why"] = re.sub(r"\bF(\d+)\b", lambda m: fm.get(m.group(0), m.group(0)), q.get("why", ""))
            qs.append(q)
    qs.sort(key=lambda q: q["dimension"])
    for i, q in enumerate(qs, 1):
        q["id"] = f"Q{i}"

    # summaries
    sb = {s["dimension"]: s for s in base.get("dimension_summaries", [])}
    sa = {s["dimension"]: s for s in add.get("dimension_summaries", [])}
    dims_b = {c["dimension"] for c in base["checks"] if c["status"] != "not_run"}
    dims_a = {ck_["dimension"] for ck_ in checks if ck_["id"] in from_add}
    summ = []
    for d in ak.dimensions():
        i = d["id"]
        hb = (sb.get(i) or {}).get("headline", "TODO")
        ha = (sa.get(i) or {}).get("headline", "TODO")
        s = copy.deepcopy(sb.get(i) or sa.get(i) or {"dimension": i, "headline": "TODO",
                                                       "desk_visible": d["desk_visible"], "confidence": "low", "counts": {}})
        if i in dims_a and i in dims_b and ha != "TODO" and hb != "TODO":
            s["headline"] = f"{hb} {ha}"
        elif i in dims_a and ha != "TODO":
            s["headline"] = ha
        else:
            s["headline"] = hb
        summ.append(s)

    out["evidence"], out["estate"], out["checks"], out["findings"] = ev, est, checks, allf
    out["mission_questions"], out["dimension_summaries"] = qs, summ
    out["external_scores"] = base.get("external_scores", []) + add.get("external_scores", [])
    for s in out["external_scores"]:
        s["evidence_ids"] = s.get("evidence_ids", [])
    out["unverified"] = base.get("unverified", []) + add.get("unverified", [])
    a = out["audit"]
    if headline:
        a["headline"] = headline
    if lede:
        a["lede"] = lede
    a["notes"] = (f"Combined profile: checks from audit {bid} (kit {base['audit'].get('kit_version')}, "
                  f"{(base['audit'].get('started_at') or '')[:10]}) and audit {aid} (kit {add['audit'].get('kit_version')}, "
                  f"{(add['audit'].get('started_at') or '')[:10]}). Each check keeps the status, evidence and date of the run that made it. "
                  f"From {aid}: {', '.join(sorted(from_add, key=lambda x: order.get(x, 999))) or 'none'}."
                  + (f" Superseded findings of {bid}: " + ", ".join(f"{o} by {aid} {n_}" for o, n_ in sup.items()) + "." if sup else ""))
    a["network_limits"] = [f"{bid}: {x}" for x in base["audit"].get("network_limits", [])] + \
                          [f"{aid}: {x}" for x in add["audit"].get("network_limits", [])]
    ak.recount(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--supersede", action="append", default=[], help="OLD=NEW finding ids (base=add)")
    ap.add_argument("--headline")
    ap.add_argument("--lede")
    a = ap.parse_args(argv)
    out = combine(ak.load_json(a.base), ak.load_json(a.add), a.supersede, a.headline, a.lede)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"combined {len(out['checks'])} checks ({out['coverage']['checks_run']} run), {len(out['findings'])} findings, "
          f"{len(out['evidence'])} evidence records, {len(out['estate'])} portals -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
