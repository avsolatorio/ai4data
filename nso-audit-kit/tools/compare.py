#!/usr/bin/env python3
"""Compare two audit profiles of the same office: two independent runs, or a re-run after a mission.

    python3 tools/compare.py results/GHA/GHA-20270110/profile.json results/GHA/GHA-20270614/profile.json
    python3 tools/compare.py a.json b.json --markdown > diff.md

Reports check status agreement (the reproducibility measure), status changes, portals
added or lost, external score changes and finding counts by dimension. Exit code 0 always.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

RANK = {"fail": 0, "partial": 1, "pass": 2}


def norm_url(u):
    return (u or "").lower().replace("http://", "https://").rstrip("/").replace("://www.", "://")


def compare(a, b):
    A, _ = ak.split_input(a)
    B, _ = ak.split_input(b)
    ca = {c["id"]: c for c in A["checks"]}
    cb = {c["id"]: c for c in B["checks"]}
    rows, same, both_run, adjacent = [], 0, 0, 0
    for cid in ak.CHECK_ORDER:
        sa, sb = ca.get(cid, {}).get("status"), cb.get(cid, {}).get("status")
        if sa in RANK and sb in RANK:
            both_run += 1
            same += sa == sb
            adjacent += abs(RANK[sa] - RANK[sb]) <= 1
        if sa != sb:
            move = ""
            if sa in RANK and sb in RANK:
                move = "better" if RANK[sb] > RANK[sa] else "worse"
            elif sb in RANK:
                move = "now checked"
            elif sa in RANK:
                move = "no longer checked"
            rows.append((cid, ca.get(cid, {}).get("name", ""), sa, sb, move))
    pa = {norm_url(p["url"]): p for p in A["estate"]}
    pb = {norm_url(p["url"]): p for p in B["estate"]}
    sc = []
    sa_ = {(s["source"], s["indicator"]): s for s in A["external_scores"]}
    sb_ = {(s["source"], s["indicator"]): s for s in B["external_scores"]}
    for k in sorted(set(sa_) | set(sb_)):
        x, y = sa_.get(k, {}), sb_.get(k, {})
        if (x.get("value"), x.get("year")) != (y.get("value"), y.get("year")):
            sc.append((k[1], x.get("value"), x.get("year"), y.get("value"), y.get("year")))
    fd = {}
    for f in A["findings"]:
        fd.setdefault(f["dimension"], [0, 0])[0] += 1
    for f in B["findings"]:
        fd.setdefault(f["dimension"], [0, 0])[1] += 1
    return {"a": A["audit"]["id"], "b": B["audit"]["id"], "office_a": A["nso"]["iso3"], "office_b": B["nso"]["iso3"],
            "checks_both_run": both_run, "same_status": same, "within_one_step": adjacent,
            "agreement": round(same / both_run, 3) if both_run else None, "changes": rows,
            "portals_only_a": [pa[u]["url"] for u in pa if u not in pb], "portals_only_b": [pb[u]["url"] for u in pb if u not in pa],
            "score_changes": sc, "findings_by_dimension": fd}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--markdown", action="store_true")
    x = ap.parse_args(argv)
    r = compare(ak.load_json(x.a), ak.load_json(x.b))
    if r["office_a"] != r["office_b"]:
        print(f"note: different offices ({r['office_a']} and {r['office_b']})")
    print(f"# {r['a']} compared with {r['b']}\n")
    print(f"Check status agreement: {r['same_status']} of {r['checks_both_run']} checks run in both"
          f" ({(r['agreement'] or 0) * 100:.0f} percent); {r['within_one_step']} within one step.\n")
    if r["changes"]:
        print("| Check | Name | " + r["a"] + " | " + r["b"] + " | Change |\n| --- | --- | --- | --- | --- |")
        for row in r["changes"]:
            print("| " + " | ".join(str(v or "") for v in row) + " |")
        print()
    if r["portals_only_a"] or r["portals_only_b"]:
        print("Portals only in " + r["a"] + ": " + (", ".join(r["portals_only_a"]) or "none"))
        print("Portals only in " + r["b"] + ": " + (", ".join(r["portals_only_b"]) or "none") + "\n")
    if r["score_changes"]:
        print("| Score | " + r["a"] + " | " + r["b"] + " |\n| --- | --- | --- |")
        for s in r["score_changes"]:
            print(f"| {s[0]} | {s[1]} ({s[2]}) | {s[3]} ({s[4]}) |")
        print()
    print("Findings by dimension: " + ", ".join(f"{d} {v[0]}->{v[1]}" for d, v in sorted(r["findings_by_dimension"].items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
