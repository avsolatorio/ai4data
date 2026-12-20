#!/usr/bin/env python3
"""Crosswalk between published AI-readiness frameworks and the kit's checks.

    python3 tools/crosswalk.py --validate                  # spec/frameworks.json, mission bank, AI4Data links agree with the checks
    python3 tools/crosswalk.py --docs                      # write docs/CROSSWALK.md
    python3 tools/crosswalk.py --docs --check              # exit 1 if docs/CROSSWALK.md is out of date
    python3 tools/crosswalk.py audits/GHA-20270110/profile.json [--framework speed] [--json]

With a profile it prints a framework view of one audit: for each framework item, the status of
the checks mapped to it, the mission questions from spec/mission_question_bank.json that fit
the gaps, and the AI4Data materials for every failed or partial check. It reads the profile
only; it never changes it, so the audit page and its hashes are unaffected.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

DOC = ak.KIT / "docs" / "CROSSWALK.md"
COVERAGE = ("covered", "partly", "not_covered", "mission")
RANK = {"fail": 0, "partial": 1, "pass": 2}


def cur_checks(it):
    """Checks that see an item in the current kit: the newest checks_1_x the item has (1.3, 1.2, else 1.1)."""
    return it.get("checks_1_3", it.get("checks_1_2", it["checks_1_1"]))


def cur_cov(it):
    return it.get("coverage_1_3", it.get("coverage_1_2", it["coverage_1_1"]))


def load():
    return ak.spec("frameworks"), ak.spec("mission_question_bank"), ak.spec("ai4data_resources")


def validate_specs():
    """Return a list of problems; empty means the crosswalk, bank and links agree with spec/checks.json."""
    fw, bank, res = load()
    spec = ak.checks_spec()
    v10 = set(ak.checks_for_version("1.0"))
    dims = {d["id"] for d in ak.dimensions()}
    mq = {q["id"] for q in bank["questions"]}
    rid = {r["id"] for r in res["resources"]}
    errs = []
    for f in fw["frameworks"]:
        seen = set()
        for it in f["items"]:
            tag = f"{f['id']}:{it['id']}"
            if it["id"] in seen:
                errs.append(f"{tag} duplicate item")
            seen.add(it["id"])
            for k in ("coverage_1_0", "coverage_1_1", "coverage_1_2", "coverage_1_3"):
                if k in it and it[k] not in COVERAGE:
                    errs.append(f"{tag} {k} '{it[k]}' not in {COVERAGE}")
            for c in it["checks_1_0"]:
                if c not in v10:
                    errs.append(f"{tag} checks_1_0 names {c}, which is not a 1.0 check")
            for c in it["checks_1_1"]:
                if c not in spec or ak._v(spec[c].get("since", "1.0")) > ak._v("1.1"):
                    errs.append(f"{tag} checks_1_1 names {c}, which is not a 1.1 check")
            for v in ("1_2", "1_3"):
                for c in it.get(f"checks_{v}", []):
                    if c not in spec:
                        errs.append(f"{tag} checks_{v} names unknown check {c}")
                if (f"checks_{v}" in it) != (f"coverage_{v}" in it):
                    errs.append(f"{tag} needs both checks_{v} and coverage_{v}, or neither")
            if cur_cov(it) in ("covered", "partly") and not cur_checks(it):
                errs.append(f"{tag} is {cur_cov(it)} but names no check")
            if cur_cov(it) == "mission" and not it["mission_questions"]:
                errs.append(f"{tag} is mission but names no mission question")
            for q in it["mission_questions"]:
                if q not in mq:
                    errs.append(f"{tag} names unknown mission question {q}")
    for q in bank["questions"]:
        if q["dimension"] not in dims:
            errs.append(f"{q['id']} dimension {q['dimension']} unknown")
        for c in q["related_checks"]:
            if c not in spec:
                errs.append(f"{q['id']} related check {c} unknown")
        for r in q["ai4data"]:
            if r not in rid:
                errs.append(f"{q['id']} AI4Data resource {r} unknown")
    for r in res["resources"]:
        if not re.fullmatch(r"https://[^\s?#]+", r["url"]):
            errs.append(f"resource {r['id']}: url must be https with no query or fragment")
    for c, ids in res["by_check"].items():
        if c not in spec:
            errs.append(f"by_check names unknown check {c}")
        for r in ids:
            if r not in rid:
                errs.append(f"by_check {c} names unknown resource {r}")
    missing = [c for c in spec if c not in res["by_check"]]
    if missing:
        errs.append(f"by_check has no entry for {missing}")
    for c in spec.values():
        if c.get("since", "1.0") != "1.0" and not c.get("frameworks"):
            errs.append(f"{c['id']} was added in {c['since']} but names no framework source")
    return errs


def _cov_counts(items, key):
    out = {k: 0 for k in COVERAGE}
    for it in items:
        out[it[key]] += 1
    return out


def render_docs():
    fw, bank, res = load()
    spec = ak.checks_spec()
    dims = ak.dimensions()
    R = {r["id"]: r for r in res["resources"]}
    L = ["# Readiness frameworks crosswalk", "",
         f"Generated from `spec/frameworks.json`, `spec/mission_question_bank.json` and `spec/ai4data_resources.json` "
         f"(spec {fw['spec_version']}) by `tools/crosswalk.py --docs`. Do not edit by hand.", "",
         "What each published AI-readiness framework assesses, and which audit checks see it from public evidence. "
         "**covered**: the checks answer it. **partly**: the checks see part; the rest is a mission question. "
         "**not_covered**: checkable, but no check yet. **mission**: only the office can answer.", "",
         "## Summary", "",
         "| Framework | Items | Covered 1.0 → 1.1 → 1.3 | Partly 1.0 → 1.1 → 1.3 | Not covered 1.0 → 1.1 → 1.3 | Mission only (1.3) |",
         "|---|---|---|---|---|---|"]
    for f in fw["frameworks"]:
        a, b = _cov_counts(f["items"], "coverage_1_0"), _cov_counts(f["items"], "coverage_1_1")
        c = {k: 0 for k in COVERAGE}
        for it in f["items"]:
            c[cur_cov(it)] += 1
        L.append(f"| {f['name']} | {len(f['items'])} | {a['covered']} → {b['covered']} → {c['covered']} | "
                 f"{a['partly']} → {b['partly']} → {c['partly']} | "
                 f"{a['not_covered'] + a['mission']} → {b['not_covered']} → {c['not_covered']} | {c['mission']} |")
    L += ["", "In 1.0 an item no check could see counted as not covered; 1.1 splits those into new checks, partial checks "
          "and mission questions. 1.2 adds five checks on who the data reach: C7 local-language search, Q7 disaggregation, "
          "M5 area codes and boundaries, S13 accessibility and S14 low bandwidth. 1.3 adds eight operational checks that "
          "inform standards adoption, tools and investment: T1 standards and methods (SPI 5.2), T2 IMF data standard, "
          "T3 SDMX and DSD alignment, T4 classification versions, T5 platform lifecycle, I1 statistics plan cycle, "
          "I2 World Bank financing and I3 donor financing (CRS 16062). They see few AI-readiness framework items, so the "
          "crosswalk changes little.", "",
          "## Checks added after 1.0", "", "| Check | Since | Dimension | Question | Drawn from |", "|---|---|---|---|---|"]
    dn = {d["id"]: d["name"] for d in dims}
    for c in spec.values():
        if c.get("since", "1.0") != "1.0":
            L.append(f"| {c['id']} {c['name']} | {c['since']} | {c['dimension']} {dn[c['dimension']]} | {c['question']} | {'; '.join(c['frameworks'])} |")
    L += ["", "## Checks by dimension (WBG AI-Readiness Assessment Framework)", "",
          "| Dimension | Desk view | Checks in 1.0 | Added in 1.1 | Added in 1.2 | Added in 1.3 |", "|---|---|---|---|---|---|"]
    for d in dims:
        by_v = {v: [c["id"] for c in spec.values() if c["dimension"] == d["id"] and c.get("since", "1.0") == v]
                for v in ("1.0", "1.1", "1.2", "1.3")}
        L.append(f"| {d['id']} {d['name']} | {d['desk_visible'].replace('_', ' ')} | {', '.join(by_v['1.0']) or '-'} | "
                 f"{', '.join(by_v['1.1']) or '-'} | {', '.join(by_v['1.2']) or '-'} | {', '.join(by_v['1.3']) or '-'} |")
    for f in fw["frameworks"]:
        L += ["", f"## {f['name']}", "", f"Source read: <{f['source_read']}>", "", f"How it assesses: {f['how_it_assesses']}", "",
              f"Use in the audit: {f['use_in_audit']}", "",
              "| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |", "|---|---|---|---|---|---|---|"]
        for it in f["items"]:
            before = it["coverage_1_0"] + (f" ({', '.join(it['checks_1_0'])})" if it["checks_1_0"] else "")
            mid = it["coverage_1_1"] + (f": {', '.join(it['checks_1_1'])}" if it["checks_1_1"] else "")
            now = (cur_cov(it) + (f": {', '.join(cur_checks(it))}" if cur_checks(it) else "")) if ("checks_1_2" in it or "checks_1_3" in it) else "as 1.1"
            L.append(f"| {it['id']} | {it['name']} | {before} | {mid} | {now} | {', '.join(it['mission_questions']) or '-'} | {it.get('note', '')} |")
    L += ["", "## Related frameworks", ""] + [f"- **{r['name']}**: {r['relation']}" for r in fw["related"]]
    L += ["", "## Mission question bank", "",
          "Stage 4 picks from these for what a desk audit cannot see, rewords them for the office and cites the related checks.", "",
          "| Id | Dimension | Question | Sources | Related checks |", "|---|---|---|---|---|"]
    for q in bank["questions"]:
        L.append(f"| {q['id']} | {q['dimension']} | {q['question']} | {', '.join(q['sources'])} | {', '.join(q['related_checks'])} |")
    L += ["", "## AI4Data materials by check", "",
          f"Addresses opened on {res['checked_on']}. Cite them in recommendations where they help the office act.", "",
          "| Check | Materials |", "|---|---|"]
    for cid in ak.CHECK_ORDER:
        ids = res["by_check"].get(cid, [])
        L.append(f"| {cid} {spec[cid]['name']} | {'; '.join(f'[{R[i]['title']}]({R[i]['url']})' for i in ids) or '-'} |")
    L += ["", "### All materials", ""] + [f"- [{r['title']}]({r['url']}): {r['what']}" for r in res["resources"]]
    return "\n".join(L) + "\n"


def item_signal(statuses):
    run = [s for s in statuses if s in RANK]
    if not statuses:
        return "mission only"
    if not run:
        return "not checked"
    if all(s == "pass" for s in run):
        return "met" if len(run) == len(statuses) else "met where checked"
    if all(s == "fail" for s in run):
        return "gap"
    return "partial"


def audit_view(profile, only=None):
    fw, bank, res = load()
    p, _ = ak.split_input(profile)
    st = {c["id"]: c["status"] for c in p["checks"]}
    names = {c["id"]: c["name"] for c in p["checks"]}
    R = {r["id"]: r for r in res["resources"]}
    out = {"audit_id": p["audit"]["id"], "kit_version": ak.profile_kit_version(p), "frameworks": [], "mission_questions": [],
           "ai4data_by_check": {}}
    wanted = set()
    for f in fw["frameworks"]:
        if only and f["id"] != only:
            continue
        rows = []
        for it in f["items"]:
            cs = [c for c in cur_checks(it) if c in st]
            sig = item_signal([st[c] for c in cs])
            if cur_cov(it) == "mission":
                sig = "mission only"
            elif cur_checks(it) and not cs:
                sig = "not in this profile"
            rows.append({"id": it["id"], "name": it["name"], "checks": {c: st[c] for c in cs}, "signal": sig,
                         "mission_questions": it["mission_questions"]})
            if sig != "met" and it["mission_questions"]:
                wanted.update(it["mission_questions"])
        out["frameworks"].append({"id": f["id"], "name": f["name"], "items": rows})
    for q in bank["questions"]:
        if q["id"] in wanted:
            out["mission_questions"].append(q)
    for cid in ak.CHECK_ORDER:
        if st.get(cid) in ("fail", "partial"):
            out["ai4data_by_check"][cid] = {"name": names[cid], "status": st[cid],
                                           "materials": [{"title": R[i]["title"], "url": R[i]["url"]} for i in res["by_check"].get(cid, [])]}
    return out


def audit_markdown(v):
    L = [f"# Framework view of {v['audit_id']} (kit {v['kit_version']})", "",
         "Signals come from the audit's check statuses: met, partial, gap, not checked (could not check or not run), "
         "not in this profile (checks added after the profile's kit version), or mission only. They are desk signals, not scores in the framework's own scale.", ""]
    for f in v["frameworks"]:
        L += [f"## {f['name']}", "", "| Item | Signal | Checks | Mission questions |", "|---|---|---|---|"]
        for r in f["items"]:
            L.append(f"| {r['id']} {r['name']} | {r['signal']} | {', '.join(f'{c} {s}' for c, s in r['checks'].items()) or '-'} | "
                     f"{', '.join(r['mission_questions']) or '-'} |")
        L.append("")
    L += ["## Mission questions that fit the gaps", "",
          "Pick the ones that matter for this office (4 to 12 in the profile in total) and tie each to a finding or check.", ""]
    L += [f"- **{q['id']}** ({q['dimension']}) {q['question']} Related: {', '.join(q['related_checks'])}." for q in v["mission_questions"]]
    L += ["", "## AI4Data materials for failed and partial checks", ""]
    for cid, x in v["ai4data_by_check"].items():
        mats = "; ".join(f"[{m['title']}]({m['url']})" for m in x["materials"]) or "none listed"
        L.append(f"- **{cid} {x['name']}** ({x['status']}): {mats}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile", nargs="?")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--docs", action="store_true")
    ap.add_argument("--check", action="store_true", help="with --docs: only check that docs/CROSSWALK.md is current")
    ap.add_argument("--framework", help="limit the audit view to one framework id (for example speed)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.validate:
        errs = validate_specs()
        for e in errs:
            print("error:", e)
        print(f"{len(errs)} problem(s)" + (" -- OK" if not errs else ""))
        return 1 if errs else 0
    if a.docs:
        out = render_docs()
        if a.check:
            ok = DOC.exists() and DOC.read_text(encoding="utf-8") == out
            print("docs/CROSSWALK.md is current" if ok else "docs/CROSSWALK.md is out of date; run tools/crosswalk.py --docs")
            return 0 if ok else 1
        DOC.write_text(out, encoding="utf-8")
        print(f"wrote {DOC} ({len(out.splitlines())} lines)")
        return 0
    if not a.profile:
        ap.error("give a profile, --validate or --docs")
    v = audit_view(ak.load_json(a.profile), a.framework)
    print(json.dumps(v, ensure_ascii=False, indent=1) if a.json else audit_markdown(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
