#!/usr/bin/env python3
"""Validate an audit profile against the kit's schema and rules.

    python3 tools/validate.py audits/GHA-20270110/profile.json          # final profile
    python3 tools/validate.py audits/GHA-20270110/profile.json --draft  # work in progress
    python3 tools/validate.py profile.json --json                        # machine-readable

Errors stop the build. Warnings are for the reviewer. Exit code 1 when there are errors.
Rules come from spec/rules.md; each message names the rule it enforces.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

KIND_ORDER = ["strength", "gap", "risk", "inconsistency"]
SEV_ORDER = ["high", "medium", "low", "none"]


def _schema_errors(data):
    try:
        import jsonschema
    except ImportError:
        return [], "jsonschema not installed: schema check skipped, rule checks still run"
    schema = ak.load_json(ak.SPEC / "profile.schema.json")
    v = jsonschema.Draft202012Validator(schema)
    out = []
    profile, bundle = ak.split_input(data)
    target = profile
    sub = schema["$defs"]["profile"]
    sv = jsonschema.Draft202012Validator(dict(sub, **{"$defs": schema["$defs"]}))
    for e in sorted(sv.iter_errors(target), key=lambda e: list(e.path)):
        loc = "/".join(str(p) for p in e.path) or "(root)"
        out.append(f"[schema] {loc}: {e.message[:240]}")
    return out, None


def validate(data, draft=False):
    errors, warnings = [], []
    E, W = errors.append, warnings.append
    sch, note = _schema_errors(data)
    if note:
        W(note)
    profile, bundle = ak.split_input(data)
    p = profile
    if draft:
        # in a draft, empty lists and TODO text are expected
        for s in sch:
            (W if ("minItems" in s or "should be non-empty" in s or "is too short" in s) else E)(s)
    else:
        errors.extend(sch)
    if errors and any(s.startswith("[schema] (root)") for s in errors):
        return errors, warnings

    spec = ak.checks_spec()
    dims = {d["id"]: d for d in ak.dimensions()}
    offers = {o["component"] for o in ak.offers()}

    def ids(items, key="id"):
        seen, dup = set(), set()
        for x in items:
            i = x.get(key)
            if i in seen:
                dup.add(i)
            seen.add(i)
        return seen, dup

    ev_ids, d = ids(p.get("evidence", []))
    ev_by_id = {e.get("id"): e for e in p.get("evidence", [])}
    if d:
        E(f"[R-ID] duplicate evidence ids: {sorted(d)}")
    por_ids, d = ids(p.get("estate", []))
    if d:
        E(f"[R-ID] duplicate portal ids: {sorted(d)}")
    f_ids, d = ids(p.get("findings", []))
    if d:
        E(f"[R-ID] duplicate finding ids: {sorted(d)}")
    q_ids, d = ids(p.get("mission_questions", []))
    if d:
        E(f"[R-ID] duplicate question ids: {sorted(d)}")

    # checks: the fixed set for the profile's kit version (27 in 1.0, 36 in 1.1, 41 in 1.2, 49 from 1.3), in spec order
    ck = {c["id"]: c for c in p.get("checks", [])}
    kv = ak.profile_kit_version(p)
    if ak._v(kv) > ak._v(ak.KIT_VERSION):
        W(f"[R-CHECKS] profile kit_version {kv} is newer than this kit ({ak.KIT_VERSION})")
    missing = [i for i in ak.checks_for_version(kv) if i not in ck]
    extra = [i for i in ck if i not in spec]
    if missing:
        E(f"[R-CHECKS] missing checks: {missing}")
    if extra:
        E(f"[R-CHECKS] checks not in spec/checks.json: {extra}")
    if [c["id"] for c in p.get("checks", []) if c["id"] in spec] != [i for i in ak.CHECK_ORDER if i in ck]:
        W("[R-ORDER] checks are not in catalogue order (C1..S14, then T1..I3)")
    for cid, c in ck.items():
        s = spec.get(cid)
        if not s:
            continue
        if c.get("dimension") != s["dimension"]:
            E(f"[R-CHECKS] {cid}: dimension {c.get('dimension')} but spec says {s['dimension']}")
        if c.get("family") != s["family"]:
            W(f"[R-CHECKS] {cid}: family {c.get('family')} but spec says {s['family']}")
        st = c.get("status")
        if st == "not_run":
            (W if draft else E)(f"[R-STATUS] {cid} has not been run")
            continue
        if not (c.get("result") or "").strip():
            E(f"[R-STATUS] {cid}: status {st} needs a result sentence")
        if st in ("pass", "partial", "fail") and not c.get("evidence_ids"):
            E(f"[R-EVID-1] {cid}: a {st} needs at least one evidence record")
        if st == "could_not_check" and c.get("confidence") == "high":
            W(f"[R-CONF] {cid}: could_not_check with high confidence")
        if st == "pass" and c.get("confidence") == "low":
            W(f"[R-CONF] {cid}: a pass resting on low confidence evidence should be reviewed")
        for i in c.get("evidence_ids", []):
            if i not in ev_ids:
                E(f"[R-REF] {cid} cites missing evidence {i}")
        for i in c.get("portal_ids", []) or []:
            if i not in por_ids:
                E(f"[R-REF] {cid} cites missing portal {i}")
        if "H" in c.get("method", []) and st in ("fail", "partial") and not c.get("needs_review"):
            W(f"[R-REVIEW] {cid}: staff-confirmed check (method H) without needs_review")
        if ak._v(s.get("since", "1.0")) >= ak._v("1.3") and st != "not_applicable":
            # R-EVID-8: kit 1.3 checks must be rerunnable by a reviewer
            cited = [ev_by_id[i] for i in c.get("evidence_ids", []) if i in ev_by_id]
            for e in cited:
                if not isinstance(e.get("rerun"), dict) or not e["rerun"].get("command") or not e["rerun"].get("rule"):
                    (W if draft else E)(f"[R-EVID-8] {cid}: evidence {e['id']} has no rerun block (command and rule)")
            if st in ("pass", "partial", "fail") and not any(e.get("snapshot_path") and e.get("sha256") for e in cited):
                (W if draft else E)(f"[R-EVID-8] {cid}: no cited evidence keeps a stored copy with its sha256")

    for e in p.get("evidence", []):
        if e.get("retrieved_via") == "cached_copy" and not e.get("cached_copy_date"):
            W(f"[R-EVID-4] {e['id']}: stored copy without cached_copy_date")
        if e.get("quote") and len(e["quote"]) > 700:
            W(f"[R-EVID-2] {e['id']}: quote longer than 700 characters; quote the passage that matters")
        if not e.get("url") and e.get("type") != "measurement":
            W(f"[R-EVID-1] {e['id']}: no url")
        if e.get("url") and re.search(r"[?&](token|session|sid|code|key)=", e["url"], re.I):
            E(f"[R-SAFE] {e['id']}: url carries a token, session or key; remove it")

    for por in p.get("estate", []):
        for i in por.get("evidence_ids", []):
            if i not in ev_ids:
                E(f"[R-REF] portal {por['id']} cites missing evidence {i}")
        if por.get("url", "").startswith("http://") and por.get("https") is not False:
            W(f"[R-ESTATE] {por['id']}: url is http but https is not false")

    # findings
    used_checks = set()
    for f in p.get("findings", []):
        fid = f["id"]
        for i in f.get("evidence_ids", []):
            if i not in ev_ids:
                E(f"[R-REF] {fid} cites missing evidence {i}")
        for i in f.get("check_ids", []):
            if i not in ck:
                E(f"[R-REF] {fid} cites missing check {i}")
            used_checks.add(i)
        if f["offer"]["component"] not in offers:
            E(f"[R-OFFER] {fid}: offer component {f['offer']['component']} is not in spec/offers.json")
        if not f["recommendation"].get("action", "").strip():
            E(f"[R-FIND-1] {fid}: no recommendation")
        if f["kind"] == "strength" and f["severity"] != "none":
            E(f"[R-SEV] {fid}: a strength has severity none")
        if f["kind"] != "strength" and f["severity"] == "none":
            E(f"[R-SEV] {fid}: a {f['kind']} needs a severity")
        if f["confidence"] == "low" and f["kind"] != "strength":
            W(f"[R-FIND-3] {fid}: low-confidence finding; it cannot drive a recommendation alone and needs staff review")
        if f["kind"] == "gap":
            cnc = [i for i in f.get("check_ids", []) if ck.get(i, {}).get("status") == "could_not_check"]
            if cnc and len(cnc) == len(f.get("check_ids", [])):
                E(f"[R-EVID-5] {fid}: a gap that rests only on checks that could not run ({cnc}); report could-not-check, never missing")
        if f["dimension"] not in dims:
            E(f"[R-REF] {fid}: unknown dimension {f['dimension']}")
        if len(f.get("title", "")) > 120:
            W(f"[R-STYLE] {fid}: title over 120 characters")
        if not draft and p["audit"].get("review_status") == "approved" and f.get("review", {}).get("status") == "pending":
            E(f"[R-REVIEW] {fid}: report marked approved but this finding is still pending review")

    order = [(KIND_ORDER.index(f["kind"]) if f["kind"] in KIND_ORDER else 9,
              SEV_ORDER.index(f["severity"]) if f["severity"] in SEV_ORDER else 9,
              f["dimension"]) for f in p.get("findings", [])]
    if order != sorted(order):
        W("[R-ORDER] findings are not ordered by kind (strength, gap, risk, inconsistency), then severity, then dimension")
    if [f["id"] for f in p.get("findings", [])] != [f"F{i + 1}" for i in range(len(p.get("findings", [])))]:
        W("[R-ID] finding ids are not F1..Fn in list order")

    unv_text = " ".join((u.get("item", "") + " " + u.get("reason", "")) for u in p.get("unverified", []))
    for cid, c in ck.items():
        if c.get("status") == "fail" and cid not in used_checks:
            W(f"[R-FIND-2] {cid} failed but no finding cites it")
        if c.get("status") == "could_not_check" and cid not in unv_text and c.get("name", "~~") not in unv_text:
            W(f"[R-UNV] {cid} could not be checked; list it under unverified with a next step")
    for dim in dims:
        if dims[dim]["pillar"] == "II":
            bad = [c for c in ck.values() if c.get("dimension") == dim and c.get("status") in ("fail", "partial")]
            if bad and not any(f["dimension"] == dim for f in p.get("findings", [])):
                W(f"[R-FIND-2] dimension {dim} has failed or partial checks but no finding")

    # questions
    for q in p.get("mission_questions", []):
        for r in q.get("related_ids", []):
            if r not in f_ids and r not in ck:
                E(f"[R-REF] {q['id']} relates to unknown id {r}")
    nq = len(p.get("mission_questions", []))
    if not draft and not 4 <= nq <= 12:
        W(f"[R-QUEST] {nq} mission questions; aim for 4 to 12")

    # derived numbers must agree with the checks
    have = {s["dimension"]: s for s in p.get("dimension_summaries", [])}
    for dim in dims:
        s = have.get(dim)
        if not s:
            E(f"[R-DERIVED] no dimension summary for {dim} (run tools/derive.py)")
            continue
        want = {k: sum(1 for c in ck.values() if c.get("dimension") == dim and c.get("status") == k) for k in ak.STATUS_COUNTED}
        got = {k: s.get("counts", {}).get(k) for k in ak.STATUS_COUNTED}
        if want != got:
            E(f"[R-DERIVED] dimension {dim}: counts {got} but checks give {want} (run tools/derive.py)")
        if "TODO" in s.get("headline", "") or not s.get("headline"):
            (W if draft else E)(f"[R-TEXT] dimension {dim} needs a headline")
        if s.get("level") and p["audit"].get("mode") == "findings_only":
            E(f"[R-MODE] dimension {dim} has a level but the audit mode is findings_only")
    cov = p.get("coverage", {})
    if cov.get("portals_found") is not None and cov["portals_found"] != len(p.get("estate", [])):
        E("[R-DERIVED] coverage.portals_found does not match the estate (run tools/derive.py)")
    if cov.get("checks_could_not_check") is not None and cov["checks_could_not_check"] != sum(1 for c in ck.values() if c.get("status") == "could_not_check"):
        E("[R-DERIVED] coverage.checks_could_not_check does not match the checks (run tools/derive.py)")

    # external scores
    try:
        year = int(p["audit"]["id"].split("-")[1][:4])
    except Exception:
        year = None
    for s in p.get("external_scores", []):
        for i in s.get("evidence_ids", []):
            if i not in ev_ids:
                E(f"[R-REF] score {s['source']} cites missing evidence {i}")
        if year and isinstance(s.get("year"), int) and (year - s["year"] > 2) != bool(s.get("stale")):
            E(f"[R-SCORE] {s['source']} {s['year']}: stale should be {year - s['year'] > 2} (scores over two years old are stale)")
        if s.get("provenance") != "not_retrieved" and s.get("value") is None:
            E(f"[R-SCORE] {s['source']}: a value is needed unless provenance is not_retrieved")
        if s.get("provenance") != "not_retrieved" and not s.get("evidence_ids"):
            E(f"[R-SCORE] {s['source']}: a retrieved score needs evidence")
    srcs = {s["source"] for s in p.get("external_scores", [])}
    for need in ("spi", "odin"):
        if need not in srcs:
            (W if draft else E)(f"[R-SCORE] no {need} entry; record it as not_retrieved if it could not be pulled")

    a = p.get("audit", {})
    for k in ("headline", "lede"):
        if "TODO" in (a.get(k) or ""):
            (W if draft else E)(f"[R-TEXT] audit.{k} is still TODO")
    if a.get("review_status") == "approved" and not a.get("operator"):
        E("[R-REVIEW] approved report needs audit.operator (who approved it)")
    if bundle and bundle.get("sha") and bundle["sha"] != ak.profile_sha(profile):
        W("[R-SHA] the bundle's sha does not match its profile (the profile was edited after the build)")
    return errors, warnings


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--draft", action="store_true", help="allow not_run checks, TODO text and empty lists")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    errs, warns = validate(ak.load_json(a.profile), draft=a.draft)
    if a.json:
        print(json.dumps({"errors": errs, "warnings": warns, "ok": not errs}, indent=1, ensure_ascii=False))
    else:
        for e in errs:
            print("ERROR  ", e)
        for w in warns:
            print("warning", w)
        print(f"{len(errs)} error(s), {len(warns)} warning(s)" + (" -- OK" if not errs else ""))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
