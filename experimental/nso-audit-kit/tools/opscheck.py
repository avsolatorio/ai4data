#!/usr/bin/env python3
"""Kit 1.3 operational checks: standards adoption (T1 to T5) and investment (I1 to I3).

Every subcommand prints a JSON result with the measurements and the grade under the check's
status rules. With --merge PROFILE it also stores a copy of each source in the audit's
snapshots folder, adds evidence records that carry a rerun block (R-EVID-8) and sets the check.

    python3 tools/opscheck.py spi-standards --iso3 RWA [--csv FILE] --merge audits/RWA-20270110/profile.json
    python3 tools/opscheck.py t2 --spi 0.5 --nsdp-url URL --nsdp-loads no --evidence E3,E4 --merge PROFILE
    python3 tools/opscheck.py sdmx FILE_OR_URL [...] [--service] [--third-party] --merge PROFILE
    python3 tools/opscheck.py classif --domain prices=FILE --domain labour=FILE [--partial labour] --merge PROFILE
    python3 tools/opscheck.py lifecycle PROFILE [--merge]
    python3 tools/opscheck.py nsds --plan NSDS4 --start 2024-07-01 --end 2029-06-30 --audit-date 2026-12-20 [--funded 1] --merge PROFILE
    python3 tools/opscheck.py wbprojects --iso2 RW --audit-date 2026-12-20 [--json FILE ...] --merge PROFILE
    python3 tools/opscheck.py crs --iso3 RWA [--csv FILE] --merge PROFILE
    python3 tools/opscheck.py verify PROFILE [--markdown]     # a reviewer's offline rerun of the 1.3 checks

Network routes use the standard library and the kit's polite user agent (tools/probe.py). When a
route is refused, save what the browser shows and pass it with --csv or --json: the grade is
computed the same way, and the evidence says how the copy was made (--via headless_browser).

Rules applied are the status_rules of each check in spec/checks.json (kit 1.3); reference tables
are spec/standards.json and spec/platforms.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

SPI_CSV = "https://raw.githubusercontent.com/worldbank/SPI/master/03_output_data/SPI_index.csv"
WB_API = ("https://search.worldbank.org/api/v2/projects?format=json&countrycode_exact={iso2}&rows=100&os={os}"
          "&fl=id,project_name,status,boardapprovaldate,closingdate,totalcommamt&status_exact={status}")
RULE = "spec/checks.json {cid} status_rules (kit 1.3)"
MISSING = {"", "NA", "-99", "NaN", "nan", None}
AGG_DONORS = r"total|all donors|official donors|dac countries|multilaterals?, total|non-dac|private donors"


def std():
    return ak.spec("standards")


# ---------------------------------------------------------------- plumbing

def fetch(url, timeout=60):
    from probe import ctx, UA  # noqa: E402
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx()) as r:
        return r.read(), r.status


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def store(snapdir, name, data):
    """Write bytes to snapshots/name; return (path relative to the audit folder, sha256)."""
    if snapdir is None:
        return None, sha_bytes(data)
    snapdir = Path(snapdir)
    snapdir.mkdir(parents=True, exist_ok=True)
    p = snapdir / name
    p.write_bytes(data)
    return f"snapshots/{name}", sha_bytes(data)


def command_line():
    args = [a for a in sys.argv[1:]]
    out, skip = [], False
    for i, a in enumerate(args):  # drop --merge and --snapshots values: they are local paths
        if skip:
            skip = False
            continue
        if a in ("--merge", "--snapshots"):
            skip = True
            continue
        out.append(a if re.fullmatch(r"[\w./:=,@%+-]+", a) else json.dumps(a))
    return "python3 tools/opscheck.py " + " ".join(out)


def rerun(cid, extracted, how=None):
    return {"command": how or command_line(), "rule": RULE.format(cid=cid), "extracted": extracted}


def open_profile(path):
    return ak.Profile.load(path) if path else None


def snapdir_for(a):
    if getattr(a, "snapshots", None):
        return Path(a.snapshots)
    if getattr(a, "merge", None):
        return Path(a.merge).parent / "snapshots"
    return None


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def _num(x):
    if x in MISSING:
        return None
    try:
        return float(x)
    except ValueError:
        return None


# ---------------------------------------------------------------- T1 and T2 (SPI)

def spi_extract(text, iso3, years=3):
    rows = [r for r in csv.DictReader(io.StringIO(text)) if r.get("iso3c") == iso3]
    if not rows:
        return None
    rows.sort(key=lambda r: int(float(r["date"])))
    S = std()
    codes = list(S["spi_items"])
    usable = [r for r in rows if any(_num(r.get(c)) is not None for c in codes)]
    if not usable:
        return None
    last = usable[-1]
    year = int(float(last["date"]))
    items = {}
    for c in codes:
        hist = {int(float(r["date"])): _num(r.get(c)) for r in usable[-years:]}
        items[c] = {"label": S["spi_items"][c]["label"], "value": _num(last.get(c)), "history": hist}
    other = {c: {"label": S["spi_other"][c]["label"], "value": _num(last.get(c)),
                 "history": {int(float(r["date"])): _num(r.get(c)) for r in rows[-years:]}}
             for c in S["spi_other"] if c in last}
    vals = [v["value"] for v in items.values()]
    m = {"spi_year": year, "items": items, "count_full": sum(v == 1 for v in vals),
         "count_half": sum(v is not None and 0 < v < 1 for v in vals), "count_zero": sum(v == 0 for v in vals),
         "count_missing": sum(v is None for v in vals), "other": other}
    return m


def grade_t1(m):
    if m is None or m["count_missing"] == 10:
        return "could_not_check"
    if m["count_zero"] >= 4:
        return "fail"
    if m["count_full"] >= 8 and m["count_zero"] == 0:
        return "pass"
    return "partial"


def t1_result(m, g):
    if g == "could_not_check":
        return "The SPI file had no standards values for this country."
    low = [f"{v['label']} ({v['value']:g})" for v in m["items"].values() if v["value"] is not None and v["value"] < 1]
    return (f"SPI {m['spi_year']}: {m['count_full']} of 10 standards items score 1, {m['count_half']} score 0.5 and "
            f"{m['count_zero']} score 0" + (f"; below 1: {', '.join(low)}." if low else "."))


def cmd_spi_standards(a):
    via = a.via or "bulk_file"
    if a.csv:
        raw = Path(a.csv).read_bytes()
        url = a.url or SPI_CSV
    else:
        try:
            raw, _ = fetch(SPI_CSV)
            url = SPI_CSV
        except Exception as e:  # noqa: BLE001
            out = {"check": "T1", "grade": "could_not_check", "error": f"{type(e).__name__}: {e}", "url": SPI_CSV}
            emit(out)
            if a.merge:
                P = open_profile(a.merge)
                eid = P.add_evidence("measurement", "SPI file (standards and methods)", SPI_CSV, "bulk_file",
                                     measurement={"error": out["error"]}, note="tools/opscheck.py spi-standards")
                P.data["evidence"][-1]["rerun"] = rerun("T1", {"error": out["error"]})
                P.set_check("T1", "could_not_check", "The SPI file could not be read.", "low", [eid])
                P.save()
            return 0
    m = spi_extract(raw.decode("utf-8-sig", "replace"), a.iso3.upper(), a.years)
    g = grade_t1(m)
    out = {"check": "T1", "grade": g, "measurement": m, "sha256": sha_bytes(raw), "url": url}
    if m:
        d21 = m["other"].get("SPI.D2.1.GDDS", {}).get("value")
        out["t2_spi"] = {"SPI.D2.1.GDDS": d21, "standard": {1.0: "SDDS or SDDS Plus", 0.5: "e-GDDS", 0.0: "none"}.get(d21)}
        out["i1_spi"] = {"SPI.D5.5.DIFI": m["other"].get("SPI.D5.5.DIFI", {}).get("value")}
    emit(out)
    if a.merge:
        P = open_profile(a.merge)
        path, sha = store(snapdir_for(a), "spi_index.csv", raw)
        ext = {"spi_year": m["spi_year"] if m else None,
               "items": {k: v["value"] for k, v in (m or {}).get("items", {}).items()},
               "other": {k: v["value"] for k, v in (m or {}).get("other", {}).items()}}
        eid = P.add_evidence("score", f"SPI standards and methods (dimension 5.2), {a.iso3.upper()}", url, via,
                             measurement=ext, note="tools/opscheck.py spi-standards; SPI scores the national system with a lag of about a year",
                             snapshot_path=path, sha256=sha)
        P.data["evidence"][-1]["rerun"] = rerun("T1", ext)
        if g != "could_not_check":
            conf = "medium" if (P.date[:4].isdigit() and int(P.date[:4]) - m["spi_year"] <= 2) else "low"
            P.set_check("T1", g, t1_result(m, g), conf, [eid],
                        measurements={k: m[k] for k in ("spi_year", "count_full", "count_half", "count_zero", "count_missing")}
                        | {"items": ext["items"]})
        else:
            P.set_check("T1", g, t1_result(m, g) if m else "No SPI row for this country.", "low", [eid])
        P.save()
        print(f"evidence {eid} (also cite it for T2 and I1)", file=sys.stderr)
    return 0


def grade_t2(spi, nsdp_loads, nsdp_current):
    if spi is None:
        return "could_not_check"
    if spi == 0:
        return "fail"
    if spi >= 1 and nsdp_loads and nsdp_current:
        return "pass"
    return "partial"


def _yn(v):
    return None if v is None else str(v).lower() in ("1", "yes", "true", "y")


def cmd_t2(a):
    loads, current = _yn(a.nsdp_loads), _yn(a.nsdp_current)
    spi = None if a.spi in (None, "") else float(a.spi)
    g = grade_t2(spi, loads, current)
    std_name = {1.0: "SDDS or SDDS Plus", 0.5: "e-GDDS", 0.0: "none"}.get(spi)
    m = {"standard": std_name, "spi_d2_1": spi, "nsdp_url": a.nsdp_url, "nsdp_loads": loads,
         "nsdp_current": current, "nsdp_sdmx": _yn(a.nsdp_sdmx), "sdds_plan": a.sdds_plan}
    emit({"check": "T2", "grade": g, "measurement": m})
    if a.merge:
        P = open_profile(a.merge)
        ev = [e.strip() for e in (a.evidence or "").split(",") if e.strip()]
        res = {"pass": f"{std_name} subscriber and the NSDP loads with current data.",
               "partial": f"Takes part in {std_name}" + ("" if loads else "; the NSDP did not load") +
                          (f"; the strategy plans: {a.sdds_plan}" if a.sdds_plan else "") + ".",
               "fail": "No participation in an IMF data standard.",
               "could_not_check": "No source on IMF data standards could be read."}[g]
        P.set_check("T2", g, res, a.confidence, ev, measurements={k: v for k, v in m.items() if v is not None})
        P.save()
    return 0


# ---------------------------------------------------------------- T3 SDMX

def _local(tag):
    return tag.rsplit("}", 1)[-1]


def sdmx_analyse(data):
    """Parse an SDMX-ML structure or data message (2.1 or 3.0). Returns a dict."""
    root = ET.fromstring(data)
    out = {"message": _local(root.tag), "dsds": [], "dataflows": [], "codelists_by_agency": {}, "structure_refs": []}
    for el in root.iter():
        t = _local(el.tag)
        if t == "DataStructure" and el.get("id"):
            dims = [d.get("id") for d in el.iter() if _local(d.tag) == "Dimension" and d.get("id")]
            out["dsds"].append({"id": el.get("id"), "agency": el.get("agencyID"), "version": el.get("version"),
                                "dimensions": dims})
        elif t == "Dataflow" and el.get("id"):
            ref = next((r for r in el.iter() if _local(r.tag) in ("Ref", "Structure")), None)
            out["dataflows"].append({"id": el.get("id"), "agency": el.get("agencyID"), "version": el.get("version"),
                                     "structure": (ref.get("id") if ref is not None and ref.get("id") else (ref.text or "").strip() if ref is not None else None)})
        elif t == "Codelist" and el.get("id"):
            ag = el.get("agencyID") or "?"
            out["codelists_by_agency"][ag] = out["codelists_by_agency"].get(ag, 0) + 1
        elif t in ("Structure", "StructureUsage", "DataStructure") and el.get("structureID"):
            out["structure_refs"].append(el.get("structureID"))
        elif t == "Ref" and el.get("class") in ("DataStructure", "Dataflow") and el.get("id"):
            out["structure_refs"].append(f"{el.get('agencyID')}:{el.get('id')}({el.get('version')})")
    S = std()
    gl = set(S["global_agencies"])
    for d in out["dsds"]:
        d["global_agency"] = d["agency"] in gl
        d["matches_global"] = [g["id"] for g in S["global_dsds"] if set(g["dimensions"]) <= set(d["dimensions"])]
    return out


def grade_t3(analyses, service_live, third_party_only):
    if not analyses:
        return "fail"
    aligned = any(d["global_agency"] or d["matches_global"] for an in analyses for d in an["dsds"])
    if service_live and not third_party_only and aligned:
        return "pass"
    return "partial"


def cmd_sdmx(a):
    analyses, srcs, errors = [], [], []
    for i, src in enumerate(a.sources, 1):
        try:
            if re.match(r"https?://", src):
                raw, _ = fetch(src)
            else:
                raw = Path(src).read_bytes()
            an = sdmx_analyse(raw)
            analyses.append(an)
            srcs.append((src, raw, an))
        except Exception as e:  # noqa: BLE001
            errors.append({"source": src, "error": f"{type(e).__name__}: {e}"})
    g = "could_not_check" if (errors and not analyses and a.refused) else grade_t3(analyses, a.service, a.third_party)
    summary = {"sources": [s for s, _, _ in srcs], "service_live": a.service, "third_party_only": a.third_party,
               "dsds": [{k: d[k] for k in ("id", "agency", "version", "matches_global", "global_agency")} | {"n_dimensions": len(d["dimensions"])}
                        for an in analyses for d in an["dsds"]],
               "dataflows": sum(len(an["dataflows"]) for an in analyses),
               "agencies": sorted({ag for an in analyses for ag in an["codelists_by_agency"]}),
               "codelists_by_agency": {ag: sum(an["codelists_by_agency"].get(ag, 0) for an in analyses)
                                       for ag in sorted({ag for an in analyses for ag in an["codelists_by_agency"]})},
               "global_match": sorted({m for an in analyses for d in an["dsds"] for m in d["matches_global"]}),
               "errors": errors}
    emit({"check": "T3", "grade": g, "measurement": summary, "analyses": analyses})
    if a.merge:
        P = open_profile(a.merge)
        eids = []
        for i, (src, raw, an) in enumerate(srcs, 1):
            name = a.names[i - 1] if a.names and len(a.names) >= i else f"t3-sdmx-{i}.xml"
            path, sha = store(snapdir_for(a), name, raw)
            ext = {"dsds": [{k: d[k] for k in ("id", "agency", "version", "matches_global")} | {"dimensions": d["dimensions"]} for d in an["dsds"]],
                   "codelists_by_agency": an["codelists_by_agency"], "dataflows": len(an["dataflows"])}
            eids.append(P.add_evidence("file", f"SDMX structure analysis: {Path(src).name if not src.startswith('http') else src}",
                                       a.url[i - 1] if a.url and len(a.url) >= i else (src if src.startswith("http") else None),
                                       a.via, measurement=ext, note="tools/opscheck.py sdmx", snapshot_path=path, sha256=sha))
            P.data["evidence"][-1]["rerun"] = rerun("T3", ext)
        for err in errors:
            eids.append(P.add_evidence("measurement", f"SDMX source not read: {err['source']}", err["source"] if err["source"].startswith("http") else None,
                                       "live", measurement=err, note="tools/opscheck.py sdmx"))
            P.data["evidence"][-1]["rerun"] = rerun("T3", err)
        eids += [e.strip() for e in (a.evidence or "").split(",") if e.strip()]
        where = "a live service run by the office" if (a.service and not a.third_party) else ("a partner's platform" if a.third_party else "files only, no service")
        res = {"pass": f"SDMX from {where}; DSD aligned with {', '.join(summary['global_match']) or 'a global agency'}.",
               "partial": f"SDMX found as {where}" + (f"; the DSD matches the global {', '.join(summary['global_match'])} DSD" if summary["global_match"] else "") + ".",
               "fail": "No SDMX publication was found on the known paths, the NSDP or the SDG platform.",
               "could_not_check": "SDMX hosts refused every allowed route."}[g]
        P.set_check("T3", g, a.result or res, a.confidence, eids,
                    measurements={k: summary[k] for k in ("service_live", "third_party_only", "global_match", "agencies", "dataflows")}
                    | {"dsds": [d["agency"] + ":" + d["id"] + "(" + str(d["version"]) + ")" for d in summary["dsds"]]})
        P.save()
    return 0


# ---------------------------------------------------------------- T4 classification versions

def classif_scan(text):
    S = std()
    found = {}
    for c in S["classifications"]:
        hits = []
        for v in c["versions"]:
            m = re.search(v["pattern"], text, flags=re.I)
            if m:
                s = max(0, m.start() - 40)
                hits.append({"version": v["label"], "status": v["status"], "context": re.sub(r"\s+", " ", text[s:m.end() + 40])})
        if hits:
            found[c["id"]] = hits
        elif re.search(c["unversioned"], text, flags=re.I):
            m = re.search(c["unversioned"], text, flags=re.I)
            s = max(0, m.start() - 40)
            found[c["id"]] = [{"version": None, "status": "unversioned", "context": re.sub(r"\s+", " ", text[s:m.end() + 40])}]
    return found


def grade_t4(domains):
    if not domains:
        return "could_not_check"
    any_named = {d: bool(v["found"]) for d, v in domains.items()}
    if not any(any_named.values()):
        return "fail"
    statuses = [h["status"] for v in domains.values() for hits in v["found"].values() for h in hits]
    if "superseded" in statuses or "unversioned" in statuses or not all(any_named.values()):
        return "partial"
    return "pass"


def cmd_classif(a):
    S = std()
    domains, files = {}, []
    for spec_ in a.domain:
        dom, _, path = spec_.partition("=")
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8", "replace")
        f = classif_scan(text)
        d = domains.setdefault(dom, {"found": {}, "files": [], "expected": S["domain_expect"].get(dom, [])})
        for k, v in f.items():
            d["found"].setdefault(k, []).extend(v)
        d["files"].append(path)
        files.append((dom, path, raw, f))
    for d in domains.values():
        d["missing_expected"] = [c for c in d["expected"] if c not in d["found"]]
    g = grade_t4(domains)
    sup = sorted({f"{k} {h['version']}" for d in domains.values() for k, hs in d["found"].items() for h in hs if h["status"] == "superseded"})
    unv = sorted({k for d in domains.values() for k, hs in d["found"].items() for h in hs if h["status"] == "unversioned"})
    m = {"domains": {k: {"named": {c: sorted({h["version"] or "no version" for h in hs}) for c, hs in v["found"].items()},
                         "missing_expected": v["missing_expected"]} for k, v in domains.items()},
         "superseded": sup, "unversioned": unv, "read_in_part": a.partial or []}
    emit({"check": "T4", "grade": g, "measurement": m, "detail": domains})
    if a.merge:
        P = open_profile(a.merge)
        eids = []
        urls = dict(u.split("=", 1) for u in (a.url or []))
        for i, (dom, path, raw, f) in enumerate(files, 1):
            name = Path(path).name if Path(path).parent.name == "snapshots" else f"t4-{dom}-{i}{Path(path).suffix or '.txt'}"
            sp, sha = store(snapdir_for(a), name, raw) if Path(path).parent.resolve() != snapdir_for(a).resolve() else (f"snapshots/{Path(path).name}", sha_bytes(raw))
            ext = {"domain": dom, "matches": {k: [{"version": h["version"], "status": h["status"], "context": h["context"]} for h in v] for k, v in f.items()},
                   "read_in_part": dom in (a.partial or [])}
            eids.append(P.add_evidence("document", f"Classification scan, {dom}: {Path(path).name}", urls.get(dom), a.via,
                                       measurement=ext, note="tools/opscheck.py classif" + ("; source read in part" if dom in (a.partial or []) else ""),
                                       snapshot_path=sp, sha256=sha))
            P.data["evidence"][-1]["rerun"] = rerun("T4", ext)
        eids += [e.strip() for e in (a.evidence or "").split(",") if e.strip()]
        named = "; ".join(f"{k}: {', '.join(f'{c} {vv}' for c, v in d['named'].items() for vv in v) or 'none named'}" for k, d in m["domains"].items())
        P.set_check("T4", g, a.result or f"{named}.", a.confidence, eids, needs_review=a.review,
                    measurements={k: m[k] for k in ("superseded", "unversioned", "read_in_part")} | {"domains": m["domains"]})
        P.save()
    return 0


# ---------------------------------------------------------------- T5 lifecycle

def lifecycle(profile):
    T = ak.spec("platforms")
    roles = set(T["data_roles"])
    rows = []
    for p in profile.get("estate", []):
        if p["role"] not in roles:
            continue
        name = " ".join(x for x in ((p.get("platform") or {}).get("name"), (p.get("platform") or {}).get("version")) if x)
        hit = next((r for r in T["platforms"] if name and re.search(r["match"], name, flags=re.I)), None)
        rows.append({"portal": p["id"], "role": p["role"], "platform": name or None,
                     "status": hit["status"] if hit else "unknown", "basis": hit["basis"] if hit else "not in spec/platforms.json",
                     "portal_status": p["status"], "replacement_hint": (hit or {}).get("replacement")})
    for r in rows:
        if r["status"] == "end_of_life":
            reps = [x["portal"] for x in rows if x is not r and x["role"] == r["role"] and x["status"] == "supported"
                    and x["portal_status"] in ("ok", "partial")]
            r["live_replacement"] = reps
    return rows


def grade_t5(rows):
    known = [r for r in rows if r["status"] != "unknown"]
    if not known:
        return "could_not_check"
    eol = [r for r in rows if r["status"] == "end_of_life"]
    if not eol:
        return "pass"
    if all(r.get("live_replacement") for r in eol):
        return "partial"
    return "fail"


def cmd_lifecycle(a):
    P = ak.Profile.load(a.profile)
    rows = lifecycle(P.data)
    g = grade_t5(rows)
    m = {"supported": [f"{r['portal']} {r['platform']}" for r in rows if r["status"] == "supported"],
         "end_of_life": [f"{r['portal']} {r['platform']}" for r in rows if r["status"] == "end_of_life"],
         "unknown": [f"{r['portal']} {r['platform'] or '(no fingerprint)'}" for r in rows if r["status"] == "unknown"],
         "replacements": {r["portal"]: r.get("live_replacement", []) for r in rows if r["status"] == "end_of_life"}}
    emit({"check": "T5", "grade": g, "measurement": m, "rows": rows})
    if a.merge:
        table = ak.KIT / "spec" / "platforms.json"
        raw = json.dumps({"estate_rows": rows}, ensure_ascii=False, sort_keys=True, indent=1).encode()
        sp, sha = store(Path(a.profile).parent / "snapshots", "t5-lifecycle.json", raw)
        ext = {"rows": rows, "platforms_table_sha256": ak.file_sha(table)}
        eid = P.add_evidence("measurement", "Platform lifecycle against spec/platforms.json", None, "manual",
                             measurement=ext, note="tools/opscheck.py lifecycle; from the estate and its fingerprints",
                             snapshot_path=sp, sha256=sha)
        P.data["evidence"][-1]["rerun"] = rerun("T5", {"grade_inputs": m}, how=f"python3 tools/opscheck.py lifecycle {Path(a.profile).name}")
        cites = sorted({e for r in rows for p in P.data["estate"] if p["id"] == r["portal"] for e in p.get("evidence_ids", [])},
                       key=lambda x: int(x[1:]))
        res = {"pass": "No data platform in the estate is at end of life.",
               "partial": f"End of life: {', '.join(m['end_of_life'])}; a supported replacement with the same role is live.",
               "fail": f"End of life with no live, non-empty replacement: {', '.join(r['portal'] + ' ' + str(r['platform']) for r in rows if r['status'] == 'end_of_life' and not r.get('live_replacement'))}.",
               "could_not_check": "No data platform in the estate could be identified."}[g]
        P.set_check("T5", g, a.result or res, "medium" if g != "could_not_check" else "low", [eid] + cites,
                    portal_ids=[r["portal"] for r in rows], measurements=m)
        P.save()
    return 0


# ---------------------------------------------------------------- I1 NSDS cycle

def _d(s):
    return dt.date.fromisoformat(s)


def months_between(a, b):
    """Whole months from date a to date b (floor); negative when b is before a."""
    m = (b.year - a.year) * 12 + (b.month - a.month)
    if b.day < a.day:
        m -= 1
    return m


def add_months(d, n):
    y, m = divmod(d.month - 1 + n, 12)
    y += d.year
    m += 1
    import calendar
    return dt.date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def nsds_measure(start, end, audit, funded=None, midterm=None):
    s, e, t = _d(start), _d(end), _d(audit)
    in_force = s <= t <= e
    left = months_between(t, e) if in_force else (0 if t > e else None)
    mid = _d(midterm) if midterm else s + (e - s) / 2
    window = add_months(e, -18)
    return {"start": start, "end": end, "in_force": in_force, "months_left": left,
            "midterm_point": mid.isoformat(), "midterm_quoted": bool(midterm),
            "months_to_midterm": months_between(t, mid), "next_design_window": window.isoformat(),
            "months_to_design_window": months_between(t, window), "funded": funded}


def grade_i1(m):
    if not m["in_force"]:
        return "fail"
    if m["months_left"] > 24 and m["funded"] is True:
        return "pass"
    return "partial"


def cmd_nsds(a):
    funded = None if a.funded is None else a.funded in ("1", "yes", "true")
    m = nsds_measure(a.start, a.end, a.audit_date, funded, a.midterm)
    m["plan"] = a.plan
    g = grade_i1(m)
    emit({"check": "I1", "grade": g, "measurement": m})
    if a.merge:
        P = open_profile(a.merge)
        raw = json.dumps(m, sort_keys=True, indent=1).encode()
        sp, sha = store(snapdir_for(a), "i1-nsds-dates.json", raw)
        eid = P.add_evidence("measurement", f"{a.plan} cycle: dates computed from the quoted period", a.url, "manual",
                             measurement=m, note="tools/opscheck.py nsds; the period comes from the quoted plan (cite that evidence too)",
                             snapshot_path=sp, sha256=sha)
        P.data["evidence"][-1]["rerun"] = rerun("I1", m)
        ev = [eid] + [e.strip() for e in (a.evidence or "").split(",") if e.strip()]
        res = (f"{a.plan} runs {a.start} to {a.end}; {m['months_left']} months left on {a.audit_date}; "
               f"mid-term point {m['midterm_point']}{' (quoted)' if a.midterm else ' (halfway; no date published)'}; "
               f"design of the next plan from {m['next_design_window']}"
               + ("; a published source shows it funded." if funded else "; no source shows it fully funded." if funded is False else "; funding not shown."))
        if not m["in_force"]:
            res = f"No plan in force on {a.audit_date}; the last one ended {a.end}."
        P.set_check("I1", g, a.result or res, a.confidence, ev, needs_review=True,
                    measurements={k: m[k] for k in ("plan", "start", "end", "months_left", "midterm_point", "next_design_window", "funded")})
        P.save()
    return 0


# ---------------------------------------------------------------- I2 World Bank projects

def _date_any(s):
    if not s:
        return None
    for f in ("%m/%d/%Y %I:%M:%S %p", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, f).date()
        except ValueError:
            pass
    return None


def wb_projects_from(obj):
    pj = obj.get("projects", obj)
    items = list(pj.values()) if isinstance(pj, dict) else list(pj)
    abstracts = obj.get("abstract_phrases", {}) if isinstance(obj, dict) else {}
    out = []
    for p in items:
        ab = p.get("project_abstract")
        ab = ab.get("cdata!") if isinstance(ab, dict) else (ab or "")
        ab = (ab or "") + " " + abstracts.get(p.get("id"), "")
        pdo = p.get("pdo") or ""
        out.append({"id": p.get("id"), "name": p.get("project_name"), "status": p.get("status"),
                    "closing": p.get("closingdate"), "commitment": p.get("totalcommamt"),
                    "text": " ".join(x for x in (p.get("project_name") or "", pdo, ab) if x).strip(),
                    "has_text": bool(pdo.strip() or ab.strip())})
    return out


# ---- stage 2 of the project screen: similarity to fixed seed descriptions (kit 1.3)
# Lexical backend: stdlib TF-IDF cosine over the country's own projects plus the seeds.
# Deterministic for the same saved inputs, needs no model or network, costs nothing.
# A neural backend can be swapped in with --vectors (precomputed embeddings saved with the
# audit, model named in the file), so a reviewer still reruns the cosine offline.

_STOP = set("""a an and are as at be by for from has have in into is it its of on or that the this to with will
which their under project projects program programme objective objectives development component components
subcomponent subcomponents support improve increase strengthen rwanda republic government national""".split())


def _tokens(t):
    w = re.findall(r"[a-z][a-z&]+", (t or "").lower())
    return [x[:-1] if x.endswith("s") and len(x) > 4 else x for x in w if x not in _STOP and len(x) > 2]


def tfidf_scores(texts, seeds):
    """Cosine of each text against each seed; IDF from texts+seeds (stable for the same inputs)."""
    docs = [_tokens(t) for t in texts] + [_tokens(t) for t in seeds]
    n = len(docs)
    df = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}

    def vec(d):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        v = {w: (1 + math.log(c)) * idf[w] for w, c in tf.items()}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / nrm for w, x in v.items()}
    tv = [vec(d) for d in docs[:len(texts)]]
    sv = [vec(d) for d in docs[len(texts):]]
    return [[round(sum(x * s.get(w, 0.0) for w, x in t.items()), 4) for s in sv] for t in tv]


def vector_scores(vectors, ids, seed_keys):
    """Cosine from precomputed embeddings: {"model":..., "items": {id: [..]}, "seeds": {key: [..]}}."""
    def cos(a, b):
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return round(sum(x * y for x, y in zip(a, b)) / (na * nb), 4)
    return [[cos(vectors["items"][i], vectors["seeds"][k]) if i in vectors["items"] else 0.0 for k in seed_keys] for i in ids]


def screen_projects(projects, vectors=None):
    sc = std()["wb_screen"]
    seeds = [(k, grp, txt) for grp in ("statistics", "data_component") for k, txt in sc["seeds"][grp].items()]
    if vectors:
        rows = vector_scores(vectors, [p["id"] for p in projects], [k for k, _, _ in seeds])
        backend = {"backend": "vectors", "model": vectors.get("model"), "threshold": sc["thresholds"].get("vectors", {}).get(vectors.get("model"))}
    else:
        rows = tfidf_scores([p["text"] for p in projects], [t for _, _, t in seeds])
        backend = {"backend": "tfidf-stdlib", "threshold": sc["thresholds"]["tfidf-stdlib"]}
    thr = backend["threshold"]
    for p, r in zip(projects, rows):
        best = max(range(len(seeds)), key=lambda i: r[i])
        p["screen"] = {"score": r[best], "nearest_seed": seeds[best][0], "group": seeds[best][1]}
        p["candidate"] = bool(thr is not None and r[best] >= thr) or bool(p.get("statistics") or p.get("data_component"))
    return backend


def load_verdicts(path):
    """Stage 3 records: one per project document read. Cached by the document's sha256."""
    if not path or not Path(path).exists():
        return {}
    obj = json.loads(Path(path).read_text())
    out = {}
    for v in obj.get("verdicts", []):
        out.setdefault(v["id"], []).append(v)
    return out


def apply_verdicts(projects, verdicts):
    """A reviewed or model-read verdict overrides the pattern label for that project."""
    for p in projects:
        vs = verdicts.get(p["id"])
        if not vs:
            p["verdict"] = None
            continue
        rank = {"statistics": 2, "data_component": 1, "none": 0}
        v = max(vs, key=lambda x: rank.get(x["verdict"], 0))
        p["verdict"] = v["verdict"]
        p["verdict_source"] = {"doc": v.get("doc_url"), "doc_sha256": v.get("doc_sha256"), "reader": v.get("reader"),
                               "reviewed_by": v.get("reviewed_by"), "passage": v.get("passage")}
        p["statistics"] = ["document: " + v["verdict"]] if v["verdict"] == "statistics" else []
        p["data_component"] = ["document: " + v["verdict"]] if v["verdict"] == "data_component" else []
    return projects


def check_passages(verdicts, snapdir):
    """Reviewer check: each quoted passage must appear in the stored document text."""
    bad = []
    for vs in verdicts.values():
        for v in vs:
            sp = v.get("doc_snapshot")
            if not sp or not v.get("passage"):
                continue
            fp = Path(snapdir).parent / sp
            if not fp.exists():
                bad.append({"id": v["id"], "problem": "document copy missing"})
                continue
            norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
            if norm(v["passage"]) not in norm(fp.read_text(errors="replace")):
                bad.append({"id": v["id"], "problem": "passage not found in stored document"})
            elif v.get("doc_sha256") and sha_bytes(fp.read_bytes()) != v["doc_sha256"]:
                bad.append({"id": v["id"], "problem": "document copy changed"})
    return bad


def calibrate(projects, labels, thresholds):
    """Recall and precision of the screen at each cutoff against labelled projects (id -> 0/1)."""
    lab = [p for p in projects if p["id"] in labels]
    pos = sum(labels[p["id"]] for p in lab)
    out = []
    for t in thresholds:
        sel = [p for p in lab if p["screen"]["score"] >= t or p.get("statistics") or p.get("data_component")]
        tp = sum(labels[p["id"]] for p in sel)
        out.append({"threshold": t, "selected": len(sel), "share_selected": round(len(sel) / len(lab), 3) if lab else None,
                    "recall": round(tp / pos, 3) if pos else None, "precision": round(tp / len(sel), 3) if sel else None})
    return {"labelled": len(lab), "positives": pos, "rows": out}


def wb_classify(projects):
    pats = std()["wb_patterns"]
    for p in projects:
        t = p["text"]
        p["statistics"] = [x for x in pats["statistics"] if re.search(x, t, flags=re.I)]
        p["data_component"] = [x for x in pats["data_component"] if re.search(x, t, flags=re.I)]
    return projects


def grade_i2(projects, audit_date):
    t = _d(audit_date)
    stat_active = [p for p in projects if p["statistics"] and (p["status"] or "").lower() == "active"]
    stat_pipe = [p for p in projects if p["statistics"] and (p["status"] or "").lower() == "pipeline"]
    data_comp = [p for p in projects if p["data_component"] and not p["statistics"]
                 and (p["status"] or "").lower() in ("active", "pipeline")]
    far = [p for p in stat_active if (_date_any(p["closing"]) or dt.date.max) > add_months(t, 18)]
    if far:
        return "pass"
    if stat_active or stat_pipe or data_comp:
        return "partial"
    return "fail"


def i2_pipeline(projects, verdicts=None, vectors=None):
    """Stages 1 to 3 on already-read projects: patterns, similarity screen, document verdicts."""
    wb_classify(projects)
    backend = screen_projects(projects, vectors)
    apply_verdicts(projects, verdicts or {})
    return backend


def screen_record(projects, backend, iso2):
    sc = std()["wb_screen"]
    rows = [{"id": p["id"], "name": p["name"], "status": p["status"], "has_text": p["has_text"],
             "score": p["screen"]["score"], "nearest_seed": p["screen"]["nearest_seed"],
             "patterns": (p.get("statistics") or []) + (p.get("data_component") or []) if not p.get("verdict") else [],
             "candidate": p["candidate"], "verdict": p.get("verdict")} for p in projects]
    to_read = [{"id": r["id"], "why": ("no text in the API" if not r["has_text"] else "above threshold or pattern"),
                "documents_api": sc["documents_api"].format(pid=r["id"])}
               for r in rows if (r["candidate"] or not r["has_text"]) and r["verdict"] is None]
    return {"backend": backend, "seeds_set_on": std().get("set_on"), "country": iso2,
            "projects": sorted(rows, key=lambda r: -r["score"]),
            "candidates": [r["id"] for r in rows if r["candidate"]],
            "read": [r["id"] for r in rows if r["verdict"] is not None],
            "to_read": to_read}


def cmd_wbprojects(a):
    pages = []
    if a.json:
        for f in a.json:
            pages.append((f, Path(f).read_bytes()))
    else:
        for status in ("Active", "Pipeline"):
            os_ = 0
            while True:
                url = WB_API.format(iso2=a.iso2.upper(), os=os_, status=status)
                try:
                    raw, _ = fetch(url)
                except Exception as e:  # noqa: BLE001
                    emit({"check": "I2", "grade": "could_not_check", "error": f"{type(e).__name__}: {e}", "url": url})
                    if a.merge:
                        P = open_profile(a.merge)
                        eid = P.add_evidence("measurement", "World Bank projects API", url, "api",
                                             measurement={"error": f"{type(e).__name__}: {e}"}, note="tools/opscheck.py wbprojects")
                        P.data["evidence"][-1]["rerun"] = rerun("I2", {"error": str(e)})
                        P.set_check("I2", "could_not_check", "The World Bank projects API could not be read.", "low", [eid])
                        P.save()
                    return 0
                pages.append((url, raw))
                obj = json.loads(raw)
                total = int(obj.get("total", 0))
                os_ += 100
                if os_ >= total:
                    break
    projects = []
    for _, raw in pages:
        projects += wb_projects_from(json.loads(raw))
    seen, uniq = set(), []
    for p in projects:
        if p["id"] not in seen:
            seen.add(p["id"])
            uniq.append(p)
    verdicts = load_verdicts(a.verdicts)
    vectors = json.loads(Path(a.vectors).read_text()) if a.vectors else None
    backend = i2_pipeline(uniq, verdicts, vectors)
    g = grade_i2(uniq, a.audit_date)
    scr = screen_record(uniq, backend, a.iso2.upper())
    stat = [{k: p[k] for k in ("id", "name", "status", "closing", "commitment", "statistics")} for p in uniq if p["statistics"]]
    comp = [{k: p[k] for k in ("id", "name", "status", "closing", "commitment", "data_component")} for p in uniq if p["data_component"] and not p["statistics"]]
    m = {"active_total": sum((p["status"] or "").lower() == "active" for p in uniq),
         "pipeline_total": sum((p["status"] or "").lower() == "pipeline" for p in uniq),
         "statistics_ops": stat, "data_components": comp,
         "nearest_close": min((_date_any(p["closing"]) for p in uniq if p["statistics"] and (p["status"] or "").lower() == "active" and _date_any(p["closing"])), default=None),
         "last_closed_statistics_op": a.last_closed,
         "screen": {"backend": backend, "candidates": scr["candidates"], "read": scr["read"], "to_read": [t["id"] for t in scr["to_read"]]}}
    emit({"check": "I2", "grade": g, "measurement": m})
    if a.screen_out:
        Path(a.screen_out).write_text(json.dumps(scr, indent=1, ensure_ascii=False))
    if a.merge:
        P = open_profile(a.merge)
        here = snapdir_for(a)
        eids = []

        def keep(src, raw, name):
            if not src.startswith("http") and Path(src).parent.resolve() == here.resolve():
                return f"snapshots/{Path(src).name}", sha_bytes(raw)
            return store(here, name, raw)
        for i, (src, raw) in enumerate(pages, 1):
            name = Path(src).name if not src.startswith("http") else f"i2-wbprojects-{i}.json"
            sp, sha = keep(src, raw, name)
            obj = json.loads(raw)
            q = obj.get("query") or obj.get("queries") or (src if src.startswith("http") else None)
            q = q[0] if isinstance(q, list) else q
            sub = wb_projects_from(obj)
            ext = {"kind": "projects", "total": obj.get("total"), "projects_read": len(sub),
                   "with_text": sum(p["has_text"] for p in sub)}
            eids.append(P.add_evidence("api_response", f"World Bank projects, {a.iso2.upper()}: {name}", q,
                                       a.via if a.json else "api", measurement=ext,
                                       note="tools/opscheck.py wbprojects (stage 1: project text)" + ("; " + obj["transcription_note"] if obj.get("transcription_note") else ""),
                                       snapshot_path=sp, sha256=sha))
            P.data["evidence"][-1]["rerun"] = rerun("I2", ext)
        if a.vectors:
            raw = Path(a.vectors).read_bytes()
            sp, sha = keep(a.vectors, raw, "i2-vectors.json")
            ext = {"kind": "vectors", "model": vectors.get("model")}
            eids.append(P.add_evidence("measurement", f"Embeddings for the project screen ({vectors.get('model')})", None, "api",
                                       measurement=ext, note="tools/opscheck.py wbprojects --vectors", snapshot_path=sp, sha256=sha))
            P.data["evidence"][-1]["rerun"] = rerun("I2", ext)
        if a.verdicts:
            raw = Path(a.verdicts).read_bytes()
            sp, sha = keep(a.verdicts, raw, "i2-verdicts.json")
            vobj = json.loads(raw)
            ext = {"kind": "verdicts", "read": sorted(verdicts), "verdicts": {k: v[0]["verdict"] for k, v in verdicts.items()},
                   "reader": sorted({v.get("reader", "") for vs in verdicts.values() for v in vs}),
                   "reviewed": sum(bool(v.get("reviewed_by")) for vs in verdicts.values() for v in vs)}
            eids.append(P.add_evidence("document", "Project documents read for the screen (stage 3)",
                                       vobj.get("documents_query"), a.via if a.json else "api", measurement=ext,
                                       note="tools/opscheck.py wbprojects --verdicts; quoted passages for staff review",
                                       snapshot_path=sp, sha256=sha))
            P.data["evidence"][-1]["rerun"] = rerun("I2", ext)
        raw = json.dumps(scr, indent=1, ensure_ascii=False).encode()
        sp, sha = store(here, "i2-screen.json", raw)
        ext = {"kind": "screen", "backend": backend, "candidates": scr["candidates"], "read": scr["read"],
               "to_read": [t["id"] for t in scr["to_read"]]}
        eids.append(P.add_evidence("measurement", "Project screen scores (stage 2)", None, "api", measurement=ext,
                                   note="tools/opscheck.py wbprojects; output recomputed by verify", snapshot_path=sp, sha256=sha))
        P.data["evidence"][-1]["rerun"] = rerun("I2", ext)
        eids += [e.strip() for e in (a.evidence or "").split(",") if e.strip()]
        unread = [t["id"] for t in scr["to_read"]]
        notext = [t["id"] for t in scr["to_read"] if t["why"] == "no text in the API"]
        waiting = [t["id"] for t in scr["to_read"] if t["why"] != "no text in the API"]
        tail = (f" Screen candidates not yet read: {', '.join(waiting)}." if waiting else "") + \
               (f" No objective or abstract in the API, so not screened: {', '.join(notext)}." if notext else "")
        res = {"pass": f"Active statistics operation(s): {', '.join(p['id'] for p in stat if (p['status'] or '').lower() == 'active')}.",
               "partial": ("No active statistics operation with more than 18 months to run; " +
                           (f"data components only in {', '.join(p['id'] + ' (closes ' + str(_date_any(p['closing']) or 'n/a') + ')' for p in comp)}" if comp else
                            f"statistics operations: {', '.join(p['id'] for p in stat)}") + "."),
               "fail": f"None of {m['active_total']} active and {m['pipeline_total']} pipeline operations finances statistics or data systems.",
               "could_not_check": "The projects API could not be read."}[g] + tail
        P.set_check("I2", g, a.result or res, a.confidence, eids,
                    measurements={k: (str(v) if isinstance(v, dt.date) else v) for k, v in m.items()
                                  if k in ("active_total", "pipeline_total", "nearest_close", "last_closed_statistics_op")}
                    | {"statistics_ops": [p["id"] for p in stat], "data_components": [p["id"] for p in comp],
                       "screen_backend": backend["backend"], "screen_threshold": backend["threshold"],
                       "screen_candidates": scr["candidates"], "documents_read": scr["read"], "not_read": unread})
        P.save()
    return 0


def cmd_wbcalibrate(a):
    """Recall and precision of the screen against labelled projects. Labels CSV: id,label[,source]."""
    projects = []
    for f in a.json:
        projects += wb_projects_from(json.loads(Path(f).read_text()))
    vectors = json.loads(Path(a.vectors).read_text()) if a.vectors else None
    wb_classify(projects)
    screen_projects(projects, vectors)
    labels = {}
    with open(a.labels, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            labels[r["id"].strip()] = int(r["label"])
    ths = [float(x) for x in a.thresholds.split(",")]
    out = calibrate(projects, labels, ths)
    missed = {t: [p["id"] for p in projects if labels.get(p["id"]) == 1 and not (p["screen"]["score"] >= t or p.get("statistics") or p.get("data_component"))] for t in ths}
    out["missed_positives"] = missed
    if a.markdown:
        print(f"Labelled projects: {out['labelled']}, positives: {out['positives']}\n")
        print("| Cutoff | Sent to reading | Share | Recall | Precision | Positives missed |\n|---|---|---|---|---|---|")
        for r in out["rows"]:
            print(f"| {r['threshold']} | {r['selected']} | {r['share_selected']} | {r['recall']} | {r['precision']} | {', '.join(missed[r['threshold']]) or 'none'} |")
    else:
        emit(out)
    return 0


# ---------------------------------------------------------------- I3 CRS 16062

def crs_parse_csv(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return {}
    cols = rows[0].keys()

    def pick(*names):
        for n in names:  # exact name first (labels such as "Donor" before codes such as "DONOR")
            if n in cols:
                return n
        for n in names:
            for c in cols:
                if c.strip().lower() == n.lower():
                    return c
        return None
    donor = pick("Donor", "DONOR", "Provider", "donor_name")
    year = pick("TIME_PERIOD", "Year", "year", "Time period")
    val = pick("OBS_VALUE", "Value", "usd_commitment", "Commitments")
    flow = pick("Measure", "MEASURE", "Flow type", "FLOW_TYPE", "Amount type")
    sector = pick("Sector", "SECTOR", "purpose_code", "Purpose")
    out = {}
    for r in rows:
        fv = str(r.get(flow, "")).strip() if flow else ""
        if flow and "commit" not in fv.lower() and fv.upper() != "C":
            continue
        if sector and "16062" not in str(r.get(sector, "")) and "statistic" not in str(r.get(sector, "")).lower():
            continue
        v = _num(r.get(val))
        if v is None or v == 0 or re.search(AGG_DONORS, str(r.get(donor) or ""), flags=re.I):
            continue
        y = int(float(r.get(year))) if r.get(year) else None
        out.setdefault(r.get(donor) or "?", {}).setdefault(y, 0.0)
        out[r.get(donor) or "?"][y] += v
    return out


def grade_i3(by_donor, years):
    recent = {d: {y: v for y, v in ys.items() if y in years} for d, ys in by_donor.items()}
    donors = [d for d, ys in recent.items() if ys and not re.search(AGG_DONORS, d, flags=re.I)]
    if not donors:
        return "fail"
    latest = max(years)
    if len(donors) >= 2 and any(latest in recent[d] for d in donors):
        return "pass"
    return "partial"


def cmd_crs(a):
    S = std()["crs"]
    if a.csv:
        raw = Path(a.csv).read_bytes()
        url = a.url
    else:
        try:
            st_url = f"{S['structure_service']}/dataflow/{S['agency']}/{S['dataflow']}/latest?references=datastructure"
            sraw, _ = fetch(st_url)
            an = sdmx_analyse(sraw)
            dims = an["dsds"][0]["dimensions"] if an["dsds"] else []
            key = ".".join(a.iso3.upper() if d == "RECIPIENT" else S["purpose_code"] if d == "SECTOR" else "" for d in dims)
            url = f"{S['service']}/data/{S['agency']},{S['dataflow']},/{key}?startPeriod={a.start_year}&format=csvfilewithlabels"
            raw, _ = fetch(url)
        except Exception as e:  # noqa: BLE001
            emit({"check": "I3", "grade": "could_not_check", "error": f"{type(e).__name__}: {e}"})
            if a.merge:
                P = open_profile(a.merge)
                eid = P.add_evidence("measurement", "OECD CRS, purpose 16062", S["service"], "api",
                                     measurement={"error": f"{type(e).__name__}: {e}"}, note="tools/opscheck.py crs")
                P.data["evidence"][-1]["rerun"] = rerun("I3", {"error": str(e)})
                ev = [eid] + [x.strip() for x in (a.evidence or "").split(",") if x.strip()]
                P.set_check("I3", "could_not_check", a.result or "The CRS could not be read by API; no extract was downloaded.", "low", ev)
                P.save()
            return 0
    by = crs_parse_csv(raw.decode("utf-8-sig", "replace"))
    ys = sorted({y for d in by.values() for y in d if y})
    years = ys[-3:]
    g = grade_i3(by, years) if ys else "fail"
    m = {"crs_years": years, "donors": sorted(d for d in by if any(y in years for y in by[d])),
         "commitments_by_donor": {d: {str(y): round(v, 3) for y, v in sorted(ys_.items()) if y in years} for d, ys_ in by.items()},
         "latest_year": max(ys) if ys else None}
    m["total_commitments"] = round(sum(v for d in m["commitments_by_donor"].values() for v in d.values()), 3)
    emit({"check": "I3", "grade": g, "measurement": m})
    if a.merge:
        P = open_profile(a.merge)
        sp, sha = store(snapdir_for(a), "i3-crs-16062.csv", raw)
        eid = P.add_evidence("file", f"OECD CRS purpose 16062, {a.iso3.upper()}", url, a.via, measurement=m,
                             note="tools/opscheck.py crs", snapshot_path=sp, sha256=sha)
        P.data["evidence"][-1]["rerun"] = rerun("I3", m)
        P.set_check("I3", g, a.result or f"{len(m['donors'])} donor(s) committed to statistical capacity building in {', '.join(map(str, years))}.",
                    a.confidence, [eid], measurements=m)
        P.save()
    return 0


# ---------------------------------------------------------------- reviewer rerun

def cmd_verify(a):
    """Recheck every stored copy cited by the 1.3 checks and recompute each grade offline."""
    prof_path = Path(a.profile)
    base = prof_path.parent
    P = ak.Profile.load(prof_path)
    p = P.data
    ev = {e["id"]: e for e in p["evidence"]}
    ck = {c["id"]: c for c in p["checks"]}
    rows, bad = [], 0

    def cited(cid):
        return [ev[i] for i in ck[cid].get("evidence_ids", []) if i in ev]

    def own(cid):
        return [e for e in cited(cid) if (e.get("rerun") or {}).get("rule", "").startswith(f"spec/checks.json {cid} ")]

    hashes = {}
    for e in p["evidence"]:
        if e.get("snapshot_path") and e.get("sha256"):
            f = base / e["snapshot_path"]
            hashes[e["id"]] = f.exists() and ak.file_sha(f) == e["sha256"]
    for cid in ("T1", "T2", "T3", "T4", "T5", "I1", "I2", "I3"):
        if cid not in ck or ck[cid]["status"] in ("not_run", "not_applicable"):
            continue
        c, m, re_ = ck[cid], ck[cid].get("measurements", {}), None
        try:
            if cid == "T1":
                e = own("T1")[0]
                re_ = grade_t1(spi_extract((base / e["snapshot_path"]).read_text(encoding="utf-8-sig"), p["nso"]["iso3"]))
            elif cid == "T2":
                re_ = grade_t2(m.get("spi_d2_1"), m.get("nsdp_loads"), m.get("nsdp_current"))
            elif cid == "T3":
                ans = [sdmx_analyse((base / e["snapshot_path"]).read_bytes()) for e in own("T3")
                       if e.get("snapshot_path", "").endswith(".xml")]
                re_ = grade_t3(ans, m.get("service_live"), m.get("third_party_only"))
            elif cid == "T4":
                doms = {}
                for e in own("T4"):
                    dom = e["rerun"]["extracted"]["domain"]
                    f = classif_scan((base / e["snapshot_path"]).read_text(encoding="utf-8", errors="replace"))
                    d = doms.setdefault(dom, {"found": {}, "files": []})
                    for k, v in f.items():
                        d["found"].setdefault(k, []).extend(v)
                re_ = grade_t4(doms)
            elif cid == "T5":
                re_ = grade_t5(lifecycle(p))
            elif cid == "I1":
                re_ = grade_i1(nsds_measure(m["start"], m["end"], P.date, m.get("funded")))
            elif cid == "I2":
                pr, vd, vec, scr_rec = [], {}, None, None
                for e in own("I2"):
                    kind = (e["rerun"].get("extracted") or {}).get("kind", "projects")
                    fp = base / e["snapshot_path"]
                    if kind == "projects":
                        pr += wb_projects_from(json.loads(fp.read_text()))
                    elif kind == "verdicts":
                        vd = load_verdicts(fp)
                        bad_q = check_passages(vd, base / "snapshots")
                        if bad_q:
                            raise ValueError(f"quoted passages: {bad_q}")
                    elif kind == "vectors":
                        vec = json.loads(fp.read_text())
                    elif kind == "screen":
                        scr_rec = json.loads(fp.read_text())
                seen, uq = set(), []
                for x in pr:
                    if x["id"] not in seen:
                        seen.add(x["id"])
                        uq.append(x)
                i2_pipeline(uq, vd, vec)
                re_ = grade_i2(uq, P.date)
                if scr_rec is not None and sorted(scr_rec["candidates"]) != sorted(x["id"] for x in uq if x["candidate"]):
                    re_ += " (screen candidates differ from the stored screen)"
            elif cid == "I3":
                csvs = [e for e in own("I3") if e.get("snapshot_path", "").endswith(".csv")]
                if csvs:
                    by = crs_parse_csv((base / csvs[0]["snapshot_path"]).read_text(encoding="utf-8-sig"))
                    ys = sorted({y for d in by.values() for y in d if y})[-3:]
                    re_ = grade_i3(by, ys) if ys else "fail"
                else:
                    re_ = "could_not_check"
        except Exception as e:  # noqa: BLE001
            re_ = f"error: {type(e).__name__}: {e}"
        hs = [hashes.get(e["id"]) for e in cited(cid) if e["id"] in hashes]
        ok_ = re_ == c["status"] and all(hs)
        bad += not ok_
        rows.append({"check": cid, "recorded": c["status"], "recomputed": re_, "copies": f"{sum(bool(h) for h in hs)}/{len(hs)} sha256 match"})
    if a.markdown:
        print("| Check | Recorded | Recomputed from stored copies | Stored copies |\n|---|---|---|---|")
        for r in rows:
            print(f"| {r['check']} | {r['recorded']} | {r['recomputed']} | {r['copies']} |")
    else:
        emit({"profile": str(prof_path), "rows": rows, "all_match": bad == 0})
    return 1 if bad else 0


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, conf="medium"):
        p.add_argument("--merge", help="profile.json to update")
        p.add_argument("--snapshots", help="folder for stored copies (default: the profile's snapshots/)")
        p.add_argument("--evidence", help="comma-separated evidence ids to cite as well")
        p.add_argument("--confidence", default=conf, choices=["high", "medium", "low"])
        p.add_argument("--result", help="result sentence, to replace the generated one")
        return p

    p = common(sub.add_parser("spi-standards", help="T1 (and SPI inputs to T2, I1)"))
    p.add_argument("--iso3", required=True)
    p.add_argument("--csv", help="a saved SPI_index.csv")
    p.add_argument("--url", help="where the saved file came from")
    p.add_argument("--via", choices=list(ak.enums()["retrieved_via"]))
    p.add_argument("--years", type=int, default=3)

    p = common(sub.add_parser("t2", help="grade T2 from the SPI value and the NSDP reading"))
    p.add_argument("--spi", help="SPI.D2.1.GDDS value: 1, 0.5 or 0")
    p.add_argument("--nsdp-url")
    p.add_argument("--nsdp-loads")
    p.add_argument("--nsdp-current")
    p.add_argument("--nsdp-sdmx")
    p.add_argument("--sdds-plan")

    p = common(sub.add_parser("sdmx", help="T3"))
    p.add_argument("sources", nargs="*")
    p.add_argument("--service", action="store_true", help="a live SDMX service run by the office answered")
    p.add_argument("--third-party", action="store_true", help="the SDMX exists only on a partner's platform")
    p.add_argument("--refused", action="store_true", help="every route was refused (could_not_check)")
    p.add_argument("--url", action="append", help="the public address of each source, in order")
    p.add_argument("--names", nargs="*", help="snapshot file names, in order")
    p.add_argument("--via", default="bulk_file", choices=list(ak.enums()["retrieved_via"]))

    p = common(sub.add_parser("classif", help="T4"))
    p.add_argument("--domain", action="append", required=True, help="domain=FILE (prices, labour, national_accounts, business, education)")
    p.add_argument("--partial", action="append", help="a domain whose source was read only in part")
    p.add_argument("--url", action="append", help="domain=URL where the source lives")
    p.add_argument("--via", default="live", choices=list(ak.enums()["retrieved_via"]))
    p.add_argument("--review", action="store_true")

    p = sub.add_parser("lifecycle", help="T5")
    p.add_argument("profile")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--result")

    p = common(sub.add_parser("nsds", help="I1"))
    p.add_argument("--plan", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--audit-date", required=True)
    p.add_argument("--funded", choices=["1", "0", "yes", "no", "true", "false"])
    p.add_argument("--midterm")
    p.add_argument("--url")

    p = common(sub.add_parser("wbprojects", help="I2"))
    p.add_argument("--iso2", required=True)
    p.add_argument("--audit-date", required=True)
    p.add_argument("--json", nargs="*", help="saved API responses instead of a live call")
    p.add_argument("--via", default="headless_browser", choices=list(ak.enums()["retrieved_via"]))
    p.add_argument("--last-closed", help="id and closing date of the last closed statistics operation, if known")
    p.add_argument("--verdicts", help="stage 3 file: verdicts with quoted passages from project documents (the cache)")
    p.add_argument("--vectors", help="precomputed embeddings for a neural screen (model named in the file)")
    p.add_argument("--screen-out", help="also write the screen table here")

    p = sub.add_parser("wbcalibrate", help="I2 screen: recall and precision by cutoff against labelled projects")
    p.add_argument("--json", nargs="+", required=True)
    p.add_argument("--labels", required=True, help="CSV with id,label (1 = finances statistics or a data system)")
    p.add_argument("--vectors")
    p.add_argument("--thresholds", default="0.04,0.06,0.08,0.10,0.12,0.15,0.20")
    p.add_argument("--markdown", action="store_true")

    p = common(sub.add_parser("crs", help="I3"))
    p.add_argument("--iso3", required=True)
    p.add_argument("--csv")
    p.add_argument("--url")
    p.add_argument("--start-year", default=str(dt.date.today().year - 5))
    p.add_argument("--via", default="bulk_file", choices=list(ak.enums()["retrieved_via"]))

    p = sub.add_parser("verify", help="reviewer rerun: recheck stored copies and recompute the 1.3 grades offline")
    p.add_argument("profile")
    p.add_argument("--markdown", action="store_true")

    a = ap.parse_args(argv)
    return {"verify": cmd_verify, "spi-standards": cmd_spi_standards, "t2": cmd_t2, "sdmx": cmd_sdmx, "classif": cmd_classif,
            "lifecycle": cmd_lifecycle, "nsds": cmd_nsds, "wbprojects": cmd_wbprojects, "wbcalibrate": cmd_wbcalibrate, "crs": cmd_crs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
