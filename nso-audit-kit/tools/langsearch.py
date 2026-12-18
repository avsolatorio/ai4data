#!/usr/bin/env python3
"""C7 local-language catalog search test (kit 1.2). Protocol: protocols/c7-local-language-search.md.

    python3 tools/langsearch.py plan  --queries queries.json --out run.json
    python3 tools/langsearch.py nada  --base https://microdata.example.gov/index.php --run run.json
    python3 tools/langsearch.py grade --run run.json [--merge results/<ISO3>/<id>/profile.json --portal P2]

plan   Reads the translated query set and writes a run file: one row per query, plus the script
       and spelling variants (nfd, folded) on queries 1 and 8 of each language. Fields to fill
       during the run are null.
nada   Fills top5, count, error and echo for every row from a NADA catalog (search API for the
       titles, the catalog search page for the echo). Leaves `hit` for the reader to mark.
grade  Computes the C7 measurement and status from a filled run file. With --merge it adds one
       measurement evidence record to the profile and sets C7 (profile must be kit 1.2 or later).

Input for plan (queries.json):
    {"catalog_searched": "https://.../index.php/catalog", "working_language": "en",
     "languages": [{"code": "rw", "name": "Kinyarwanda", "local_language_metadata": "no",
                    "queries": [{"n": 1, "q": "ibarura rusange", "source": "office",
                                 "target": "Any population census study"}, ...]}]}

Standard library only. Polite: one request at a time, a pause between requests, a clear user agent.
"""
from __future__ import annotations

import argparse
import html as _html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

SOURCES = ("office", "terminology", "wikipedia", "model")
VARIANT_ROWS = (1, 8)
PASS_RATE, PARTIAL_RATE = 0.6, 0.25
UA = "nso-audit-kit/1.2 (pre-mission desk audit; polite, one request at a time)"

# Latin letters with no decomposition that keyboards often lack, folded the way people type them.
FOLD_EXTRA = {"ɛ": "e", "Ɛ": "E", "ɔ": "o", "Ɔ": "O", "ŋ": "n", "Ŋ": "N", "ɖ": "d", "Ɖ": "D",
              "ƒ": "f", "Ƒ": "F", "ʋ": "v", "Ʋ": "V", "ɣ": "g", "Ɣ": "G", "ß": "ss", "ø": "o",
              "Ø": "O", "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "æ": "ae", "Æ": "AE", "œ": "oe",
              "Œ": "OE", "ı": "i", "ɓ": "b", "Ɓ": "B", "ɗ": "d", "Ɗ": "D", "ƙ": "k", "Ƙ": "K"}
MOJIBAKE = re.compile(r"(?:Ã.|Â.|á[\u0080-\u00bf‰Š‹Œ]|à[®¯¤¥]|ä¸|å[\u0080-\u00bf]|ï¿½|\ufffd|\?{3,})")


def script_of(text):
    """The main script of a string: Latin, Ethiopic, Tamil, CJK, Arabic, ... (from Unicode names)."""
    counts = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        s = "CJK" if name.startswith("CJK") else (name.split(" ")[0].title() if name else "Unknown")
        counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get) if counts else "None"


def has_marks(text):
    """True when the text has accented letters or Latin letters a plain keyboard lacks."""
    return any(unicodedata.decomposition(ch) or ch in FOLD_EXTRA for ch in text if ch.isalpha())


def fold(text):
    """Remove accents and fold special Latin letters: 'Ɔman mu nnipa' -> 'Oman mu nnipa'."""
    d = unicodedata.normalize("NFD", "".join(FOLD_EXTRA.get(ch, ch) for ch in text))
    return unicodedata.normalize("NFC", "".join(ch for ch in d if unicodedata.category(ch) != "Mn"))


def variants(q):
    """The variants that apply to a query (protocol step 4)."""
    q = unicodedata.normalize("NFC", q)
    out = {}
    nfd = unicodedata.normalize("NFD", q)
    if nfd != q:
        out["nfd"] = nfd
    if script_of(q) == "Latin" and has_marks(q):
        f = fold(q)
        if f != q:
            out["folded"] = f
    return out


def echo_status(page_text, q):
    """ok when the results page shows the query as typed; mangled when it shows garbled letters; else absent."""
    t = unicodedata.normalize("NFC", _html.unescape(page_text or ""))
    qn = unicodedata.normalize("NFC", q)
    if qn in t or urllib.parse.quote(qn) in (page_text or "") or urllib.parse.quote_plus(qn) in (page_text or ""):
        return "ok"
    try:
        garbled = qn.encode("utf-8").decode("latin-1")
    except UnicodeDecodeError:
        garbled = None
    if garbled and garbled != qn and garbled in t:
        return "mangled"
    if not qn.isascii() and MOJIBAKE.search(t):
        return "mangled"
    return "absent"


def _row(lang, q, n, source, target, variant=None):
    return {"lang": lang, "n": n, "q": q, "source": source, "target": target, "variant": variant,
            "top5": None, "count": None, "hit": None, "error": None, "echo": None}


def plan(spec):
    if not spec.get("languages"):
        raise SystemExit("queries file names no languages")
    rows = []
    for L in spec["languages"]:
        for qd in L["queries"]:
            if qd.get("source") not in SOURCES:
                raise SystemExit(f"{L['code']} query {qd.get('n')}: source must be one of {SOURCES}")
            q = unicodedata.normalize("NFC", qd["q"])
            rows.append(_row(L["code"], q, qd["n"], qd["source"], qd["target"]))
            if qd["n"] in VARIANT_ROWS:
                for vname, vq in variants(q).items():
                    rows.append(_row(L["code"], vq, qd["n"], qd["source"], qd["target"], vname))
    return {"protocol": "protocols/c7-local-language-search.md", "kit_version": ak.KIT_VERSION,
            "catalog_searched": spec.get("catalog_searched"), "working_language": spec.get("working_language"),
            "search_available": spec.get("search_available", True),
            "single_language": bool(spec.get("single_language", False)),
            "languages": [{k: v for k, v in L.items() if k != "queries"} | {"script": script_of(" ".join(x["q"] for x in L["queries"]))}
                          for L in spec["languages"]],
            "rows": rows}


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def run_nada(run, base, pause=2.0):
    """Fill a run file from a NADA catalog. base is the NADA root ending in /index.php (or the site root)."""
    base = base.rstrip("/")
    for r in run["rows"]:
        if r["top5"] is not None:
            continue
        qp = urllib.parse.quote(r["q"])
        try:
            status, body = _get(f"{base}/api/catalog/search?sk={qp}&ps=5")
            res = json.loads(body).get("result", {})
            r["top5"] = [x.get("title", "") for x in (res.get("rows") or [])][:5]
            r["count"] = res.get("found", res.get("total"))
        except Exception as e:  # network, JSON or HTTP error: record it, never guess
            r["error"] = f"api: {type(e).__name__}: {str(e)[:120]}"
        time.sleep(pause)
        try:
            status, page = _get(f"{base}/catalog?sk={qp}")
            r["echo"] = echo_status(page, r["q"])
        except Exception as e:
            r["echo"] = "absent"
            r["error"] = (r["error"] + "; " if r["error"] else "") + f"page: {type(e).__name__}"
        time.sleep(pause)
    return run


def grade(run):
    """C7 measurement and status from a filled run file (protocol step 5)."""
    rows = run["rows"]
    unmarked = [f"{r['lang']} q{r['n']}{' ' + r['variant'] if r['variant'] else ''}" for r in rows
                if r["hit"] is None and not r["error"]]
    if unmarked:
        raise SystemExit(f"mark hit true or false for: {', '.join(unmarked[:10])}")
    langs = {L["code"]: L for L in run["languages"]}
    by = {}
    for code, L in langs.items():
        base = [r for r in rows if r["lang"] == code and not r["variant"]]
        var = [r for r in rows if r["lang"] == code and r["variant"]]
        hits = sum(1 for r in base if r["hit"])
        errors = sum(1 for r in base + var if r["error"])
        echo = {}
        for r in base + var:
            if r["echo"]:
                echo[r["echo"]] = echo.get(r["echo"], 0) + 1
        native = {r["n"]: bool(r["hit"]) for r in base}
        broken, finds_more = [], []
        for v in var:
            if native.get(v["n"]) and not v["hit"]:
                broken.append(f"q{v['n']} {v['variant']}")
            if v["hit"] and not native.get(v["n"]):
                finds_more.append(f"q{v['n']} {v['variant']}")
        srcs = {}
        for r in base:
            srcs[r["source"]] = srcs.get(r["source"], 0) + 1
        rate = round(hits / len(base), 3) if base else 0.0
        b = {"name": L.get("name", code), "script": L.get("script"), "queries_run": len(base), "hits_top5": hits,
             "hit_rate": rate, "errors": errors, "echo": echo,
             "script_ok": errors == 0 and not echo.get("mangled"), "variants_run": len(var),
             "variants_ok": not broken, "variants_broken": broken, "variants_find_more": finds_more,
             "translation_sources": srcs, "local_language_metadata": L.get("local_language_metadata", "unknown")}
        if rate < PASS_RATE:
            b["cause"] = L.get("cause") or ("no_local_metadata" if L.get("local_language_metadata") == "no" else "search_fails")
        by[code] = b
    single = bool(run.get("single_language"))
    m = {"catalog_searched": run.get("catalog_searched"), "search_available": run.get("search_available", True),
         "working_language": run.get("working_language"), "languages_tested": list(by), "by_language": by,
         "worst_hit_rate": min((b["hit_rate"] for b in by.values()), default=0.0),
         "best_hit_rate": max((b["hit_rate"] for b in by.values()), default=0.0),
         "script_handling_ok": all(b["script_ok"] for b in by.values()),
         "diacritic_variants_ok": all(b["variants_ok"] for b in by.values()),
         "model_translations": sum(b["translation_sources"].get("model", 0) for b in by.values()),
         "per_query": rows}
    m["status"], m["why"] = status_for(m, single)
    return m


def status_for(m, single=False):
    by = m["by_language"]
    if not m.get("search_available", True):
        return "fail", "no catalog offers keyword search"
    if not by:
        return "could_not_check", "no language was tested"
    all_err = all(b["errors"] and b["errors"] >= b["queries_run"] + b["variants_run"] for b in by.values())
    if single:
        if all_err or not m["script_handling_ok"]:
            return "fail", "searches with accented or non-Latin text gave errors or garbled queries"
        if m["diacritic_variants_ok"]:
            return "pass", "every spelling variant found what the native form found"
        return "partial", "some spelling variants lost results the native form found"
    if all_err:
        return "fail", "queries in the national languages gave errors in every language tested"
    if m["best_hit_rate"] < PARTIAL_RATE:
        return "fail", "every tested language is under 25 percent"
    if m["worst_hit_rate"] >= PASS_RATE and m["script_handling_ok"] and m["diacritic_variants_ok"]:
        return "pass", "every tested language reaches 60 percent with scripts and accents handled"
    if m["worst_hit_rate"] >= PASS_RATE:
        return "partial", "hit rates meet the bar but a spelling variant failed or a query came back garbled"
    return "partial", "at least one tested language reaches 25 percent but not every language reaches 60 percent"


def result_sentence(m):
    parts = [f"{b['name']} {b['hits_top5']} of {b['queries_run']}" for b in m["by_language"].values()]
    s = f"Catalog search in national languages found the target in the top five for {', '.join(parts)}"
    extra = []
    if not m["script_handling_ok"]:
        extra.append("some queries gave errors or came back garbled")
    if not m["diacritic_variants_ok"]:
        extra.append("typing without accents or in decomposed form lost results")
    return s + ("; " + "; ".join(extra) if extra else "") + "."


def merge(profile_path, m, portal=None, retrieved_via="api"):
    p = ak.Profile.load(profile_path)
    if "C7" not in {c["id"] for c in p.data["checks"]}:
        raise SystemExit(f"{profile_path} has no C7 (kit {ak.profile_kit_version(p.data)}); start a kit 1.2 audit instead of adding it")
    meas = {k: v for k, v in m.items() if k not in ("status", "why")}
    e = p.add_evidence(type="measurement", title="C7 local-language catalog search test",
                       url=m.get("catalog_searched"), retrieved_via=retrieved_via, measurement=meas,
                       note=f"protocols/c7-local-language-search.md; status rule: {m['why']}")
    conf = "low" if m["model_translations"] else ("high" if retrieved_via == "api" else "medium")
    keys = {k: m[k] for k in ("languages_tested", "worst_hit_rate", "best_hit_rate", "script_handling_ok",
                               "diacritic_variants_ok", "search_available", "catalog_searched")}
    p.set_check("C7", m["status"], result_sentence(m), conf, [e], portal_ids=[portal] if portal else None,
                needs_review=bool(m["model_translations"]) or m["status"] in ("fail", "partial"), measurements=keys)
    p.save()
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("plan")
    a1.add_argument("--queries", required=True)
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("nada")
    a2.add_argument("--base", required=True, help="NADA root, for example https://microdata.example.gov/index.php")
    a2.add_argument("--run", required=True)
    a2.add_argument("--pause", type=float, default=2.0)
    a3 = sub.add_parser("grade")
    a3.add_argument("--run", required=True)
    a3.add_argument("--merge")
    a3.add_argument("--portal")
    a3.add_argument("--retrieved-via", default="api")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        run = plan(ak.load_json(a.queries))
        Path(a.out).write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {a.out}: {len(run['rows'])} searches in {len(run['languages'])} languages")
    elif a.cmd == "nada":
        run = run_nada(ak.load_json(a.run), a.base, a.pause)
        Path(a.run).write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        errs = sum(1 for r in run["rows"] if r["error"])
        print(f"filled {a.run}: {len(run['rows'])} searches, {errs} with errors; now mark hit true or false on each row")
    else:
        m = grade(ak.load_json(a.run))
        if a.merge:
            e = merge(a.merge, m, a.portal, a.retrieved_via)
            print(f"C7 {m['status']} ({m['why']}); evidence {e} added to {a.merge}")
        else:
            print(json.dumps({k: v for k, v in m.items() if k != "per_query"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
