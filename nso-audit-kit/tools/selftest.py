#!/usr/bin/env python3
"""Self-test for the audit kit. Runs offline in a temporary folder and leaves the kit untouched.

    python3 tools/selftest.py [--sample samples/<id>/profile.json]

Tests marked (sample) need a finished audit profile with its expected.json beside it. Country
audits are not kept in the repository, so put one in samples/ (ignored by git), pass --sample or
set NSO_AUDIT_SAMPLE. Without one those tests are reported as SKIP, not as failures.

1. Spec files load; CHECKLIST.md matches spec/checks.json.
2. (sample) The sample validates with 0 errors and its derived values are current.
3. (sample) Rebuilding the sample gives the exact page that was published (sha256 in expected.json).
4. (sample) A second build gives byte-identical index.html, static.html and bundle.json.
5. (sample) static.html has no script, no duplicate ids and no broken in-page links.
6. A new audit starts as a valid draft; SPI merges from the fixture; derive and compare run.
7. The probe's parsers read robots.txt and page fingerprints correctly.
8. Kit 1.1: 36 checks (27 from 1.0); a 1.0 profile needs only the 1.0 checks; the framework
   crosswalk, mission question bank and AI4Data links are consistent; docs/CROSSWALK.md is
   current; the crosswalk view runs on the sample.
9. Kit 1.2: 41 checks; C7 local-language catalog search: script detection, accent folding,
   variants, echo detection, grading of pass/partial/fail and the one-language case, and the
   merge into a new 1.2 audit; the audits in results/ made with kit 1.0 and 1.1 still validate.
10. Kit 1.2 reach checks: Q7 disaggregation grading, M5 join test and grading, S13
   accessibility signals and grading, S14 page resources, load estimate and grading.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import auditkit as ak  # noqa: E402
import disagg  # noqa: E402
import geojoin  # noqa: E402
import langsearch as ls  # noqa: E402
import pagecheck as pc  # noqa: E402
import probe  # noqa: E402
import validate  # noqa: E402

results = []
skipped = []


def ok(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def skip(*names, why="no local sample"):
    for name in names:
        skipped.append(name)
        print(f"SKIP {name}  ({why})")


def find_sample(arg):
    """The sample profile to rebuild: --sample, then NSO_AUDIT_SAMPLE, then the first samples/*/profile.json."""
    cand = arg or os.environ.get("NSO_AUDIT_SAMPLE")
    paths = [Path(cand)] if cand else sorted((KIT / "samples").glob("*/profile.json"))
    for path in paths:
        if path.is_file() and (path.parent / "expected.json").is_file():
            return path
    if cand:
        print(f"no sample profile with expected.json beside it at {cand}")
    return None


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", help="a finished audit profile with expected.json beside it")
    sample = find_sample(ap.parse_args(argv).sample)
    for name in ("checks", "dimensions", "offers", "enums", "external_sources", "profile.schema",
                 "frameworks", "mission_question_bank", "ai4data_resources"):
        ak.load_json(KIT / "spec" / f"{name}.json")
    new12 = ("C7", "M5", "Q7", "S13", "S14")
    ok("spec files load; 41 checks: 27 from kit 1.0, 36 by 1.1, 5 added in 1.2",
       len(ak.checks_spec()) == 41 and len(ak.checks_for_version("1.0")) == 27 and len(ak.checks_for_version("1.1")) == 36
       and len(ak.checks_for_version("1.2")) == 41 and all(ak.checks_spec()[c]["since"] == "1.2" for c in new12)
       and list(ak.checks_spec()) == list(ak.CHECK_ORDER))
    code, out = run(TOOLS / "make_checklist.py", "--check")
    ok("CHECKLIST.md is current", code == 0, out.strip())

    exp = json.loads((sample.parent / "expected.json").read_text()) if sample else None
    if sample:
        print(f"sample: {sample}")
        errors, warnings = validate.validate(ak.load_json(sample))
        ok("sample validates", not errors, f"{len(errors)} errors, {len(warnings)} warnings")
        code, out = run(TOOLS / "derive.py", sample, "--check")
        ok("sample derived values current", code == 0)
        ok("sample profile sha", ak.profile_sha(ak.load_json(sample)) == exp["profile_sha"])
    else:
        skip("sample validates", "sample derived values current", "sample profile sha")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if sample:
            for n in ("b1", "b2"):
                code, out = run(TOOLS / "build.py", sample, "--out", td / n, "--builder-label", exp["builder_label"])
                ok(f"build {n}", code == 0, out.strip().splitlines()[0] if out.strip() else "")
            ok("rebuild matches the sample's published page", sha(td / "b1" / "index.html") == exp["index_html_sha256"])
            for f in ("index.html", "static.html", "bundle.json"):
                ok(f"deterministic {f}", sha(td / "b1" / f) == sha(td / "b2" / f))
            st = (td / "b1" / "static.html").read_text(encoding="utf-8")
            ids = re.findall(r'\sid="([^"]+)"', st)
            hrefs = set(re.findall(r'href="#([^"]+)"', st))
            ok("static page has no script", "<script" not in st.lower())
            ok("static page ids unique", len(ids) == len(set(ids)), f"{len(ids)} ids")
            ok("static page in-page links resolve", hrefs <= set(ids), ", ".join(sorted(hrefs - set(ids)))[:200])

        else:
            skip("build b1", "build b2", "rebuild matches the sample's published page", "deterministic index.html",
                 "deterministic static.html", "deterministic bundle.json", "static page has no script",
                 "static page ids unique", "static page in-page links resolve")

        code, out = run(TOOLS / "new_audit.py", "--iso3", "GHA", "--name", "Ghana Statistical Service", "--short", "GSS",
                        "--country", "Ghana", "--url", "https://statsghana.gov.gh", "--m49", "288",
                        "--peers", "ZAF,KEN,NGA,RWA", "--date", "2027-01-10", "--out", td / "results")
        prof = td / "results" / "GHA" / "GHA-20270110" / "profile.json"
        runs_md = td / "results" / "GHA" / "runs.md"
        ok("new audit created", code == 0 and prof.exists(), out.strip())
        code2, out2 = run(TOOLS / "new_audit.py", "--iso3", "GHA", "--name", "Ghana Statistical Service",
                          "--country", "Ghana", "--url", "https://statsghana.gov.gh", "--date", "2027-01-10",
                          "--out", td / "results")
        code3, out3 = run(TOOLS / "new_audit.py", "--iso3", "GHA", "--name", "Ghana Statistical Service",
                          "--country", "Ghana", "--url", "https://statsghana.gov.gh", "--date", "2027-01-10",
                          "--suffix", "b", "--out", td / "results")
        second = td / "results" / "GHA" / "GHA-20270110-b" / "profile.json"
        rows = [l for l in runs_md.read_text(encoding="utf-8").splitlines() if l.startswith("| GHA-")] if runs_md.exists() else []
        ok("runs are kept per country and never overwritten", code2 == 1 and code3 == 0 and second.exists()
           and not validate.validate(ak.load_json(second), draft=True)[0]
           and [l.split("|")[1].strip() for l in rows] == ["GHA-20270110", "GHA-20270110-b"], f"{len(rows)} runs logged")
        newp = ak.load_json(prof)
        ids_ = [c["id"] for c in newp["checks"]]
        ok("new audit has 41 checks and kit_version 1.2",
           len(newp["checks"]) == 41 and ak.profile_kit_version(newp) == ak.KIT_VERSION == "1.2"
           and ids_[4:8] == ["C5", "C6", "C7", "M1"] and ids_[11:13] == ["M5", "Q1"] and ids_[18:20] == ["Q7", "A1"]
           and ids_[-2:] == ["S13", "S14"])
        short = json.loads(json.dumps(newp))
        short["checks"] = [c for c in short["checks"] if c["id"] != "Q7"]
        errors, _ = validate.validate(short, draft=True)
        ok("a 1.2 profile without a 1.2 check does not validate", any("Q7" in e for e in errors), "; ".join(errors[:1]))
        errors, _ = validate.validate(ak.load_json(prof), draft=True)
        ok("new audit is a valid draft", not errors, "; ".join(errors[:3]))
        errors, _ = validate.validate(ak.load_json(prof), draft=False)
        ok("new audit is not yet a valid final profile", any("R-STATUS" in e for e in errors))
        code, out = run(TOOLS / "fetch_external.py", "spi", "--iso3", "GHA", "--peers", "ZAF,KEN,NGA,RWA",
                        "--csv", KIT / "tests" / "fixtures" / "spi_subset.csv", "--merge", prof)
        spi = [s for s in ak.load_json(prof)["external_scores"] if s["source"] == "spi"]
        ok("SPI merges from the fixture", code == 0 and spi and spi[0]["value"] == 65.7 and len(spi[0]["peers"]) == 4,
           f"GHA {spi[0]['value'] if spi else None} ({spi[0]['year'] if spi else ''})")
        if sample:
            iso3 = ak.load_json(sample)["nso"]["iso3"]
            code, out = run(TOOLS / "fetch_external.py", "spi", "--iso3", iso3, "--csv", KIT / "tests" / "fixtures" / "spi_subset.csv")
            ok("SPI fixture agrees with the sample's published value", json.loads(out)["overall"] == exp["spi_2024"])
        else:
            skip("SPI fixture agrees with the sample's published value")
        code, out = run(TOOLS / "derive.py", prof)
        errors, _ = validate.validate(ak.load_json(prof), draft=True)
        ok("draft still valid after merge and derive", code == 0 and not errors)
        if sample:
            code, out = run(TOOLS / "compare.py", sample, sample, "--markdown")
            ok("compare: a profile agrees with itself", code == 0 and "100 percent" in out)

            old = ak.load_json(sample)
            ok("sample is a kit 1.0 profile with 27 checks", ak.profile_kit_version(old) == "1.0" and len(old["checks"]) == 27)
            old["checks"] = [c for c in old["checks"] if c["id"] != "S7"]
            errors, _ = validate.validate(old)
            ok("a 1.0 profile still needs every 1.0 check", any("S7" in e for e in errors))
            old11 = ak.load_json(sample)
            old11["audit"]["kit_version"] = "1.1"
            errors, _ = validate.validate(old11)
            ok("a 1.1 profile needs the 1.1 checks", any("S12" in e for e in errors))
            ok("a 1.1 profile does not need C7", not any("C7" in e for e in errors))
            old12 = ak.load_json(sample)
            old12["audit"]["kit_version"] = "1.2"
            errors, _ = validate.validate(old12)
            ok("a 1.2 profile needs C7", any("C7" in e and "missing" in e for e in errors))
        else:
            skip("compare: a profile agrees with itself", "sample is a kit 1.0 profile with 27 checks",
                 "a 1.0 profile still needs every 1.0 check", "a 1.1 profile needs the 1.1 checks",
                 "a 1.1 profile does not need C7", "a 1.2 profile needs C7")

        # C7 local-language search: plan, grade, merge into the new 1.2 audit
        tw, am = "Ɔman nkontabuo", "የሕዝብ ቆጠራ"
        ok("C7 script detection", ls.script_of(tw) == "Latin" and ls.script_of(am) == "Ethiopic"
           and ls.script_of("人口普查") == "CJK" and ls.script_of("மக்கள்தொகை") == "Tamil")
        ok("C7 accent folding", ls.fold(tw) == "Oman nkontabuo" and ls.fold("Recensement général") == "Recensement general"
           and ls.fold("ɛ ŋ ß") == "e n ss")
        v_tw, v_fr, v_am, v_en = ls.variants(tw), ls.variants("Enquête"), ls.variants(am), ls.variants("census")
        ok("C7 variants apply only where they should", set(v_tw) == {"folded"} and set(v_fr) == {"nfd", "folded"}
           and v_am == {} and v_en == {}, f"tw {sorted(v_tw)}, fr {sorted(v_fr)}, am {sorted(v_am)}")
        garbled = am.encode("utf-8").decode("latin-1")
        ok("C7 echo detection", ls.echo_status(f"<h1>Results for {am}</h1>", am) == "ok"
           and ls.echo_status(f"Results for {garbled}", am) == "mangled"
           and ls.echo_status("Results for ?????", am) == "mangled"
           and ls.echo_status("<p>No results</p>", am) == "absent"
           and ls.echo_status(f"?sk={__import__('urllib.parse').parse.quote(am)}", am) == "ok")

        def mkrun(hits, var_hits=None, errs=0, single=False):
            qs = {"catalog_searched": "https://catalog.example/index.php/catalog", "working_language": "en",
                  "single_language": single, "languages": []}
            for code, word, h in hits:
                qs["languages"].append({"code": code, "name": code, "local_language_metadata": "no",
                                        "queries": [{"n": n, "q": f"{word} {n}", "source": "office" if n > 1 else "model",
                                                     "target": f"t{n}"} for n in range(1, 9)]})
            run = ls.plan(qs)
            hit_of = {code: h for code, _, h in hits}
            k = 0
            for r in run["rows"]:
                r["top5"], r["count"], r["echo"] = [], 0, "ok"
                if r["variant"]:
                    r["hit"] = (var_hits if var_hits is not None else r["n"] <= hit_of[r["lang"]])
                else:
                    r["hit"] = r["n"] <= hit_of[r["lang"]]
                if k < errs:
                    r["error"], r["hit"] = "api: HTTPError", False
                k += 1
            return run
        g_pass = ls.grade(mkrun([("tw", "Ɔman", 6), ("ee", "Dukɔ", 5)]))
        g_part = ls.grade(mkrun([("tw", "Ɔman", 6), ("am", "የሕዝብ", 1)]))
        g_var = ls.grade(mkrun([("tw", "Ɔman", 8)], var_hits=False))
        g_fail = ls.grade(mkrun([("am", "የሕዝብ", 1), ("ti", "ህዝቢ", 0)]))
        g_err = ls.grade(mkrun([("am", "የሕዝብ", 8)], errs=100))
        g_one = ls.grade(mkrun([("fr", "Enquête", 8)], single=True))
        g_one_bad = ls.grade(mkrun([("fr", "Enquête", 8)], var_hits=False, single=True))
        got = [g["status"] for g in (g_pass, g_part, g_var, g_fail, g_err, g_one, g_one_bad)]
        ok("C7 grading follows the status rules", got == ["pass", "partial", "partial", "fail", "fail", "pass", "partial"],
           ", ".join(got))
        ok("C7 measurement counts", g_part["by_language"]["am"]["hits_top5"] == 1 and g_part["worst_hit_rate"] == 0.125
           and g_part["by_language"]["am"]["cause"] == "no_local_metadata" and g_part["model_translations"] == 2
           and g_var["by_language"]["tw"]["variants_broken"] == ["q1 folded", "q8 folded"])
        e = ls.merge(prof, g_part)
        newp = ak.load_json(prof)
        c7 = next(c for c in newp["checks"] if c["id"] == "C7")
        errors, _ = validate.validate(newp, draft=True)
        ok("C7 merges into a 1.2 audit", c7["status"] == "partial" and c7["evidence_ids"] == [e] and c7.get("needs_review")
           and c7["confidence"] == "low" and not errors, "; ".join(errors[:2]))
        if sample:
            try:
                ls.merge(sample, g_part)
                refused = False
            except SystemExit:
                refused = True
            ok("C7 refuses to merge into an older profile", refused and ak.profile_sha(ak.load_json(sample)) == exp["profile_sha"])
        else:
            skip("C7 refuses to merge into an older profile")

    older = sorted((KIT / "results").glob("*/*/profile.json"))
    bad = []
    for path in older:
        prof_ = ak.load_json(path)
        errs_, _ = validate.validate(prof_)
        if errs_ or set(new12) & {c["id"] for c in ak.split_input(prof_)[0]["checks"]}:
            bad.append(path.parent.name)
    if older:
        ok("audits made with kit 1.0 and 1.1 still validate, without the 1.2 checks", not bad,
           f"{len(older)} audits" + (f"; problems: {', '.join(bad)}" if bad else ""))
    else:
        skip("audits made with kit 1.0 and 1.1 still validate, without the 1.2 checks", why="no audits in results/")
    code, out = run(TOOLS / "crosswalk.py", "--validate")
    ok("crosswalk, question bank and AI4Data links are consistent", code == 0, out.strip().splitlines()[-1] if out.strip() else "")
    code, out = run(TOOLS / "crosswalk.py", "--docs", "--check")
    ok("docs/CROSSWALK.md is current", code == 0, out.strip())
    if sample:
        code, out = run(TOOLS / "crosswalk.py", sample, "--framework", "speed")
        ok("crosswalk view runs on the sample", code == 0 and "not in this profile" in out and "S.1" in out)
    else:
        skip("crosswalk view runs on the sample")

    # Q7 disaggregation
    def mat(rows):
        return {"indicators": [dict(zip(("name", "sex", "age", "region"), r_)) for r_ in rows]}
    full = mat([("I%d" % i, "machine", "machine", "machine") for i in range(6)])
    pdfs = mat([("I%d" % i, "pdf_only", "none", "pdf_only") for i in range(6)])
    bare = mat([("I0", "machine", "none", "none")] + [("I%d" % i, "none", "none", "none") for i in range(1, 6)])
    g = [disagg.grade(m_)["status"] for m_ in (full, pdfs, bare)]
    ok("Q7 grading follows the status rules", g == ["pass", "partial", "fail"]
       and disagg.grade(pdfs)["pdf_only_cells"] == 12 and disagg.grade(bare)["none_cells"] == 17, ", ".join(g))
    try:
        disagg.grade(mat([("I0", "yes", "none", "none")]))
        bad_cell = False
    except ValueError:
        bad_cell = True
    ok("Q7 refuses an unknown cell value", bad_cell)

    # M5 area codes and boundaries
    jr = geojoin.join_rate(["GH01", "GH02", "GH03", "GH04"], ["GH01", "GH02", "GH03", "GH09"])
    jn = geojoin.join_rate(["Brong-Ahafo", "Volta", "Ashanti"], ["brong ahafo", "VOLTA", "Ashanti "], names=True)
    jz = geojoin.join_rate(["Kwazulu-Natal", "Limpopo"], ["KwaZulu Natal", "Limpopo"])
    ok("M5 join test (codes, folded names)", jr["join_match_rate"] == 0.75 and jr["unmatched"] == ["GH04"]
       and jn["join_match_rate"] == 1.0 and jz["join_match_rate"] == 0.5, f"{jr['join_match_rate']}, {jn['join_match_rate']}")
    g = [geojoin.grade(True, "office", 0.97), geojoin.grade(True, "office", 0.97, names_only=True),
         geojoin.grade(True, "third_party", 1.0), geojoin.grade(True, "mapping_agency", 0.8),
         geojoin.grade(False, "none"), geojoin.grade(False, "office", 1.0)]
    ok("M5 grading follows the status rules", g == ["pass", "partial", "partial", "partial", "fail", "partial"], ", ".join(g))
    with tempfile.TemporaryDirectory() as td2:
        td2 = Path(td2)
        (td2 / "t.csv").write_text("code,value\nR1,5\nR2,6\nR3,7\n", encoding="utf-8")
        (td2 / "b.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"pcode": c}, "geometry": None} for c in ("R1", "R2", "R3", "R4")]}), encoding="utf-8")
        code, out = run(TOOLS / "geojoin.py", "--table", td2 / "t.csv", "--table-col", "code",
                        "--boundary", td2 / "b.geojson", "--prop", "pcode")
        ok("M5 join test runs on CSV and GeoJSON files", code == 0 and json.loads(out)["join_match_rate"] == 1.0, "rate " + str(json.loads(out).get("join_match_rate")) if code == 0 else out.strip()[:80])

    # S13 accessibility
    good = ('<html lang="en"><head><title>Data</title><meta name="viewport" content="width=device-width"></head><body>'
            '<h1>Data</h1><img src="a.png" alt="Map"><label for="q">Search</label><input id="q" type="search">'
            '<figure><svg width="400" height="300"></svg><figcaption>Population by region</figcaption></figure>'
            '<a href="/x">Tables</a><button>Go</button></body></html>')
    bad_html = ('<html><head><title>Data</title></head><body><div><img src="a.png"><img src="b.png" alt="">'
                '<input type="text" name="q"><a href="/x"><img src="i.png"></a><button></button>'
                '<div class="chart"><div><div></div></div></div><canvas width="600" height="400"></canvas>'
                '<svg width="16" height="16" class="icon"></svg></div></body></html>')
    a_good, a_bad = pc.a11y(good), pc.a11y(bad_html)
    ok("S13 accessibility signals", a_good["lang"] == "en" and a_good["unlabelled_fields"] == 0 and a_good["alt_share"] == 1.0
       and a_good["charts_without_alternative"] == 0 and a_good["headings"] == 1
       and not a_bad["lang"] and a_bad["unlabelled_fields"] == 1 and a_bad["images_missing_alt"] == 2
       and a_bad["charts_without_alternative"] == 2 and a_bad["headings"] == 0 and a_bad["buttons_without_text"] == 1,
       json.dumps({k: a_bad[k] for k in ("images_missing_alt", "unlabelled_fields", "charts_without_alternative")}))
    g = [pc.a11y_grade({"home": a_good, "data": a_good}, True, True)["status"],
         pc.a11y_grade({"home": a_good}, False, False)["status"],
         pc.a11y_grade({"home": a_good, "data": a_bad}, False, True)["status"]]
    ok("S13 grading follows the status rules", g == ["pass", "partial", "fail"], ", ".join(g))

    # S14 low bandwidth
    res = pc.resources('<img src="a.png"><script src="/app.js"></script><link rel="stylesheet" href="s.css">'
                       '<img src="data:image/png;base64,xx"><img src="a.png"><a href="/page">x</a>', "https://nso.example/data/")
    ok("S14 page resources", res == ["https://nso.example/data/a.png", "https://nso.example/app.js", "https://nso.example/data/s.css"],
       ", ".join(res))
    ok("S14 load estimate on the slow mobile profile", pc.estimate_seconds(2_000_000, 30) == 11.1
       and pc.estimate_seconds(500_000, 6) == 3.0, f"{pc.estimate_seconds(2_000_000, 30)}")
    light = pc.summarize("https://a", 600_000, 12, True, True)
    mid = pc.summarize("https://b", 1_500_000, 20, True, False)
    heavy = pc.summarize("https://c", 6_000_000, 80, True, True)
    g = [pc.weight_grade({"home": light}, True, False)["status"],
         pc.weight_grade({"home": light, "data": mid}, True, True)["status"],
         pc.weight_grade({"home": light}, False, False)["status"],
         pc.weight_grade({"home": light, "data": heavy}, True, True)["status"]]
    ok("S14 grading follows the status rules", g == ["pass", "partial", "partial", "fail"], ", ".join(g))

    rb = probe.robots_info("User-agent: GPTBot\nDisallow: /\n\nUser-agent: ClaudeBot\nAllow: /\n\nUser-agent: *\nDisallow: /tmp/\n")
    ok("robots parser", rb["ai_agents_blocked"] == ["GPTBot"] and not rb["all_agents_site_wide_disallow"], str(rb["ai_agents_blocked"]))
    pi = probe.page_info('<html><head><meta name="generator" content="Drupal 7"><script type="application/ld+json">{"@type":"Dataset"}</script>'
                         '<title>T</title></head><body>' + "x " * 300 + '</body></html>')
    ok("page fingerprint", pi["platform_hints"] == ["Drupal"] and pi["jsonld_types"] == ["Dataset"] and not pi["likely_needs_js"])

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} passed"
          + (f", {len(skipped)} skipped (see SKIP lines)" if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
