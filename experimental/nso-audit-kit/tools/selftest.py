#!/usr/bin/env python3
"""Self-test for the audit kit. Runs offline in a temporary folder and leaves the kit untouched.

    python3 tools/selftest.py

1. Spec files load; CHECKLIST.md matches spec/checks.json.
2. The Stats SA sample validates with 0 errors and its derived values are current.
3. Rebuilding the sample gives the exact page that was published (sha256 in expected.json).
4. A second build gives byte-identical index.html, static.html and bundle.json.
5. static.html has no script, no duplicate ids and no broken in-page links.
6. A new audit starts as a valid draft; SPI merges from the fixture; derive and compare run.
7. The probe's parsers read robots.txt and page fingerprints correctly.
8. Kit 1.1: 36 checks (27 from 1.0); a 1.0 profile needs only the 1.0 checks; the framework
   crosswalk, mission question bank and AI4Data links are consistent; docs/CROSSWALK.md is
   current; the crosswalk view runs on the sample.
9. Kit 1.2: 41 checks; C7 local-language catalog search: script detection, accent folding,
   variants, echo detection, grading of pass/partial/fail and the one-language case, and the
   merge into a new 1.2 audit; the audits made with kit 1.0 and 1.1 still validate.
10. Kit 1.2 reach checks: Q7 disaggregation grading, M5 join test and grading, S13
   accessibility signals and grading, S14 page resources, load estimate and grading.
"""
import hashlib
import json
import re
import subprocess
import shutil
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
import opscheck as ops  # noqa: E402
import pagecheck as pc  # noqa: E402
import probe  # noqa: E402
import validate  # noqa: E402

results = []


def ok(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def skip(name, why):
    print(f"SKIP {name}  ({why})")


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for name in ("checks", "dimensions", "offers", "enums", "external_sources", "profile.schema",
                 "frameworks", "mission_question_bank", "ai4data_resources"):
        ak.load_json(KIT / "spec" / f"{name}.json")
    new12 = ("C7", "M5", "Q7", "S13", "S14")
    new13 = ("T1", "T2", "T3", "T4", "T5", "I1", "I2", "I3")
    ok("spec files load; 49 checks: 27 from kit 1.0, 36 by 1.1, 41 by 1.2, 8 added in 1.3",
       len(ak.checks_spec()) == 49 and len(ak.checks_for_version("1.0")) == 27 and len(ak.checks_for_version("1.1")) == 36
       and len(ak.checks_for_version("1.2")) == 41 and len(ak.checks_for_version("1.3")) == 49
       and all(ak.checks_spec()[c]["since"] == "1.2" for c in new12)
       and all(ak.checks_spec()[c]["since"] == "1.3" for c in new13)
       and list(ak.checks_spec()) == list(ak.CHECK_ORDER))
    for name in ("standards", "platforms"):
        ak.load_json(KIT / "spec" / f"{name}.json")
    code, out = run(TOOLS / "make_checklist.py", "--check")
    ok("CHECKLIST.md is current", code == 0, out.strip())

    sample = KIT / "samples" / "ZAF-20261216" / "profile.json"
    HAVE_SAMPLE = sample.exists()  # the public copy of the kit ships without the Stats SA sample
    exp = json.loads((sample.parent / "expected.json").read_text()) if HAVE_SAMPLE else {}
    if not HAVE_SAMPLE:
        skip("Stats SA sample: validate, byte-for-byte rebuild, older-profile rules, C7 refusal, crosswalk view",
             "samples/ZAF-20261216 is not in this copy")
    if HAVE_SAMPLE:
        errors, warnings = validate.validate(ak.load_json(sample))
        ok("sample validates", not errors, f"{len(errors)} errors, {len(warnings)} warnings")
        code, out = run(TOOLS / "derive.py", sample, "--check")
        ok("sample derived values current", code == 0)
        ok("sample profile sha", ak.profile_sha(ak.load_json(sample)) == exp["profile_sha"])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if HAVE_SAMPLE:
            for n in ("b1", "b2"):
                code, out = run(TOOLS / "build.py", sample, "--out", td / n, "--builder-label", exp["builder_label"])
                ok(f"build {n}", code == 0, out.strip().splitlines()[0] if out.strip() else "")
            ok("rebuild matches the published Stats SA page", sha(td / "b1" / "index.html") == exp["index_html_sha256"])
            for f in ("index.html", "static.html", "bundle.json"):
                ok(f"deterministic {f}", sha(td / "b1" / f) == sha(td / "b2" / f))
            st = (td / "b1" / "static.html").read_text(encoding="utf-8")
            ids = re.findall(r'\sid="([^"]+)"', st)
            hrefs = set(re.findall(r'href="#([^"]+)"', st))
            ok("static page has no script", "<script" not in st.lower())
            ok("static page ids unique", len(ids) == len(set(ids)), f"{len(ids)} ids")
            ok("static page in-page links resolve", hrefs <= set(ids), ", ".join(sorted(hrefs - set(ids)))[:200])

        code, out = run(TOOLS / "new_audit.py", "--iso3", "GHA", "--name", "Ghana Statistical Service", "--short", "GSS",
                        "--country", "Ghana", "--url", "https://statsghana.gov.gh", "--m49", "288",
                        "--peers", "ZAF,KEN,NGA,RWA", "--date", "2027-01-10", "--out", td / "audits")
        prof = td / "audits" / "GHA-20270110" / "profile.json"
        ok("new audit created", code == 0 and prof.exists(), out.strip())
        newp = ak.load_json(prof)
        ids_ = [c["id"] for c in newp["checks"]]
        ok("new audit has 49 checks and kit_version 1.3",
           len(newp["checks"]) == 49 and ak.profile_kit_version(newp) == ak.KIT_VERSION == "1.3"
           and ids_[4:8] == ["C5", "C6", "C7", "M1"] and ids_[11:13] == ["M5", "Q1"] and ids_[18:20] == ["Q7", "A1"]
           and ids_[39:41] == ["S13", "S14"] and ids_[-8:] == list(new13))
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
        if HAVE_SAMPLE:
            code, out = run(TOOLS / "fetch_external.py", "spi", "--iso3", "ZAF", "--csv", KIT / "tests" / "fixtures" / "spi_subset.csv")
            ok("SPI fixture agrees with the published Stats SA value", json.loads(out)["overall"] == exp["spi_2024"])
        code, out = run(TOOLS / "derive.py", prof)
        errors, _ = validate.validate(ak.load_json(prof), draft=True)
        ok("draft still valid after merge and derive", code == 0 and not errors)
        if HAVE_SAMPLE:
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
            ok("a 1.2 profile does not need the 1.3 checks", not any("T1" in e or "I1" in e for e in errors))
            old13 = ak.load_json(sample)
            old13["audit"]["kit_version"] = "1.3"
            errors, _ = validate.validate(old13)
            ok("a 1.3 profile needs T1 and I3", any("T1" in e and "missing" in e for e in errors) and any("I3" in e for e in errors))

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
        if HAVE_SAMPLE:
            try:
                ls.merge(sample, g_part)
                refused = False
            except SystemExit:
                refused = True
            ok("C7 refuses to merge into an older profile", refused and ak.profile_sha(ak.load_json(sample)) == exp["profile_sha"])

    older = sorted((KIT / "audits").glob("*/profile.json"))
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
        skip("audits made with kit 1.0 and 1.1 still validate", "no audits/ folder in this copy")
    code, out = run(TOOLS / "crosswalk.py", "--validate")
    ok("crosswalk, question bank and AI4Data links are consistent", code == 0, out.strip().splitlines()[-1] if out.strip() else "")
    code, out = run(TOOLS / "crosswalk.py", "--docs", "--check")
    ok("docs/CROSSWALK.md is current", code == 0, out.strip())
    if HAVE_SAMPLE:
        code, out = run(TOOLS / "crosswalk.py", sample, "--framework", "speed")
        ok("crosswalk view runs on the sample", code == 0 and "not in this profile" in out and "S.1" in out)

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


    # kit 1.3: standards adoption (T1 to T5) and investment (I1 to I3), offline from fixtures
    FX = KIT / "tests" / "fixtures"
    spi_txt = (FX / "spi_standards_subset.csv").read_text(encoding="utf-8")
    rwa, eth, zaf = (ops.spi_extract(spi_txt, i) for i in ("RWA", "ETH", "ZAF"))
    ok("T1 reads the ten SPI 5.2 items (Rwanda 2024: 6 full, 2 half, 2 zero)",
       rwa["spi_year"] == 2024 and (rwa["count_full"], rwa["count_half"], rwa["count_zero"]) == (6, 2, 2),
       f"{rwa['count_full']}/{rwa['count_half']}/{rwa['count_zero']}")
    ok("T1 grading follows the status rules (Stats SA pass, NISR partial, ESS fail)", [ops.grade_t1(x) for x in (zaf, rwa, eth)] == ["pass", "partial", "fail"]
       and ops.grade_t1({"count_missing": 0, "count_zero": 0, "count_full": 9}) == "pass",
       ", ".join(ops.grade_t1(x) for x in (zaf, rwa, eth)))
    ok("T2 grading: SDDS with a current NSDP passes, e-GDDS is partial, none fails",
       [ops.grade_t2(1, True, True), ops.grade_t2(0.5, True, True), ops.grade_t2(1, False, None), ops.grade_t2(0, None, None),
        ops.grade_t2(None, None, None)] == ["pass", "partial", "partial", "fail", "could_not_check"])
    an = ops.sdmx_analyse((FX / "sdmx_sdg_national.xml").read_bytes())
    ok("T3 parses an SDMX 2.1 structure and matches the SDG DSD by its dimensions",
       [d["matches_global"] for d in an["dsds"]] == [["SDG"], []] and an["codelists_by_agency"] == {"IAEG-SDGs": 1, "NSO-SDGs": 1})
    ok("T3 grading: files only is partial, an office service with an aligned DSD passes, nothing fails",
       [ops.grade_t3([an], False, False), ops.grade_t3([an], True, False), ops.grade_t3([an], True, True), ops.grade_t3([], False, False)]
       == ["partial", "pass", "partial", "fail"])
    lab = ops.classif_scan((FX / "classif_labour.txt").read_text())
    ok("T4 finds versions: ISCO-08 current, ISIC Rev.4 previous, ICSE-93 superseded",
       lab["ISCO"][0]["status"] == "current" and lab["ISIC"][0]["status"] == "previous" and lab["ICSE"][0]["status"] == "superseded")
    ok("T4 reads SDMX code ids such as ISCO08_1 and ISIC4_A",
       ops.classif_scan("ISIC4_A ISCO08_1")["ISCO"][0]["version"] == "ISCO-08"
       and ops.classif_scan("ISIC4_A")["ISIC"][0]["version"] == "ISIC Rev.4")
    dom = lambda f: {"found": f, "files": []}  # noqa: E731
    ok("T4 grading follows the status rules",
       [ops.grade_t4({"labour": dom(ops.classif_scan("ISCO-08 ISIC Rev.4"))}),
        ops.grade_t4({"labour": dom(lab)}),
        ops.grade_t4({"labour": dom({}), "prices": dom(ops.classif_scan("COICOP 2018"))}),
        ops.grade_t4({"labour": dom({})})] == ["pass", "partial", "partial", "fail"])
    est = {"estate": [
        {"id": "P1", "role": "microdata_catalog", "status": "ok", "platform": {"name": "NADA 4.3"}},
        {"id": "P2", "role": "microdata_catalog", "status": "ok", "platform": {"name": "NADA", "version": "5.4"}},
        {"id": "P3", "role": "indicator_platform", "status": "unreachable", "platform": {"name": "DevInfo 7"}}]}
    rows = ops.lifecycle(est)
    ok("T5 lifecycle: NADA 4.3 has a live NADA 5 replacement, DevInfo has none",
       [r["status"] for r in rows] == ["end_of_life", "supported", "end_of_life"] and rows[0]["live_replacement"] == ["P2"]
       and rows[2]["live_replacement"] == [] and ops.grade_t5(rows) == "fail" and ops.grade_t5(rows[:2]) == "partial"
       and ops.grade_t5(rows[1:2]) == "pass")
    m = ops.nsds_measure("2024-07-01", "2029-06-30", "2026-12-20", True)
    ok("I1 plan dates: 30 months left, halfway point and next design window",
       (m["months_left"], m["midterm_point"], m["next_design_window"]) == (30, "2026-12-30", "2027-12-30")
       and ops.grade_i1(m) == "pass" and ops.grade_i1(ops.nsds_measure("2024-07-01", "2029-06-30", "2027-07-01", True)) == "partial"
       and ops.grade_i1(ops.nsds_measure("2019-07-01", "2024-06-30", "2026-12-20")) == "fail",
       f"{m['months_left']} {m['midterm_point']} {m['next_design_window']}")
    wb = ops.wb_classify(ops.wb_projects_from(json.loads((FX / "wb_projects.json").read_text())))
    ok("I2 classifies statistics operations and data components",
       [p["id"] for p in wb if p["statistics"]] == ["P1", "P4"] and [p["id"] for p in wb if p["data_component"]] == ["P2"]
       and ops.grade_i2(wb, "2026-12-20") == "pass" and ops.grade_i2([p for p in wb if p["id"] != "P1"], "2026-12-20") == "partial"
       and ops.grade_i2([p for p in wb if p["id"] == "P3"], "2026-12-20") == "fail")
    sp = ops.wb_projects_from(json.loads((FX / "wb_screen_projects.json").read_text()))
    ops.wb_classify(sp)
    be = ops.screen_projects(sp)
    sc = {p["id"]: p for p in sp}
    ok("I2 screen: the similarity stage finds a statistics project that no title pattern matches",
       be["backend"] == "tfidf-stdlib" and sc["P5"]["candidate"] and not sc["P5"]["statistics"] and not sc["P3"]["candidate"]
       and sc["P5"]["screen"]["score"] >= be["threshold"] and not sc["P6"]["has_text"],
       str({k: v["screen"]["score"] for k, v in sc.items()}))
    rec = ops.screen_record(sp, be, "XX")
    ok("I2 screen: projects with no text are listed for document reading", [t["id"] for t in rec["to_read"]] == ["P2", "P5", "P6"]
       and rec["to_read"][-1]["why"] == "no text in the API")
    vd = ops.load_verdicts(FX / "wb_verdicts.json")
    ops.apply_verdicts(sp, vd)
    ok("I2 verdicts: a document reading overrides the pattern label (P2 none, P5 statistics)",
       sc["P2"]["data_component"] == [] and sc["P5"]["statistics"] == ["document: statistics"]
       and ops.grade_i2(sp, "2026-12-20") == "pass")
    bad0 = ops.check_passages(vd, FX.parent / "x")
    vd2 = json.loads(json.dumps(vd))
    vd2["P5"][0]["passage"] = "finance the statistics office to run a census"
    ok("I2 verdicts: a quoted passage is checked against the stored document", bad0 == []
       and ops.check_passages(vd2, FX.parent / "x") == [{"id": "P5", "problem": "passage not found in stored document"}])
    fresh = ops.wb_classify(ops.wb_projects_from(json.loads((FX / "wb_screen_projects.json").read_text())))
    ops.screen_projects(fresh)
    for p in fresh:  # score only, so the cutoff alone decides
        p["statistics"], p["data_component"] = [], []
    cal = ops.calibrate(fresh, {"P2": 1, "P3": 0, "P5": 1}, [0.1, 0.3])
    ok("wbcalibrate: recall and precision by cutoff", [(r["selected"], r["recall"], r["precision"]) for r in cal["rows"]] == [(2, 1.0, 1.0), (1, 0.5, 1.0)],
       str(cal["rows"]))
    by = ops.crs_parse_csv((FX / "crs_16062.csv").read_text())
    ok("I3 sums CRS 16062 commitments by donor and drops aggregates and disbursements",
       by == {"France": {2022: 0.5}, "United Kingdom": {2023: 1.2}, "EU Institutions": {2024: 2.0}}
       and ops.grade_i3(by, [2022, 2023, 2024]) == "pass" and ops.grade_i3({"France": {2022: 0.5}}, [2022, 2023, 2024]) == "partial"
       and ops.grade_i3({}, [2022, 2023, 2024]) == "fail", str(by))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run(TOOLS / "new_audit.py", "--iso3", "RWA", "--name", "National Institute of Statistics of Rwanda", "--short", "NISR",
            "--country", "Rwanda", "--url", "https://www.statistics.gov.rw", "--date", "2027-01-10", "--out", td)
        prof = td / "RWA-20270110" / "profile.json"
        code, out = run(TOOLS / "opscheck.py", "spi-standards", "--iso3", "RWA", "--csv", FX / "spi_standards_subset.csv",
                        "--url", ops.SPI_CSV, "--merge", prof)
        code2, out2 = run(TOOLS / "opscheck.py", "nsds", "--plan", "NSDS4", "--start", "2024-07-01", "--end", "2029-06-30",
                          "--audit-date", "2027-01-10", "--funded", "1", "--merge", prof)
        pp = ak.load_json(prof)
        c = {x["id"]: x for x in pp["checks"]}
        e = pp["evidence"][0]
        ok("opscheck merges T1 and I1 with stored copies, sha256 and a rerun block",
           code == 0 and code2 == 0 and c["T1"]["status"] == "partial" and c["I1"]["status"] == "pass"
           and e["sha256"] == ak.file_sha(FX / "spi_standards_subset.csv") and (prof.parent / e["snapshot_path"]).exists()
           and e["rerun"]["rule"].startswith("spec/checks.json T1") and "--merge" not in e["rerun"]["command"],
           f"T1 {c['T1']['status']}, I1 {c['I1']['status']}")
        errors, _ = validate.validate(pp, draft=True)
        ok("draft with 1.3 checks merged is valid", not errors, "; ".join(errors[:2]))
        code, out = run(TOOLS / "opscheck.py", "verify", prof)
        snap = prof.parent / pp["evidence"][0]["snapshot_path"]
        snap.write_text(snap.read_text() + "tampered\n")
        code2, out2 = run(TOOLS / "opscheck.py", "verify", prof)
        ok("verify: a reviewer's offline rerun matches, and an edited stored copy is caught",
           code == 0 and json.loads(out)["all_match"] and code2 == 1 and not json.loads(out2)["all_match"])
        snaps = prof.parent / "snapshots"
        i2row = lambda o: next(r for r in json.loads(o)["rows"] if r["check"] == "I2")  # noqa: E731
        shutil.copy(FX / "wb_doc_P5.txt", snaps / "wb_doc_P5.txt")
        vv = json.loads((FX / "wb_verdicts.json").read_text())
        vv["verdicts"][0]["doc_snapshot"] = "snapshots/wb_doc_P5.txt"
        (snaps / "i2-verdicts.json").write_text(json.dumps(vv))
        shutil.copy(FX / "wb_screen_projects.json", snaps / "wb_screen_projects.json")
        code, out = run(TOOLS / "opscheck.py", "wbprojects", "--iso2", "XX", "--audit-date", "2027-01-10", "--json",
                        snaps / "wb_screen_projects.json", "--verdicts", snaps / "i2-verdicts.json", "--merge", prof)
        c = {x["id"]: x for x in ak.load_json(prof)["checks"]}
        code2, out2 = run(TOOLS / "opscheck.py", "verify", prof)
        vv["verdicts"][0]["passage"] = "a passage that is not in the document"
        (snaps / "i2-verdicts.json").write_text(json.dumps(vv))
        code3, out3 = run(TOOLS / "opscheck.py", "verify", prof)
        ok("I2 merge with the screen: verify reruns stages 1 to 3 offline and catches an edited verdict file",
           code == 0 and c["I2"]["status"] == "pass" and c["I2"]["measurements"]["documents_read"] == ["P2", "P5"]
           and c["I2"]["measurements"]["not_read"] == ["P6"] and i2row(out2)["recomputed"] == "pass"
           and i2row(out2)["copies"] == "3/3 sha256 match" and i2row(out3)["recomputed"].startswith("error") and code3 == 1,
           f"{c['I2']['status']} {out2[-200:]} {out3[-200:]}")
        import combine as cmb
        import views as vw
        if not (base_path := KIT / "audits" / "RWA-20261217" / "profile.json").exists():
            skip("combine, report views and packet", "audits/RWA-20261217 is not in this copy")
        else:
            base = ak.load_json(base_path)
            cp = cmb.combine(base, ak.load_json(prof), headline="Combined test")
            cc = {x["id"]: x for x in cp["checks"]}
            e_i1 = cc["I1"]["evidence_ids"][0]
            ok("combine: earlier checks keep their run, new checks come from the later run, evidence is renumbered",
               len(cp["checks"]) == 49 and cc["C2"]["status"] == "fail" and cc["I2"]["status"] == "pass"
               and int(e_i1[1:]) > len(base["evidence"]) and next(e for e in cp["evidence"] if e["id"] == e_i1)["note"].startswith("From audit RWA-20270110")
               and [f["id"] for f in cp["findings"]] == [f"F{i + 1}" for i in range(len(cp["findings"]))]
               and not validate.validate(cp, draft=True)[0], "; ".join(validate.validate(cp, draft=True)[0][:2]))
            tv, iv = vw.apply_view(cp, "technical"), vw.apply_view(cp, "investment")
            ok("views: technical and investment split every check and finding with none lost or doubled",
               sorted(c["id"] for c in tv["checks"] + iv["checks"]) == sorted(c["id"] for c in cp["checks"])
               and len(tv["findings"]) + len(iv["findings"]) == len(cp["findings"])
               and {c["id"] for c in iv["checks"]} >= {"I1", "I2", "I3", "S1"} and {c["id"] for c in tv["checks"]} >= {"T1", "T5", "C1"}
               and all(i in {e["id"] for e in tv["evidence"]} for c in tv["checks"] for i in c.get("evidence_ids", [])))
            pk = vw.packet_data(cp, ak.offers())
            ok("packet: every non-strength finding gets a row with a planning point from I1",
               len(pk["rows"]) == sum(f["kind"] != "strength" for f in cp["findings"])
               and all(r["plan_point"] for r in pk["rows"]) and "NSDS4" in pk["timing"]
               and any(r["plan_point"].startswith("Now") for r in pk["rows"]), pk["timing"])
            cpath = prof.parent / "profile-combined.json"
            cpath.write_text(json.dumps(cp))
            code, out = run(TOOLS / "build.py", cpath, "--view", "all", "--out", td / "views", "--no-validate")
            pg = (td / "views" / "packet" / "static.html").read_text()
            ok("build --view all writes three reports; only the packet has the investment section and packet.md",
               code == 0 and 'id="packet"' in pg and 'id="packet"' not in (td / "views" / "technical" / "static.html").read_text()
               and (td / "views" / "packet" / "packet.md").exists() and not (td / "views" / "investment" / "packet.md").exists()
               and "#estate{display:none}" in (td / "views" / "investment" / "index.html").read_text(), out[-300:])
        pp = ak.load_json(prof)
        del pp["evidence"][0]["rerun"]
        errors, warnings = validate.validate(pp, draft=False)
        ok("R-EVID-8: a 1.3 check citing evidence without a rerun block fails final validation",
           any("R-EVID-8" in x and "T1" in x for x in errors))

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
