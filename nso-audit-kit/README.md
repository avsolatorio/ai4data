# NSO pre-mission audit kit

Version 1.2, 18 December 2026 (1.1 was 17 December, 1.0 was 16 December 2026). The 12 dimensions follow the
WBG AI-Readiness Assessment Framework for NSOs, shown on the AI4Data site's
[AI-readiness assessment](https://worldbank.github.io/ai4data/ai-readiness-assessment) page.
Audit pages and profiles are private until staff decide.

The kit turns a pre-mission desk audit of a national statistical office into a fixed,
repeatable procedure: the same 41 checks with written pass rules, the same evidence format,
the same external-score routes, the same finding rules, and one command that builds the page.
Two runs on the same office give profiles that `tools/compare.py` can line up check by check.

It packages what four hand-run pilot audits did in December 2026, and the kit's design notes.

### What changed in 1.2

Version 1.2 adds five checks on who the office's data reach. C7, local-language catalog search: up to four national languages other
than the catalog's working language, eight fixed queries each (from C2), in their own scripts
and with their accents, plus decomposed-Unicode and accent-free variants, and a test that the
query is not garbled on the results page. A failure records its cause: no metadata in that
language, or search that breaks on text the catalog holds. Protocol:
`protocols/c7-local-language-search.md`; tool: `tools/langsearch.py`; mission question MQ24.
Q7, disaggregation: six fixed indicators, each marked machine-readable, PDF only or absent by
sex, age and region (`protocols/q7-disaggregation.md`, `tools/disagg.py`, MQ25). M5, area codes
and boundaries: whether regional tables carry area codes and join to an official boundary file
(`protocols/m5-area-codes-and-boundaries.md`, `tools/geojoin.py`, MQ26). S13, accessibility, and
S14, low bandwidth: six accessibility criteria and the page weight and load time on a slow mobile
profile for the home, data and catalog search pages (`protocols/s13-accessibility.md`,
`protocols/s14-low-bandwidth.md`, `tools/pagecheck.py`, MQ27). Stage skill: `nso-audit-reach`.
The 36 checks of 1.1 keep their ids and rules. Profiles made with 1.0 and 1.1 stay valid and
rebuild byte for byte; they have none of the five. New audits get 41 checks.

### What changed in 1.1

Version 1.1 adds nine checks taken from published readiness frameworks (PARIS21 SPEED, the
CCSA paper on AI-ready official statistics, the AI4Data AI-ready data framework and cookbook):
C5 languages, C6 data-use statistics, Q5 quality information and corrections, Q6 versions and
change logs, S8 AI and data governance policies, S9 transparency of AI use, S10 AI work in
practice, S11 data access mandate, S12 open-source code. It also adds a crosswalk from each
framework to the checks, a bank of mission questions for what only the office can answer, and
links to AI4Data materials for each check. The 27 checks of 1.0 keep their ids and rules.
Profiles made with 1.0 stay valid with their 27 checks; new audits get 36.

## What is in it

| Path | What it is |
|---|---|
| `CHECKLIST.md` | The 41 checks for people to read, with framework items and AI4Data materials (generated from the spec) |
| `spec/checks.json` | The 41 checks (each marked with the kit version that added it): question, where to look, steps, pass/partial/fail/could-not-check rules, what to record |
| `spec/rules.md` | Evidence, confidence, severity, finding, scoring and review rules |
| `spec/profile.schema.json` | JSON Schema for an audit profile (the one file an audit produces) |
| `spec/dimensions.json`, `offers.json`, `enums.json` | The 12 dimensions, AI4Data support components 0 to 8, and every allowed value |
| `spec/external_sources.json` | SPI, ODIN, IMF, SDG 17.18.3, Oxford Insights, PARIS21 (including a published SPEED self-assessment): routes in order, with fallbacks |
| `spec/frameworks.json` | Seven readiness frameworks item by item, with what the 1.0, 1.1 and 1.2 checks cover and which mission questions fill the rest |
| `spec/mission_question_bank.json` | 27 mission questions for what a desk audit cannot see |
| `spec/ai4data_resources.json` | AI4Data pages (addresses opened 17 Dec 2026) and which checks each one helps with |
| `docs/CROSSWALK.md` | The framework crosswalk for people to read (generated) |
| `protocols/` | Fixed protocols for the catalog search test (C2), the local-language search test (C7), the AI answer test (G3), and the four reach checks (Q7, M5, S13, S14) |
| `skills/` | Ten Agent Skills: an orchestrator and one per stage |
| `template/report.html` | The page template for every audit |
| `tools/` | Scripts (Python 3, standard library; `jsonschema` used when installed) |
| `results/` | Where audits go, one folder per country and one per run. Ignored by git: country audits never go in the repository. See `results/README.md` |
| `samples/` | Not in the repository. A finished audit profile kept locally, with the hashes it must rebuild to; the self-test uses it when present |
| `tests/fixtures/` | A small SPI extract so the self-test runs offline |
| `docs/HOWTO.md` | Step-by-step guide for running an audit |

### Tools

| Script | Does |
|---|---|
| `new_audit.py` | Starts an audit folder with a draft profile (41 checks not run), run log and snapshots folder |
| `probe.py` | Polite machine checks on a host: robots.txt and AI agents, llms.txt, sitemap, platform fingerprint, JSON-LD, API endpoints, broken links; saves copies; merges evidence |
| `fetch_external.py` | SPI (World Bank API, then the SPI GitHub file) with pillars, history and peers; SDG 17.18.3 |
| `derive.py` | Recomputes counts, coverage and staleness from the records |
| `validate.py` | Schema plus about 40 rule checks; `--draft` while work is in progress |
| `build.py` | Profile to interactive page, no-JavaScript page, bundle, manifest; `--pdf` for a PDF |
| `compare.py` | Check-by-check comparison of two runs |
| `make_checklist.py` | Regenerates `CHECKLIST.md` from the spec |
| `crosswalk.py` | Checks the framework files, regenerates `docs/CROSSWALK.md`, and shows an audit through a framework's eyes |
| `langsearch.py` | C7: builds the query and variant plan, runs it on a NADA catalog, grades it and records it in the profile |
| `disagg.py` | Q7: counts the indicator by sex, age and region matrix and grades it |
| `geojoin.py` | M5: join test between a regional table and a boundary file, and the grade |
| `pagecheck.py` | S13 and S14: accessibility signals and page weight with a slow-mobile load estimate, and their grades |
| `selftest.py` | 53 offline tests, including the grading rules of the five 1.2 checks. 21 of them rebuild a finished audit byte for byte and need a local sample in `samples/`, and one checks the audits in `results/`; without those they are skipped, not failed |

## Quick start

```bash
KIT=nso-audit-kit                                    # path from the repository root
python3 $KIT/tools/selftest.py                      # "31 of 31 passed, 22 skipped" without a local sample; "53 of 53" with one
python3 $KIT/tools/new_audit.py --iso3 GHA --name "Ghana Statistical Service" --short GSS \
    --country Ghana --url https://statsghana.gov.gh --m49 288 --peers ZAF,KEN,NGA,RWA --out $KIT/results
# ... run the stages (see docs/HOWTO.md or skills/nso-audit-orchestrator/SKILL.md) ...
python3 $KIT/tools/derive.py   $KIT/results/GHA/GHA-20270110/profile.json
python3 $KIT/tools/validate.py $KIT/results/GHA/GHA-20270110/profile.json
python3 $KIT/tools/build.py    $KIT/results/GHA/GHA-20270110/profile.json --out $KIT/results/GHA/GHA-20270110/build
```

## What the kit makes repeatable, and what it cannot

Repeatable: which checks run, where to look, the pass rules, the measurement fields, the
query sets for C2 and G3, the evidence format, ids, ordering, derived counts, external-score
routes and staleness, the validation rules, and the page itself (the same profile always
builds the same bytes).

Not repeatable by nature, so the kit records rather than removes the variation:

- **The web changes.** Pages move and sites block clouds differently from day to day. Every
  evidence record has a date and a stored copy.
- **Reading checks (L)** use a language model; the second-pass rule and confidence levels
  limit drift, and `compare.py` shows where two runs disagree.
- **Staff judgement (H)**: severity, whether an error matters, what to raise at the mission.
  Every H check is flagged for review.
- **Finding wording** differs between runs even when the facts match.
- **G3 answers** change with each assistant version; the test records assistant and date.
- **PDF bytes** differ between builds (the HTML does not).

## Known limits (December 2026)

- From the sandbox, the proxy refused the World Bank API, UN SDG API, ODIN, the IMF bulletin
  board and several office sites. `fetch_external.py` falls back to the SPI GitHub file, which
  worked. ODIN did not load in the cloud browser in any of the pilot audits.
- `--pdf` uses pandoc and LibreOffice: readable, plain styling. Printing `static.html` from a
  browser gives a better PDF.
- Levels A to D are not assigned yet: audits run in findings-only mode until the levels are agreed.
