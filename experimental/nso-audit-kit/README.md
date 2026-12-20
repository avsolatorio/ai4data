# NSO pre-mission audit kit

Version 1.3, 20 December 2026 (1.2 was 18 December, 1.1 was 17 December, 1.0 was 16 December 2026). This public copy holds the kit only: the country audits, the Stats SA sample profile and
their reports are internal drafts and are not included. Pages built with the kit carry a draft
banner and stay with the team until staff review them.

The kit turns a pre-mission desk audit of a national statistical office into a fixed,
repeatable procedure: the same 49 checks with written pass rules, the same evidence format,
the same external-score routes, the same finding rules, and one command that builds the page.
Two runs on the same office give profiles that `tools/compare.py` can line up check by check.

It packages what the four hand-run audits (NISR, SingStat, GSS, Stats SA) did, and the design
doc "Pre-mission NSO audit agent: design and NISR sample".

### What changed in 1.3

Version 1.3 adds eight operational checks whose findings point to capacity building, tools,
standards adoption and investment, and whose evidence an independent reviewer can rerun.
Standards and tools: T1 standards and methods in use (the ten SPI dimension 5.2 items, with an
offer for each item below full), T2 IMF data standard (e-GDDS, SDDS) and whether the NSDP loads,
T3 SDMX publication and whether each data structure matches a global DSD (by its dimensions),
T4 classification versions named in prices, labour and national accounts sources (current,
previous or superseded, from a dated table), T5 platform lifecycle (end-of-life platforms and
whether a live replacement holds the data). Investment: I1 where the statistics plan (NSDS) is
in its cycle (months left, mid-term point, next design window), I2 World Bank operations that
finance statistics or data systems and when they close (found with a three-stage screen: project
objectives from the API, a free similarity score against fixed seed descriptions, and a reading
of the appraisal document for candidates only, with the quoted passage kept for review), I3 donor commitments to statistical
capacity building (OECD CRS purpose 16062). One tool runs them all: `tools/opscheck.py`, with
reference tables `spec/standards.json` and `spec/platforms.json`, stage skill
`nso-audit-operations` and mission questions MQ28 to MQ31. New rule R-EVID-8: every record behind
a 1.3 check carries a `rerun` block and a stored copy with its sha256, and
`tools/opscheck.py verify PROFILE` rechecks the copies and recomputes every 1.3 grade offline.
The 41 checks of 1.2 keep their ids and rules; older profiles stay valid and rebuild byte for
byte. New audits get 49 checks. Capacity-building signals (job adverts, training records) were
left out: none was objective and rerunnable enough; the NSO readiness survey covers them.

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
The 36 checks of 1.1 keep their ids and rules. Profiles made with 1.0 (Ethiopia, the Stats SA
sample) and 1.1 (Rwanda, South Africa, Ghana, Singapore) stay valid and rebuild byte for byte;
they have none of the five. New audits get 41 checks.

### What changed in 1.1

Version 1.1 adds nine checks taken from published readiness frameworks (PARIS21 SPEED, the
CCSA paper on AI-ready official statistics, the AI4Data AI-ready data framework and cookbook):
C5 languages, C6 data-use statistics, Q5 quality information and corrections, Q6 versions and
change logs, S8 AI and data governance policies, S9 transparency of AI use, S10 AI work in
practice, S11 data access mandate, S12 open-source code. It also adds a crosswalk from each
framework to the checks, a bank of mission questions for what only the office can answer, and
links to AI4Data materials for each check. The 27 checks of 1.0 keep their ids and rules.
Profiles made with 1.0 (Stats SA, Ethiopia) stay valid with their 27 checks; new audits get 36.

## What is in it

| Path | What it is |
|---|---|
| `CHECKLIST.md` | The 49 checks for people to read, with framework items and AI4Data materials (generated from the spec) |
| `spec/checks.json` | The 49 checks (each marked with the kit version that added it): question, where to look, steps, pass/partial/fail/could-not-check rules, what to record |
| `spec/rules.md` | Evidence, confidence, severity, finding, scoring and review rules |
| `spec/profile.schema.json` | JSON Schema for an audit profile (the one file an audit produces) |
| `spec/dimensions.json`, `offers.json`, `enums.json` | The 12 dimensions, AI4Data support components 0 to 8, and every allowed value |
| `spec/external_sources.json` | SPI, ODIN, IMF, SDG 17.18.3, Oxford Insights, PARIS21 (including a published SPEED self-assessment): routes in order, with fallbacks |
| `spec/frameworks.json` | Seven readiness frameworks item by item, with what the 1.0, 1.1 and 1.2 checks cover and which mission questions fill the rest |
| `spec/mission_question_bank.json` | 31 mission questions for what a desk audit cannot see |
| `spec/ai4data_resources.json` | AI4Data pages (addresses opened 17 Dec 2026) and which checks each one helps with |
| `spec/standards.json`, `spec/platforms.json` | Kit 1.3 reference tables: SPI 5.2 items and their offers, global DSDs, classification versions (set 20 Dec 2026, review yearly), World Bank project patterns, CRS dataflow; platform lifecycle |
| `docs/CROSSWALK.md` | The framework crosswalk for people to read (generated) |
| `protocols/` | Fixed protocols for the catalog search test (C2), the local-language search test (C7), the AI answer test (G3), and the four reach checks (Q7, M5, S13, S14) |
| `skills/` | Eleven Agent Skills: an orchestrator and one per stage |
| `template/report.html` | The page template used by all four audits |
| `tools/` | Scripts (Python 3, standard library; `jsonschema` used when installed) |
| `tests/fixtures/` | Small SPI extracts, an SDMX structure, classification texts, World Bank and CRS samples, so the self-test runs offline |
| `docs/HOWTO.md` | Step-by-step guide for running an audit |

### Tools

| Script | Does |
|---|---|
| `new_audit.py` | Starts an audit folder with a draft profile (49 checks not run), run log and snapshots folder |
| `probe.py` | Polite machine checks on a host: robots.txt and AI agents, llms.txt, sitemap, platform fingerprint, JSON-LD, API endpoints, broken links; saves copies; merges evidence |
| `fetch_external.py` | SPI (World Bank API, then the SPI GitHub file) with pillars, history and peers; SDG 17.18.3 |
| `derive.py` | Recomputes counts, coverage and staleness from the records |
| `validate.py` | Schema plus about 40 rule checks; `--draft` while work is in progress |
| `build.py` | Profile to interactive page, no-JavaScript page, bundle, manifest; `--pdf` for a PDF; `--view technical, investment, packet or all` for the three report forms |
| `views.py` | The three report forms and the packet's investment section (used by `build.py`) |
| `combine.py` | Joins two audits of one office into one profile (for example kit 1.1 checks and the kit 1.3 add-on) |
| `compare.py` | Check-by-check comparison of two runs |
| `make_checklist.py` | Regenerates `CHECKLIST.md` from the spec |
| `crosswalk.py` | Checks the framework files, regenerates `docs/CROSSWALK.md`, and shows an audit through a framework's eyes |
| `langsearch.py` | C7: builds the query and variant plan, runs it on a NADA catalog, grades it and records it in the profile |
| `disagg.py` | Q7: counts the indicator by sex, age and region matrix and grades it |
| `geojoin.py` | M5: join test between a regional table and a boundary file, and the grade |
| `pagecheck.py` | S13 and S14: accessibility signals and page weight with a slow-mobile load estimate, and their grades |
| `opscheck.py` | Kit 1.3: T1 to T5 and I1 to I3 (SPI standards, IMF standard, SDMX and DSD alignment, classification versions, platform lifecycle, NSDS cycle, World Bank and CRS financing), each with stored copies and rerun blocks; `verify` for a reviewer's offline rerun |
| `selftest.py` | Offline tests of the grading rules, tools and page builder; the tests that need the Stats SA sample or country audits are skipped in this copy |

## Quick start

```bash
KIT=experimental/nso-audit-kit
python3 $KIT/tools/selftest.py                      # should end "52 of 52 passed", with 3 SKIP lines
python3 $KIT/tools/new_audit.py --iso3 GHA --name "Ghana Statistical Service" --short GSS \
    --country Ghana --url https://statsghana.gov.gh --m49 288 --peers ZAF,KEN,NGA,RWA --out $KIT/audits
# ... run the stages (see docs/HOWTO.md or skills/nso-audit-orchestrator/SKILL.md) ...
python3 $KIT/tools/derive.py   $KIT/audits/GHA-20270110/profile.json
python3 $KIT/tools/validate.py $KIT/audits/GHA-20270110/profile.json
python3 $KIT/tools/build.py    $KIT/audits/GHA-20270110/profile.json --out $KIT/audits/GHA-20270110/build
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

## Three report forms (kit 1.3)

`build.py --view` gives the same profile in three forms, split by framework dimension
(`spec/views.json`); nothing is re-graded:

- `--view technical`: technical assessment for AI for Data - Data for AI support. Dimensions
  1.4 and 2.1 to 2.6: platforms, metadata and standards, quality, catalog, API and SDMX, AI
  access, licences.
- `--view investment`: investment and institutional readiness. Dimensions 1.1, 1.2, 1.3, 1.5
  and 1.6: strategy, law, skills, the statistics plan's cycle (I1), and World Bank (I2) and
  donor (I3) financing. The portals section is hidden.
- `--view packet`: the operational investment packet. Both forms in one page, plus a section
  that lines up every gap with its fix, size, support offer, where it fits in the statistics
  plan (quick fixes now; projects at the mid-term review when it is within six months,
  otherwise the next plan; programmes at the next plan's design) and the financing found by
  I2 and I3. It also writes `packet.md` for briefings.
- `--view all` writes the three into subfolders of `--out`. The default (`full`) is unchanged.

To report on checks run in two audits (for example kit 1.1 and the kit 1.3 add-on), join them
first with `tools/combine.py --base OLD --add NEW --out profile-combined.json`. Each check keeps
the status and evidence of the run that made it; `--supersede OLD=NEW` drops an older finding
that a newer one replaces.

## Known limits (December 2026)

- From the sandbox, the proxy refused the World Bank API, UN SDG API, ODIN, the IMF bulletin
  board and several office sites. `fetch_external.py` falls back to the SPI GitHub file, which
  worked. ODIN did not load in the cloud browser for any of the four audits.
- `--pdf` uses pandoc and LibreOffice: readable, plain styling. Printing `static.html` from a
  browser gives a better PDF.
- Levels A to D are not assigned while Decision 1 in the design doc is open (findings only).
- Kit 1.3, tested on Rwanda on 20 Dec 2026: the sandbox shell reached only raw.githubusercontent.com
  (the SPI file, SDG repositories). The World Bank projects API and the OECD SDMX structure service
  answered in the cloud browser, so their responses were transcribed, not downloaded. OECD CRS data
  queries were refused, so I3 has not yet been graded from live data; `opscheck.py crs --csv` takes
  a hand-downloaded extract. The classification version table and the platform table carry the
  date they were set and need a yearly review.
- The I2 project screen's cutoff (0.12, stdlib TF-IDF) was set on Rwanda's 49 projects, where
  only 2 finance data systems; it needs a staff-labelled set from several countries
  (`opscheck.py wbcalibrate`). Hugging Face was blocked in the sandbox, so the neural backend
  (`--vectors`) is built and tested with a fixture but has not been run on a real model. Stage 3
  readings in Rwanda were made through a web reader that returns short quotes, so the documents
  were not stored and their passages are not yet checked by `verify`; they are marked needs_review.
