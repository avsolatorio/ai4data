# How to run a pre-mission audit with the kit

About half a day of agent time and an hour of staff review per office. `KIT` is the kit
folder. Read `spec/rules.md` once before your first audit.

## 0. Before you start

- Run `python3 KIT/tools/selftest.py`. It should end "52 of 52 passed" in this copy (tests that need the Stats SA sample or country audits are skipped).
- Pick 4 to 6 peer countries (same region and income group). Keep them for every re-run of the
  same office so SPI comparisons line up.
- Look up the country's UN M49 code (for SDG 17.18.3).

## 1. Start the audit

```bash
python3 KIT/tools/new_audit.py --iso3 RWA --name "National Institute of Statistics of Rwanda" \
    --short NISR --country Rwanda --url https://www.statistics.gov.rw --region "Sub-Saharan Africa" \
    --m49 646 --languages en,fr,rw --peers KEN,UGA,TZA,GHA,SEN --out KIT/audits
```

This makes `audits/RWA-YYYYMMDD/` with `profile.json` (49 checks marked not run),
`run-log.md` and `snapshots/`. Keep notes in the run log as you go.

## 2. Map the office's portals (skill: nso-audit-scoping)

```bash
python3 KIT/tools/probe.py https://www.statistics.gov.rw --api --links 50 \
    --snapshots KIT/audits/RWA-YYYYMMDD/snapshots --merge KIT/audits/RWA-YYYYMMDD/profile.json
```

Then follow links to every data portal (microdata catalog, data portal, SDG platform, GIS,
release calendar), probe each host the network allows, and record each portal. Stop when the
main site, linked subdomains and two web searches show nothing new. Set check C1.

If the network or the cloud browser cannot reach a site, record could-not-check with the
error. Never record it as missing.

## 3. Run the checks (skills: nso-audit-checks, then nso-audit-governance-signals, nso-audit-data-trust and nso-audit-reach)

Work through `CHECKLIST.md`. Machine results from the probe first (C3, A1, A3, G1, G2, S4),
then the measured checks (C2 with `protocols/c2-search-test.md`, Q2, M2, M3), then the
reading checks with their second pass, then G3 with `protocols/g3-answer-test.md` if public
assistants are available. Then the nine 1.1 checks: S10, S9, S8, S11, S12 (governance and AI use)
and Q6, Q5, C6, C5, C7 (trust and reach of the data). C7, added in 1.2, repeats part of C2 in
the national languages: follow `protocols/c7-local-language-search.md` and use
`tools/langsearch.py plan`, `nada` (for a NADA catalog) and `grade --merge`. Last, the four other
1.2 checks on who the data reach: Q7 disaggregation (`protocols/q7-disaggregation.md`,
`tools/disagg.py`), M5 area codes and boundaries (`protocols/m5-area-codes-and-boundaries.md`,
`tools/geojoin.py`), S13 accessibility and S14 low bandwidth (`protocols/s13-accessibility.md`,
`protocols/s14-low-bandwidth.md`, `tools/pagecheck.py`).

Record each with the helpers in `tools/auditkit.py` (`Profile.add_evidence`,
`Profile.set_check`, `Profile.add_unverified`). After the checks:

```bash
python3 KIT/tools/derive.py   KIT/audits/RWA-YYYYMMDD/profile.json
python3 KIT/tools/validate.py KIT/audits/RWA-YYYYMMDD/profile.json --draft
```

## 3b. Standards, tools and investment (skill: nso-audit-operations, kit 1.3)

```bash
python3 KIT/tools/opscheck.py spi-standards --iso3 RWA --merge KIT/audits/RWA-YYYYMMDD/profile.json
python3 KIT/tools/opscheck.py t2 --spi 0.5 --nsdp-url URL --nsdp-loads yes|no --evidence E.. --merge ...
python3 KIT/tools/opscheck.py sdmx snapshots/dsd.xml [--service] --merge ...
python3 KIT/tools/opscheck.py classif --domain labour=FILE --domain prices=FILE --domain national_accounts=FILE --merge ...
python3 KIT/tools/opscheck.py lifecycle KIT/audits/RWA-YYYYMMDD/profile.json --merge
python3 KIT/tools/opscheck.py nsds --plan NSDS4 --start 2024-07-01 --end 2029-06-30 --audit-date YYYY-MM-DD --merge ...
python3 KIT/tools/opscheck.py wbprojects --iso2 RW --audit-date YYYY-MM-DD --screen-out screen.json   # stages 1-2: lists to_read
python3 KIT/tools/opscheck.py wbprojects --iso2 RW --audit-date YYYY-MM-DD --verdicts snapshots/i2-verdicts.json --merge ...   # after stage 3
python3 KIT/tools/opscheck.py wbcalibrate --json snapshots/wb-projects.json --labels labels.csv --markdown   # check the cutoff
python3 KIT/tools/opscheck.py crs --iso3 RWA [--csv FILE] --merge ...
python3 KIT/tools/opscheck.py verify KIT/audits/RWA-YYYYMMDD/profile.json --markdown
```

Every source behind these checks is stored in `snapshots/` with its sha256, and each evidence
record says how to rerun it (rule R-EVID-8). Save hand-read passages to a text file in
`snapshots/` before you cite them. `verify` must report every check matching before stage 4.

## 4. External scores (skill: nso-audit-external-evidence)

```bash
python3 KIT/tools/fetch_external.py spi --iso3 RWA --peers KEN,UGA,TZA,GHA,SEN --merge KIT/audits/RWA-YYYYMMDD/profile.json
python3 KIT/tools/fetch_external.py sdg --iso3 RWA --m49 646 --merge KIT/audits/RWA-YYYYMMDD/profile.json
```

ODIN, the IMF data standard and Oxford Insights are read by hand from the routes in
`spec/external_sources.json`. If a score cannot be found, record it as not retrieved, with
what was tried. If the office has published its own PARIS21 SPEED self-assessment, record it
as `paris21_speed` (route 3 of `paris21`).

## 4b. Framework crosswalk (skill: nso-audit-framework-crosswalk)

```bash
python3 KIT/tools/crosswalk.py KIT/audits/RWA-YYYYMMDD/profile.json > KIT/audits/RWA-YYYYMMDD/crosswalk.md
```

This shows the audit item by item for SPEED, the CCSA recommendations and the other
frameworks, lists mission questions from the bank that fit the gaps, and lists the AI4Data
materials for each failed or partial check. Signals are desk signals, never SPEED scores.

## 5. Findings, offers and questions (skill: nso-audit-findings)

Write 8 to 14 findings from the records: what we saw, what we recommend, which support
component fits and which AI4Data material helps. Then the 12 dimension headlines, 4 to 12
mission questions (start from the bank and the crosswalk), the unverified
list, and the audit headline and lede. Validate in draft mode again.

## 6. Build and check (skill: nso-audit-build-qa)

```bash
python3 KIT/tools/derive.py   KIT/audits/RWA-YYYYMMDD/profile.json
python3 KIT/tools/validate.py KIT/audits/RWA-YYYYMMDD/profile.json
python3 KIT/tools/build.py    KIT/audits/RWA-YYYYMMDD/profile.json --out KIT/audits/RWA-YYYYMMDD/build --pdf
```

`build/` then holds `index.html` (interactive), `static.html` (no JavaScript: opens in phone
file previews and prints well), `bundle.json`, `manifest.json` and `report.pdf`. Work through
the QA list in the build skill. Publish `index.html` privately.

For the two audiences, add `--view all --out KIT/audits/RWA-YYYYMMDD/reports`: `technical/`
(AI for Data - Data for AI support), `investment/` (investment and institutional readiness)
and `packet/` (both, with the operational investment section and `packet.md`). If the checks
came from two runs, join them first with `tools/combine.py` (see the README).

## 7. Staff review

Staff read the page and set each finding's review status (approved, edited, dropped), confirm
every check marked for review, then set the audit's `review_status` to approved and
`operator` to their name, and rebuild. Only staff decide whether anything goes to the office.

## Re-running an office

Start a new audit id; never edit an old profile. Then compare:

```bash
python3 KIT/tools/compare.py KIT/audits/RWA-20261214/profile.json KIT/audits/RWA-20270301/profile.json --markdown
```

For each check that moved, the run log says whether the office changed, the network let you
see more or less, or the judgement differed. Judgement differences are the cue to tighten a
rule in `spec/checks.json` (then run `tools/make_checklist.py`).

## Using the skills with an agent

Copy the eleven folders in `skills/` into the agent's skills folder, or point the agent at
`KIT/skills/nso-audit-orchestrator/SKILL.md` and ask it to audit an office. The orchestrator
calls the stage skills in order and stops at each gate until `validate.py` is clean.

## Changing the kit

- Change checks only in `spec/checks.json`; regenerate `CHECKLIST.md`; bump `spec_version`.
  A new check gets `since` set to the new kit version, so older profiles stay valid; add it to
  `CHECK_ORDER` in `tools/auditkit.py`, the id pattern in `spec/profile.schema.json`, and the
  frameworks and resources files; then `tools/crosswalk.py --validate` and `--docs`.
- Change the page only in `template/report.html` or `tools/static_report.py`; then
  `selftest.py` will show the Stats SA rebuild no longer matches, which is expected. Record
  the new hash in `samples/ZAF-20261216/expected.json` once staff have looked at the result.
- Keep the kit in one private place; the framework is not public.
