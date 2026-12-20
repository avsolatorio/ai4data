---
name: nso-audit-data-trust
description: Stage 2c of an NSO pre-mission audit (kit 1.1, C7 from 1.2). Runs the five data-product checks drawn from the CCSA AI-ready official statistics recommendations, PARIS21 SPEED and the AI4Data AI-ready data framework - C5 languages, C6 data-use statistics, C7 local-language catalog search, Q5 quality information and corrections, Q6 versions and change logs - so an agent can tell whether a figure can be traced, trusted and found in the country's languages. Use when running or redoing these checks, or when asked whether an office publishes quality notes, corrections, versions, usage figures or multilingual metadata, or whether catalog search works in Kinyarwanda, Amharic, Twi, isiZulu or another national language.
---

# Stage 2c: trust and reach of the data (C5, C6, C7, Q5, Q6)

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

These checks ask what an AI agent needs besides an API: which version a number came from,
what is known to be wrong with it, whether it was corrected, and whether people can find it
in their own language. Source of truth: `KIT/spec/checks.json` (`since: 1.1`, and C7 `since: 1.2`).

## Before you start

- Stage 1 is done; C2, M2, A1, A2, A3 and Q4 have run. Reuse their flagship records (latest
  census, labour force survey, household survey, CPI) and API calls; do not pick new ones.
- The profile is kit 1.1 or later. A 1.0 profile has no C5, C6, Q5, Q6; a 1.1 profile has no C7.
  Never add a check to an older profile.

## Order and method

1. **Q6 versions and change logs** (M then L): on the four flagship records note version or
   vintage and last-updated date; look for a data or API change log, archived earlier releases
   or a vintage database for one headline series, a version parameter in the API docs from A3,
   and update notifications (RSS, alerts). Machine evidence first: keep the API response.
2. **Q5 quality information and corrections** (M then L): quality framework, quality reports
   or indicators for two headline series, observation status flags in one API response or
   table from A1 or A2 (provisional, estimated, break), an errata or corrections page, and a
   channel to report errors or misuse. Record the latest correction date if any.
3. **C6 data-use statistics** (M then L): counters on the flagship records (NADA shows views
   and downloads), usage figures in the annual report or dissemination pages, API usage, user
   survey. Note the period the figures cover.
4. **C5 languages** (M then L): national languages from scoping (`nso.languages`) plus any the
   constitution names; languages each portal offers; whether flagship titles and descriptions
   exist in each language; then two C2 queries translated into a second language, top-five hits
   recorded the same way as `protocols/c2-search-test.md`. A one-language country passes when
   everything is in that language. In a 1.2 profile run C7 first and take this result from it.
5. **C7 local-language catalog search** (kit 1.2; M, L, H), with
   `KIT/protocols/c7-local-language-search.md`: up to four national languages other than the
   catalog's working language; the eight fixed C2 concepts in each, in their own script and
   accents, translated from the office's own words first and with the source recorded; queries
   1 and 8 also as accent-free and decomposed-Unicode variants. Commands:
   `python3 KIT/tools/langsearch.py plan --queries queries.json --out run.json`, then
   `langsearch.py nada --base <NADA root>/index.php --run run.json` for a NADA catalog (or fill
   the rows by hand from the cloud browser), mark each `hit`, then
   `langsearch.py grade --run run.json --merge audits/<id>/profile.json --portal P<n>`.
   Any model-translated query makes the check `needs_review` for a speaker of the language.
   For every language under the pass bar, say whether the catalog has no metadata in that
   language or the search fails on text it holds: the fixes differ.

Apply the status rules literally; between two statuses take the lower and say why. L readings
get the second pass on the quote alone.

## Gate

`derive.py`, then `validate.py --draft`: C5, C6, Q5, Q6 (and C7 in a 1.2 profile) are not `not_run`; each pass,
partial or fail has evidence; could-not-check items are in `unverified`.

## AI4Data materials

Cite from `KIT/spec/ai4data_resources.json`: cookbook chapter 5 Trust (Q5, Q6), the Anomaly
Detection workstream (Q5), chapter 7 Monitor use and the Monitoring of Data Use workstream
(C6), chapter 4 Ask and Efficient and Inclusive AI Applications (C5, C7), chapter 6 Evaluate and
Data Discoverability (C7).
