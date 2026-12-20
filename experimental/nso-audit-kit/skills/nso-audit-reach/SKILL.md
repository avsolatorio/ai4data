---
name: nso-audit-reach
description: Stage 2d of an NSO pre-mission audit (kit 1.2). Runs the four checks on who the office's data reach - Q7 disaggregation by sex, age and region, M5 area codes and official boundaries that join to the data, S13 accessibility of the main pages, S14 low-bandwidth use - so an agent can tell whether figures can be broken down, mapped and used by people on slow phones or with disabilities. Use when running or redoing these checks, or when asked whether an office publishes breakdowns by group, boundary files that match its tables, accessible pages or a site that works on a slow mobile connection.
---

# Stage 2d: who the data reach (Q7, M5, S13, S14)

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Leave-no-one-behind questions depend on these four: a figure that cannot be broken down by
group, joined to a map, read with a screen reader or loaded on a 3G phone does not reach the
people it is about. Source of truth: `KIT/spec/checks.json` (`since: 1.2`).

## Before you start

- The profile is kit 1.2 (`audit.kit_version`). Profiles made with kit 1.0 or 1.1 have none of
  these checks; do not add them. Start a new 1.2 audit instead (rules §1).
- Stage 2 has run, so the portals (P1..), the indicator platform and its API (A1) and the
  data catalog are known. Use only public pages; never sign in or submit a form.

## Order

1. **Q7 disaggregation** (M, L), with `KIT/protocols/q7-disaggregation.md`. Six fixed
   indicators; for each, mark sex, age and region as `machine`, `pdf_only` or `none`, with the
   URL that shows it. Then `python3 KIT/tools/disagg.py matrix.json` for the counts and status.
2. **M5 area codes and boundaries** (M, L), with `KIT/protocols/m5-area-codes-and-boundaries.md`.
   Find whether regional tables carry area codes and where official boundaries come from
   (the office, the national mapping agency, a third party, none). Where both a table and a
   boundary file can be downloaded, run the join test:
   `python3 KIT/tools/geojoin.py --table t.csv --table-col CODE --boundary b.geojson --prop PCODE`
   (add `--names` when only names exist), then `geojoin.py --grade ...` with what you found.
3. **S13 accessibility** (M, L), with `KIT/protocols/s13-accessibility.md`. Three pages: home,
   the main data page and the catalog search page. `python3 KIT/tools/pagecheck.py a11y URL ...`
   (or a saved copy from the cloud browser when content is built with JavaScript), check by hand
   that search works with the keyboard and that charts have a table or text alternative, then
   `pagecheck.py a11y-grade --pages a11y.json --chart-alternative yes|no --keyboard-search yes|no`.
4. **S14 low bandwidth** (M, L), with `KIT/protocols/s14-low-bandwidth.md`. Same three pages:
   `python3 KIT/tools/pagecheck.py weight URL ...`, note whether download sizes are shown and
   whether a lighter option exists (text version, CSV beside the dashboard), then
   `pagecheck.py weight-grade --pages weight.json --size-shown yes|no --lighter-option yes|no`.

Record each with the `Profile` helpers in `KIT/tools/auditkit.py`, with the tool's JSON as
`measurements` and one evidence record per page or file. A page that will not load from the
sandbox is could-not-check, never a fail (rule 2.5); try the cloud browser first.

## Gate

`derive.py`, then `validate.py --draft`: Q7, M5, S13 and S14 are not `not_run`.

## What is a finding and what is a mission question

| You found | Record |
|---|---|
| Breakdowns only in PDF tables | Q7 `partial`; a finding on machine-readable breakdowns |
| Regional tables with names but no codes | M5 `partial` at best; bank MQ26 |
| Boundaries only from a third party (GADM, OCHA) | M5 `partial`; ask who keeps the official set (MQ26) |
| Charts with no table or text alternative | S13 counts it as one failed criterion |
| A home page over 5 MB or over 30 s on the slow profile | S14 `fail` |
| Accessibility or low-bandwidth policy unclear | bank MQ27 |

## AI4Data materials

Efficient and Inclusive AI Applications (Q7, S13, S14), the AI-ready data framework (Q7, M5),
cookbook chapter 3 Understand (Q7, M5), the cookbook's standards notes (M5), chapter 4 Ask (S13)
and chapter 2 Retrieve (S14), and A modern statistical office (S13, S14). Links are in `KIT/spec/ai4data_resources.json` under `by_check`.
