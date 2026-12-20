---
name: nso-audit-operations
description: Stage 2e of an NSO pre-mission audit (kit 1.3). Runs the eight operational checks that inform standards adoption, tools and investment - T1 standards and methods (SPI 5.2), T2 IMF data standard and NSDP, T3 SDMX publication and DSD alignment, T4 classification versions, T5 platform lifecycle, I1 statistics plan (NSDS) cycle, I2 World Bank financing for statistics, I3 donor financing (CRS 16062) - and saves every source so a reviewer can rerun each check and get the same status. Use when running or redoing these checks, or when asked which standards an office uses, whether it publishes SDMX, whether its platforms are supported, when its NSDS ends, or who finances its statistics.
---

# Stage 2e: standards, tools and investment (T1 to T5, I1 to I3)

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

These checks turn public evidence into operational openings: which standard to support next,
which platform to migrate, when a statistics plan can absorb support, and whether financing is
in place. Source of truth: `KIT/spec/checks.json` (`since: 1.3`), reference tables
`KIT/spec/standards.json` and `KIT/spec/platforms.json`, tool `KIT/tools/opscheck.py`.

## The evidence rule that makes these checks reviewable (R-EVID-8)

Every evidence record a 1.3 check cites carries a `rerun` block (the command or the steps, the
rule applied, the values extracted), and at least one cited record keeps a stored copy in
`snapshots/` with its sha256. `opscheck.py` writes these for you when you pass `--merge`. For a
page you read by hand or in the cloud browser, save the passages you rely on to a text file in
`snapshots/`, then add the record with `Profile.add_evidence(..., snapshot_path=, sha256=)` and
set `rerun` yourself. A reviewer then runs:

```bash
python3 KIT/tools/opscheck.py verify KIT/audits/<id>/profile.json --markdown
```

which rechecks every stored copy's sha256 and recomputes each grade offline.

## Before you start

- The profile is kit 1.3 (`audit.kit_version`). Older profiles have none of these checks; do
  not add them. Start a new 1.3 audit instead (rules §1).
- Stage 1 has run, so the estate (portals, roles, platform fingerprints) is known: T5 reads it.
- Public sources only. Never sign in or submit a form.

## Order

1. **T1** `python3 KIT/tools/opscheck.py spi-standards --iso3 ISO3 --merge PROFILE` (add `--csv`
   for a saved SPI file). Then, for each item scored 0 or 0.5, look for the office's own
   statement (the CPI reference period in the latest CPI release, the GDP base year in the
   latest GDP release). Where the office contradicts the SPI, keep both and write an
   inconsistency finding; never change the SPI value.
2. **T2** Open the NSDP (from the office's data portals page or the IMF bulletin board). Save
   what it shows. `opscheck.py t2 --spi <SPI.D2.1.GDDS> --nsdp-url URL --nsdp-loads yes|no
   --nsdp-current yes|no --nsdp-sdmx yes|no --sdds-plan "..." --evidence E.. --merge PROFILE`.
3. **T3** Find SDMX: `/rest/dataflow` on each portal host, the NSDP, the SDG platform (an Open
   SDG build's `config_data.yml` names its SDMX inputs and DSD file). Save each structure
   message and run `opscheck.py sdmx FILE ... [--service] [--third-party] --merge PROFILE`.
   `--service` only when a live SDMX service run by the office answered.
4. **T4** Save the classification passages of the LFS codebook, the latest CPI release and the
   latest GDP release as text in `snapshots/`, then `opscheck.py classif --domain labour=FILE
   --domain prices=FILE --domain national_accounts=FILE [--partial DOMAIN] --merge PROFILE`.
   Do not scan code lists copied from a global DSD: they list every version allowed.
5. **T5** `opscheck.py lifecycle PROFILE --merge`. Confirm unknown platforms by hand; leave them
   unknown rather than guess.
6. **I1** Quote the plan's period, then `opscheck.py nsds --plan NAME --start --end --audit-date
   [--funded 1|0] [--midterm DATE] --evidence E.. --merge PROFILE`. Leave `--funded` out unless a
   published source says the plan is funded (SDG 17.18.3, the plan's own budget chapter).
7. **I2** runs in three stages, so it stays cheap as the number of projects grows.
   (1) `opscheck.py wbprojects --iso2 CC --audit-date DATE --screen-out /tmp/screen.json`. If the
   API is refused, open the same queries (status Active, then Pipeline, with `fl=id,pdo`) in the
   cloud browser, save what it shows as JSON with the objective and abstract, and pass `--json`.
   Say in the file that it is a copy. (2) The tool scores every project against fixed seed
   descriptions and lists `to_read`: the candidates above the cutoff or matching a pattern, and
   projects with no text. (3) For each one, find the appraisal or program document with the
   documents API, read it, and write one verdict per document (statistics, data_component or
   none) with an exact quoted passage, where it is, the amount, and whether the office is named.
   Reuse a verdict already in an earlier audit's file for the same document. Then rerun with
   `--verdicts FILE --merge PROFILE`. Read nothing below the cutoff, and never upgrade a verdict
   from memory: the passage must be in the document.
8. **I3** `opscheck.py crs --iso3 ISO3 --merge PROFILE`; if refused, download the CRS extract
   for the recipient and purpose 16062 by hand and pass `--csv`. If nothing can be read, the
   check is could-not-check with the routes tried.

## Gate

`derive.py`, then `validate.py --draft`: T1 to T5 and I1 to I3 are not `not_run`, no R-EVID-8
warning, and `opscheck.py verify` reports every check matching.

## Findings and offers

Status describes the state of the system, not the office's effort: an investment check that
fails means no financing was found, which is an opening, not a fault. Each finding names one
concrete offer: the item's offer in `spec/standards.json` for T1, an SDMX service for T3,
platform migration (component 7) for T5, support timed to the NSDS mid-term or next design
(component 4) for I1, and a financing conversation at the mission (component 0) for I2 and I3.
Mission questions MQ28 to MQ31 in the bank cover what the desk cannot see.
