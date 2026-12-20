---
name: nso-audit-external-evidence
description: Stage 3 of an NSO pre-mission audit. Pulls the external scores for the office's country (World Bank SPI with pillars, history and peers; ODIN; IMF data standard; SDG 17.18.3 statistical plan funding; Oxford Insights AI readiness) through a fixed order of routes with fallbacks, and records source, edition, year, provenance and staleness. Use when an audit needs SPI or ODIN scores, or when a score could not be pulled and a fallback is needed.
---

# Stage 3: external scores

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Routes, in order, are in `KIT/spec/external_sources.json`. Try them in that order, record
every route tried as evidence (including failures), and stop at the first that answers. Never
type a score from memory. Every profile ends with an `spi` and an `odin` entry, even if the
value is null with provenance `not_retrieved` (rule R-SCORE).

## SPI (World Bank Statistical Performance Indicators)

```
python3 KIT/tools/fetch_external.py spi --iso3 <ISO3> --peers <ISO3,...> --merge audits/<id>/profile.json
```

The tool tries the World Bank API, then the SPI GitHub CSV (worldbank/SPI,
`03_output_data/SPI_index.csv`), records both, and writes overall score, five pillars,
history and peers. In December 2026 the API was refused by the sandbox proxy and the GitHub
CSV worked; values matched the WDI copy (South Africa 2024: 81.3).

If both fail, use route 3 by hand: the NADA training catalog connector (a copy of WDI),
series `IQ.SPI.OVRL`, provenance `secondary`. Then route 4, the office's own citation,
provenance `cited_by_nso`, checking the edition.

Peers: 4 to 6 countries from the same region and income group, chosen once per office and
kept for re-runs (they are stored in `nso.peer_iso3` by `new_audit.py`).

## ODIN (Open Data Watch)

The ODIN site needs JavaScript and did not load its data in the cloud browser for any of the
four hand-run audits. Try the bulk download, then Open Data Watch posts on the latest edition,
then the office's own citation (check the edition; NISR cited ODIN 2020 when 2024/25 was out).
If none works, `p.add_score("odin", "ODIN overall score", None, "score 0-100", None, "not_retrieved", [evidence of attempts], edition="ODIN 2024/25", note=...)`
and an `unverified` entry with the next step.

## Others

- **IMF data standard:** the country page on the IMF Dissemination Standards Bulletin Board:
  e-GDDS, SDDS or SDDS Plus, and whether the National Summary Data Page is live (feeds C1 too).
- **SDG 17.18.3:** `python3 KIT/tools/fetch_external.py sdg --iso3 <ISO3> --m49 <code> --merge ...`
  (UN SDG API). If refused, PARIS21 NSDS status page by hand.
- **PARIS21 SPEED (kit 1.1):** if the office has published its own SPEED AI-readiness
  self-assessment (on its site, in an annual report, or on a PARIS21 page about it), record the
  overall and pillar scores with source `paris21_speed`, provenance `cited_by_nso`, and the
  year. Never score SPEED yourself; the audit's crosswalk view (stage 3b) is a desk signal,
  not a SPEED score. If none is published, record nothing and let stage 3b raise it.
- **Oxford Insights Government AI Readiness Index:** latest report; national context only
  for dimensions 1.1 and 1.6; confirm licence before reuse.

## Recording rules

- Source, edition where there is one, year, provenance (`primary`, `secondary`, `cited_by_nso`, `not_retrieved`).
- `stale` is true when the year is more than two years before the audit year; `derive.py`
  sets it, `validate.py` checks it.
- When the office cites an older edition than the latest, flag it for an inconsistency finding.
- Do not test which hosts the network allows. Use the listed routes; if a route is refused,
  record it and move on.
