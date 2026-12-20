---
name: nso-audit-governance-signals
description: Stage 2b of an NSO pre-mission audit (kit 1.1). Runs the five institutional checks drawn from PARIS21 SPEED, the CCSA AI-ready official statistics recommendations and the AI4Data cookbook - S8 AI and data governance policies, S9 transparency of AI use, S10 AI work in practice, S11 data access mandate, S12 open-source code - from public evidence, and records what only the office can answer as mission questions. Use when running or redoing these checks, or when asked what an office has published about its own AI governance, AI use, data-access law or code.
---

# Stage 2b: governance and AI-use signals (S8 to S12)

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

These checks look at Pillar I from the outside. A desk audit sees what the office has
published, never how things work inside. Every result here is a **desk signal**: no level,
and anything about practice becomes a mission question, not a gap.

Source of truth: `KIT/spec/checks.json` (S8 to S12, `since: 1.1`). Rules: `KIT/spec/rules.md`.
Framework origin of each check: `KIT/spec/frameworks.json` and `KIT/docs/CROSSWALK.md`.

## Before you start

- Stage 1 is done and S1, S3, S6 and G1 have run: S11 reads the statistics law S3 found, S9
  needs what G1 found about chatbots, S12 uses partners from S6.
- The profile is kit 1.1 (`audit.kit_version`). A 1.0 profile has no S8 to S12; do not add them
  to it. Start a new 1.1 audit instead (rules §1).

## Order

1. **S10 AI work in practice** first. List every AI or ML project the office has made public:
   what it does, GSBPM phase, stage (idea, pilot, production) and source. Count production only
   when a regular release states that it uses the method. Method includes H: `needs_review=True`.
2. **S9 transparency of AI use** next, against what S10 and G1 found. If nothing uses AI, the
   status is `not_applicable` with that reason, plus a mission question (bank MQ02).
3. **S8 AI and data governance policies**: AI-use policy, ethics principles, governance body,
   DPIA or ethics procedure, data governance policy. Record each document with kind, title,
   date and status in `measurements.documents`.
4. **S11 data access mandate**: quote the section of the statistics law on access to
   administrative records and any mention of private or new data sources; list data-sharing
   agreements named publicly. Legal reading always gets `needs_review=True`.
5. **S12 open-source code**: find code accounts the office runs and confirm ownership (linked
   from its site or named in the README). Record repositories, latest commit date, licences and
   shared tools (SDMX, Open SDG, NADA, Survey Solutions, .Stat Suite). Use only public pages and
   the code host's public web pages; never sign in.

For each L check: quote the deciding passage in an evidence record, draft the status, then do
the **second pass** on the quote alone (rules §4).

## What is a fail and what is a mission question

| You found | Record |
|---|---|
| No policy page after the site search and a web search | S8 `fail` (absence is claimed only after the known paths, the site search and a web search) |
| A committee page, but nothing on whether it meets | S8 `partial` or `pass` by the rules; add bank MQ01 at stage 4 |
| AI used in a release with no word on the method | S9 `fail`; a gap finding, severity medium |
| Pilots in news items, none in production | S10 `partial`; bank MQ04, MQ05 |
| The law says nothing on administrative data | S11 `fail`, with the section quoted; bank MQ07 |
| Pages that would not load | `could_not_check`, never missing (rule 2.5) |

## Recording

```python
p = ak.Profile.load("audits/<id>/profile.json")
e = p.add_evidence("quote", "Statistics Act 2019, s. 24 Access to records", url, "live", quote="...")
p.set_check("S11", "pass", "Section 24 obliges public bodies to supply records; 6 agreements are listed.", "medium",
            [e], needs_review=True, measurements={"law_section": "s. 24", "admin_data_access": "explicit",
            "private_data_mentioned": False, "agreements_listed": True, "agreements": [...]})
p.save()
```

Use the `measurement_keys` from the spec exactly.

## Gate

`derive.py`, then `validate.py --draft`: S8 to S12 are not `not_run`, every H check has
`needs_review`, every could-not-check has an `unverified` entry.

## AI4Data materials

Point findings from these checks to: cookbook chapter 8 Govern (S8, S9), chapter 9 Sustain
and the worldbank/ai4data repository (S12), and "A modern statistical office" (S10). Addresses
are in `KIT/spec/ai4data_resources.json`; cite only those.
