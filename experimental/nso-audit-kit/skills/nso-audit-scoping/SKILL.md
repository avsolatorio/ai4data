---
name: nso-audit-scoping
description: Stage 1 of an NSO pre-mission audit. Maps the statistics office's public digital estate (main site, microdata catalog, data portals, SDG platform, GIS, release calendar, APIs) and records each portal with role, status, software and evidence. Use when starting an NSO audit, when asked which portals or data platforms an office runs, or when the orchestrator reaches scoping.
---

# Stage 1: scope the office and its portals

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Inputs: the audit folder made by `tools/new_audit.py`. Output: `estate` entries (P1..Pn) and
their evidence in the profile, plus check C1. Read `KIT/spec/checks.json` entry C1 first.

## Steps

1. **Office facts.** Fill `nso` in the profile from the office's own about page: official name,
   short name, main URL, languages, legal basis if stated. Quote the page.
2. **Probe the main site.** `python3 KIT/tools/probe.py <main url> --api --links 50 --snapshots audits/<id>/snapshots --merge audits/<id>/profile.json`.
   If the network refuses the host, say so in the run log and read the pages in the cloud browser
   instead. Do not hunt for other hosts or routes around a refusal.
3. **Find the portals.** Work through `where_to_look` for C1 in order:
   navigation and footer; data, statistics, portals, open data, services pages; the known
   subdomains (microdata., nada., catalog., data., statsbank., dataportal., sdg., gis.,
   opendata., api., dashboard.) only where a page links to them or a search shows them;
   Open SDG on GitHub Pages; ArcGIS Hub; Open Data for Africa / Knoema; the National Summary
   Data Page from the IMF bulletin board; release calendar.
4. **One web search**: `<office name> data portal`, and one in the office's working language.
5. **Record each portal** with `Profile.add_portal(role, label, url, status, platform=..., needs_js=..., login_required=..., third_party=..., summary=..., evidence_ids=[...])`.
   Roles and statuses come from `spec/enums.json`. Platform from probe fingerprints, the page
   footer or `generator` meta; if guessed from layout, say "inferred" in the evidence note
   and keep platform as "unknown (looks like X)".
6. **Probe each portal host** that the network allows, as in step 2.
7. **Stop rule.** Stop when the main site, the known subdomains it links to and the two web
   searches show no new data portal. Note the stop in the run log.
8. **Set C1** from its status rules. Then run `python3 KIT/tools/derive.py audits/<id>/profile.json`.

## Pitfalls seen in earlier audits

- Main sites often block cloud browsers or the sandbox proxy (SingStat CloudFront 403,
  statssa.gov.za refused by the proxy). Record could-not-check for that route and continue
  with what loads; do not mark the portal missing.
- Third-party portals (Knoema, Open Data for Africa) count, with `third_party: true`.
- A portal that only links to PDFs is still a portal; its role decides which checks use it.
