---
name: nso-audit-build-qa
description: Stage 5 of an NSO pre-mission audit. Validates the audit profile, builds the interactive page, the no-JavaScript page and optionally a PDF with one command, and runs the QA list before staff review. Use when building, rebuilding, checking or publishing an audit page, or when a page needs a no-JavaScript or PDF version.
---

# Stage 5: build and QA

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

## Build

```
python3 KIT/tools/derive.py audits/<id>/profile.json
python3 KIT/tools/validate.py audits/<id>/profile.json        # final mode: 0 errors needed
python3 KIT/tools/build.py audits/<id>/profile.json --out audits/<id>/build [--pdf]
python3 KIT/tools/build.py audits/<id>/profile.json --view all --out audits/<id>/reports   # three report forms
```

`--view` splits the report by audience (kit 1.3): `technical` (dimensions 1.4 and 2.x, AI for
Data - Data for AI support), `investment` (1.1, 1.2, 1.3, 1.5, 1.6: institutional readiness and
financing), and `packet` (both, plus an operational investment section and `packet.md`). For a
view, check that the line under the draft banner names the right form, that the packet's table
has a row for every gap, risk and inconsistency, and that its planning points match check I1.
If the checks came from two runs, build from `tools/combine.py`'s output, not from either run.

Outputs in `build/`:

- `index.html`: interactive page (needs JavaScript; the profile is embedded).
- `static.html`: the same content with no JavaScript, for phones, file previews, printing.
- `bundle.json`: the embedded bundle.
- `manifest.json`: sha256 of each output and of the profile, and the kit version.
- `report.pdf` with `--pdf` (pandoc then LibreOffice; plain styling and not byte-stable).
  For a better-looking PDF, open `static.html` in a browser and print to PDF.

The same profile always gives byte-identical `index.html` and `static.html`. Never edit
the HTML by hand; change the profile and rebuild.

## QA list (do every item, note results in the run log)

1. `validate.py` final mode: 0 errors. Every warning left has a reason in the run log.
2. Open `static.html` and read the summary: does the headline say what the findings say?
3. Every finding's evidence links open the page cited (spot-check five, including one per kind).
4. Counts in the overview match the checks table (they are derived; a mismatch means derive.py was skipped).
5. Could-not-check items read as "could not check", never "missing" or "none".
6. External scores show year and edition; stale scores are marked.
7. No sign-in links, session tokens, personal emails or phone numbers in the page.
8. `manifest.json` written; rebuild once and confirm the hashes did not change.

## Publish

Publish `index.html` as a private page only (and `static.html` beside it if wanted). Do not
share the link outside the team or with the office; staff decide. Keep `audits/<id>/` with
the profile, snapshots, run log and build so the audit can be rebuilt and re-checked.

## Staff review

Staff set each finding's `review.status` (approved, edited, dropped) and the audit's
`review_status` and `operator`. Then rebuild. `validate.py` refuses an approved report
with pending findings.
