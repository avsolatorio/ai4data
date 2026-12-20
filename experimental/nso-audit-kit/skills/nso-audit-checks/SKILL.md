---
name: nso-audit-checks
description: Stage 2 of an NSO pre-mission audit. Runs the 27 core checks (C1-C4 catalog, M1-M4 metadata, Q1-Q4 quality and timeliness, A1-A3 API, G1-G3 AI access, L1-L2 licensing, S1-S7 strategy and capacity) against the office's public portals, with evidence capture and the fixed pass/partial/fail/could-not-check rules. Use when running or re-running audit checks, or when one check needs redoing.
---

# Stage 2: run the 27 core checks

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Kit 1.3 has 49 checks. This skill runs the 27 core ones (all there were in kit 1.0). The other
22 have their own skills, run after this one: `nso-audit-governance-signals` (S8-S12),
`nso-audit-data-trust` (C5, C6, C7, Q5, Q6), `nso-audit-reach` (Q7, M5, S13, S14) and
`nso-audit-operations` (T1-T5, I1-I3). `KIT/docs/CROSSWALK.md` shows which framework items
each check stands for.

Source of truth: `KIT/spec/checks.json` (human view: `KIT/CHECKLIST.md`). For each check it
gives the question, where to look, the steps, the status rules and the measurement keys to
record. Apply the status rules literally; when evidence sits between two statuses, take the
lower one and say why (rules §3).

## Order

Run machine checks first, they feed the others:

1. **From the probe output** (already merged in stage 1): C3 (sitemap, JSON-LD), A1 (API
   endpoints), A3 (open standards), G1 (robots.txt AI agents), G2 (llms.txt), S4 (broken links,
   https, end-of-life software markers from `spec/enums.json`).
2. **Measured by hand with fixed protocols**: C2 with `protocols/c2-search-test.md`; Q2
   timeliness (date arithmetic, thresholds in the spec); M2 completeness (nine fields, four
   flagship records); M3 consistency.
3. **Reading checks (L)**: C4, M1, M4, Q1, Q3, Q4, A2, L1, L2, S1 to S7. For each: find the
   passage, quote it exactly in an evidence record, draft the status, then do the **second
   pass**: in a fresh step, re-read only the quote and ask whether it alone supports the
   status. If not, confidence low and `needs_review`.
4. **G3 AI answer test** last, with `protocols/g3-answer-test.md`, only if the team has
   public assistants available in this run; otherwise could-not-check, reason "not run".

## Recording

```python
import sys; sys.path.insert(0, f"{KIT}/tools"); import auditkit as ak
p = ak.Profile.load("audits/<id>/profile.json")
e = p.add_evidence("quote", "Data dissemination policy, section 4", url, "live", quote="...", snapshot_path=..., sha256=...)
p.set_check("L1", "partial", "One sentence that states the result.", "high", [e], portal_ids=["P1"], measurements={...})
p.save()
```

- Use the `measurement_keys` from the spec, with the same names, every time.
- Confidence: high for a machine check with stored response or a direct quote from the
  office's own current page; medium for a confirmed L reading; low for inference, stored
  copies or partial loads.
- Every check whose method includes H gets `needs_review=True`.
- could_not_check: record what was tried (route, error) as a measurement and add an
  `unverified` entry with a concrete next step (`p.add_unverified(item, reason, next_step)`).
- not_applicable only with a stated reason (no microdata programme, for example).

## Gate

`python3 KIT/tools/derive.py audits/<id>/profile.json` then
`python3 KIT/tools/validate.py audits/<id>/profile.json --draft`. No check may be `not_run`
and no R-STATUS, R-EVID or R-REF error may remain.

## Consistency tips

- Use the same flagship records across checks: latest census, LFS, household survey, CPI.
- Dates: compute lags from the release date printed on the office's page, not the file date.
- Quote the passage that decides the status, not the whole page (under about 700 characters).
