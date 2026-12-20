---
name: nso-audit-findings
description: Stage 4 of an NSO pre-mission audit. Turns the recorded checks and scores into findings (strength, gap, risk, inconsistency) with severity, confidence, a recommendation and an AI4Data support offer, plus dimension headlines, mission questions, unverified items and the audit headline. Use when writing or revising audit findings, recommendations, offers or mission questions.
---

# Stage 4: findings, offers and questions

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Write only from the records in the profile. A finding with no evidence or check behind it
is not allowed. Rules: `KIT/spec/rules.md` §5 to §8.

## 1. Draft the findings

Go dimension by dimension (`spec/dimensions.json`). For each failed or partial check, and
each clear strength, ask: what did we see, why does it matter for machine or AI access, what
should the office do, which support component fits (`spec/offers.json`, each check lists its
`points_to_components`; component 0 means raise at the mission), and which AI4Data material
helps (`spec/ai4data_resources.json`, `by_check`; the crosswalk output lists them per failed or
partial check). Name the material by title and address exactly as in that file, in
`offer_text` or `unlocks`. Cite no other AI4Data address.

```python
p.add_finding(dimension, kind, title, observation, severity, confidence, verification,
              check_ids=[...], evidence_ids=[...],
              action="...", effort="quick_fix|project|programme", unlocks="...",
              component=5, offer_text="...")
```

- Title: one plain sentence under 120 characters that states the finding.
- Observation: two or three sentences with the figures from the evidence.
- Severity from `spec/enums.json`; start from the check's `default_severity_if_fail` and change
  it only with a reason in the observation.
- Confidence: the lowest of the evidence it rests on. Verification: verified, partly verified,
  unverified or inferred.
- Never base a gap only on could-not-check checks (R-EVID-5). Say "could not be checked" in
  the unverified list instead.
- Merge findings with the same cause and the same fix. Aim for 8 to 14.
- Every finding starts with `review: {"status": "pending"}` (the helper does this).

## 2. Order and number

Strengths first, then gaps, risks, inconsistencies; within each, high severity first; then
dimension. Renumber F1..Fn in that order (validate.py warns if not).

## 3. Dimension headlines

`p.set_summary(dim, headline, confidence)` for all 12: one sentence each. In findings_only mode
no level. Pillar I dimensions get desk signals only.

## 4. Mission questions and unverified

- 4 to 12 questions, each tied to findings or checks, each with one line of why. Ask what
  only the office can answer (plans, priorities, users, constraints), not what a web page shows.
- Start from the bank, `spec/mission_question_bank.json` (MQ01-MQ23, each tied to SPEED and
  CCSA items), and the ones stage 3b picked. Reword each for this office.
- Every could-not-check check and every claim from a stored copy goes in `unverified` with
  a next step.

## 5. Headline and lede

`audit.headline`: one sentence, the single most useful thing for the mission team.
`audit.lede`: three sentences: strengths, main gaps, the support that would close most gaps.
`audit.network_limits`: what the network or browser could not reach.

## Gate

`python3 KIT/tools/derive.py ...` then `python3 KIT/tools/validate.py ... --draft`: no
R-FIND, R-SEV, R-OFFER, R-EVID-5 or R-REF errors, and every R-FIND-2 warning answered.
