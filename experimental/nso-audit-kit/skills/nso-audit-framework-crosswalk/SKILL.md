---
name: nso-audit-framework-crosswalk
description: Stage 3b of an NSO pre-mission audit (kit 1.1). Lines up an audit's check results with published AI-readiness frameworks (PARIS21 SPEED, the CCSA AI-ready official statistics recommendations, the AI4Data AI-ready data framework and cookbook, Oxford Insights, IMF StatGPT, UNECE HLG-MOS), picks mission questions for what a desk audit cannot see, and attaches AI4Data program materials to failed and partial checks. Use before writing findings, when asked how an audit relates to SPEED or another readiness framework, or when the framework crosswalk or mission question bank needs updating.
---

# Stage 3b: framework crosswalk, mission questions and AI4Data materials

`KIT` is the audit kit folder, the one that holds `spec/checks.json` (default
`/mnt/project-files/audit-kit`). Installed on its own, this skill still needs the kit: unzip
`audit-kit-1.3-complete.zip` and use its `audit-kit/` folder as `KIT`.

Readiness frameworks such as PARIS21 SPEED are self-assessments: the office scores itself
from internal documents. The audit is the outside view. This stage says, for each framework
item, what the public evidence shows and what has to be asked at the mission.

Files:

- `KIT/spec/frameworks.json`: each framework item with its coverage (covered, partly,
  not_covered, mission) in kit 1.0, 1.1 and 1.2, the checks that see it and the mission questions.
- `KIT/spec/mission_question_bank.json`: 23 questions for what only the office can answer.
- `KIT/spec/ai4data_resources.json`: AI4Data pages to cite, by check. Addresses opened on
  17 Dec 2026.
- `KIT/docs/CROSSWALK.md`: the human view, generated from the three.

## Steps

1. After stages 2 and 3 pass their gates:
   `python3 KIT/tools/crosswalk.py audits/<id>/profile.json > audits/<id>/crosswalk.md`
   (add `--framework speed` for SPEED alone, `--json` for scripts). It only reads the profile.
2. If the office has published its own SPEED self-assessment (external_sources `paris21`
   route 3), record it as an external score and compare its pillar scores with the SPEED view.
   A pillar the office rates high where the audit shows gaps is an inconsistency worth a
   mission question, not a finding on its own.
3. From "Mission questions that fit the gaps", choose those that matter most for this office
   and reword them in plain language for it. With the questions from stage 4, the profile holds
   4 to 12 in total (rule 8). Record each with `p.add_question(dimension, question, why,
   related_ids=[...])` and tie it to the related checks or findings. Bank ids are not profile ids.
4. For each failed or partial check, keep the AI4Data materials listed. In stage 4, put the one
   that helps the office act in the finding's `offer_text` or `recommendation.unlocks`, by title
   and address exactly as in `spec/ai4data_resources.json`. Cite no other address.
5. Note in the run log which framework items were "not checked" or "not in this profile" and why.

Signals in the view (met, partial, gap, not checked, mission only) are desk signals. Never
present them as SPEED scores or as levels A to D.

## Keeping the crosswalk current

When a framework publishes a new version, or a check is added:

1. Read the framework's own document; record its address in `source_read`.
2. Edit `spec/frameworks.json` (and the bank or the resources file if needed). Keep ids stable.
3. `python3 KIT/tools/crosswalk.py --validate`, then `--docs` to regenerate `docs/CROSSWALK.md`,
   then `python3 KIT/tools/selftest.py`.

Open items (17 Dec 2026): the UNECE HLG-MOS report was read only through UNSD webinar slides
(the network refused unece.org); the OECD OURdata criteria were not readable; CCSA R.21
(publishing in data commons) is checkable but has no check yet.
