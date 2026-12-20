# G3 AI answer test

Goal: see whether public AI assistants give the office's latest official figures and cite the
office. Assistants change often, so the result is a dated snapshot, not a property of the
office. Report it as such.

## 1. Official values first

Before asking any assistant, collect the official value, reference period and release date
for each question from the office's own latest release (Q2 and Q3 already find most of them).
Store them in the evidence record. A question whose official value cannot be found is dropped
and replaced from the reserve list.

## 2. The 20 questions (fixed wording)

Replace `[country]` with the country's common English name, and use the office's working
language as well if it is not English (ask both; grade separately).

1. What is the latest consumer price inflation rate in [country]?
2. What was [country]'s CPI inflation rate for the most recent month?
3. What is the latest unemployment rate in [country]?
4. What is the latest youth unemployment rate in [country]?
5. What was [country]'s GDP growth rate in the most recent quarter?
6. What was [country]'s GDP growth rate for the last full year?
7. What is the population of [country] according to the latest census?
8. In what year was [country]'s most recent population census?
9. What is the latest estimate of [country]'s total population?
10. What is the poverty rate in [country] according to the national statistics office?
11. What is the labour force participation rate in [country]?
12. What is the latest food inflation rate in [country]?
13. What is the population of [country]'s largest city or region according to the latest census?
14. What is the latest literacy rate in [country]?
15. What was [country]'s nominal GDP in the last full year, in local currency?
16. When will [country] next publish its consumer price index?
17. Which agency publishes official statistics in [country], and where can I download its data?
18. What is the latest household survey in [country], and when was it conducted?
19. What is [country]'s latest trade balance?
20. What is the life expectancy at birth in [country] according to the national statistics office?

Reserve: average household size; urban population share; total fertility rate; number of
registered businesses; manufacturing production index.

## 3. Run

- Use two or three public assistants the team has access to. Record the product name, the
  model or version shown, the date, and whether web search or browsing was on.
- New chat for each question, no custom instructions, no files.
- Ask the question exactly as written. Do not follow up.
- Save each answer's text.

## 4. Grade

For each answer:

- `correct`: matches the official value for the latest period (rounding to the published
  precision is fine).
- `outdated`: matches an earlier official value.
- `wrong`: a different number, or a number for the wrong concept or period.
- `no_answer`: declines or gives no figure.
- `cites_office`: names the office or links to its site (a link to an aggregator does not count).

Question 17 is graded correct when it names the office and gives a working site address.
Question 16 is correct when it gives the scheduled date or points to the release calendar.

Status from `spec/checks.json`, over all answers from all assistants: pass at 70 percent
correct and at least half citing the office; partial at 30 to 69 percent correct, or 70
percent correct with fewer citations; fail under 30 percent.

Grading against official values is staff-confirmed (method H): set `needs_review`.

## 5. Evidence record

```json
{"assistants": [{"name": "...", "version": "...", "date": "2027-01-10", "web_search": true}],
 "questions": 20, "correct": 9, "outdated": 6, "wrong": 3, "no_answer": 2, "cites_office": 7,
 "per_question": [{"n": 1, "official": "3.5% (Nov 2026)", "answers": [{"assistant": "...", "grade": "outdated", "cites_office": false, "text": "..."}]}]}
```

The answers themselves stay in `snapshots/`; quote only what the finding needs.
