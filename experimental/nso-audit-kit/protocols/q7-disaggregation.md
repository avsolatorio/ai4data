# Q7 disaggregation test

Goal: see whether the figures people most often need by group (women and men, age groups,
regions) are published in a form that analysts and AI agents can reuse. Leave-no-one-behind
questions start here: an agent cannot answer "unemployment among young women in the north"
when the breakdown sits only in a PDF table, or nowhere.

## 1. Indicators (fixed order)

| # | Indicator | Usual source |
|---|---|---|
| 1 | Total population | Census or population estimates |
| 2 | Unemployment rate | Labour force survey |
| 3 | Labour force participation rate | Labour force survey |
| 4 | Poverty headcount rate | Household budget or living-standards survey |
| 5 | School attendance or enrolment rate | Census, household survey or education statistics |
| 6 | Literacy rate | Census or household survey |

Reserve, in order, when the office does not produce one: infant mortality rate, births.

## 2. Look, in this order

1. The indicator platform or database and its API (A1): filter or dimension by sex, age, region.
2. Data tables on the website (HTML, CSV, Excel) for the latest edition.
3. The statistical tables of the latest report (census, LFS, household survey) in PDF.

Use the first subnational level (region, province, state). An age breakdown counts when it has
at least three age groups (for example 15-24, 25-34, 35 and over).

## 3. Record

For each of the 18 cells (6 indicators by sex, age, region): `machine` (web table, CSV or Excel,
API or database query), `pdf_only`, or `none`, with the year and the address. A breakdown in an
image of a table counts as `pdf_only`. Write the matrix as JSON (see `tools/disagg.py`).

## 4. Grade

`python3 KIT/tools/disagg.py matrix.json` counts the cells and applies the status rules:

- pass: at least 5 of 6 indicators by sex and by region in machine-readable form, and at least 4 by age;
- fail: at most one indicator has any breakdown at all;
- partial: anything between.

Name in the result which breakdowns are missing, since that is what a recommendation fixes.
