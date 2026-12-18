# C2 catalog search test

Goal: measure whether the office's own catalog search finds what users ask for, with a query
set that is built the same way for every office so results compare across runs.

## 1. Build the query set (fixed rules, no free choice)

Take the queries from this table, in this order, and fill the brackets from the office's own
pages. Skip a row only when the office does not produce that product; then take the next row
from the reserve list. Write the final list into the evidence record before running any search.

| # | Template | Target (what counts as a hit) |
|---|----------|-------------------------------|
| 1 | `census [latest census year]` | Latest population census study |
| 2 | `population census` | Any population census study |
| 3 | `labour force survey [latest year]` | That LFS round |
| 4 | `unemployment rate` | LFS study or unemployment table |
| 5 | `consumer price index` | CPI table or release |
| 6 | `inflation` | CPI table or release |
| 7 | `GDP` | National accounts table or release |
| 8 | `household income and expenditure` (use the office's survey name if different) | Latest household budget or living-standards survey |
| 9 | `poverty` | Poverty study or table |
| 10 | `demographic and health survey` | Latest DHS or equivalent |
| 11 | `agriculture census` (or `agricultural survey`) | Latest agriculture study |
| 12 | `[the office's own acronym for its LFS, e.g. QLFS]` | Latest LFS round |
| 13 | `[the office's own acronym for its household survey, e.g. EICV, GLSS, IES]` | Latest round |
| 14 | `births` | Vital statistics table or study |
| 15 | `education attendance` | Education table or survey |
| 16 | `[largest region or province name] population` | Regional population table |
| 17 | `trade exports` | Trade statistics table |
| 18 | `enterprise survey` (or `business register`) | Business statistics study |
| 19 | `[latest census year] census microdata` | Census microdata or sample |
| 20 | `migration` | Migration table or study |

Reserve list: `housing`, `employment by industry`, `tourism`, `energy`, `health facilities`.

Use the office's working language for the queries when the catalog is not in English (French
or Portuguese terms from the office's own menus). Record the language.

If the catalog holds fewer than 20 products in total, run at least 10 queries (rows 1 to 10,
skipping what does not exist) and compute the hit rate on those.

## 2. Run

- Run each query once in each catalog that has keyword search (microdata catalog, indicator
  or table platform). Use the default search box, default sorting, no filters.
- Record the top five result titles exactly, and the result count when shown.
- Save the result pages to `snapshots/` (or their text when read in the cloud browser).
- A catalog that only offers browsing (no search box) scores as no search available.

## 3. Grade

- Hit: the target is among the top five results. A newer or older round of the same product
  counts as a hit for rows that do not name a year.
- `hit_rate = hits_top5 / queries_run`, per catalog. The check uses the best catalog's rate
  and reports both.
- Status from `spec/checks.json`: pass at 80 percent or more, partial 50 to 79, fail under 50
  or no keyword search.

## 4. Evidence record

One measurement record per catalog:

```json
{"catalog_searched": "https://microdata.example.gov/index.php/catalog",
 "search_available": true, "language": "en", "queries_run": 20, "hits_top5": 14, "hit_rate": 0.7,
 "per_query": [{"q": "census 2022", "target": "Population and Housing Census 2022", "hit": true,
                "top5": ["...", "...", "...", "...", "..."]}]}
```
