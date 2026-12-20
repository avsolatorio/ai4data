# Pre-mission audit checklist

Generated from `spec/checks.json` (spec 1.3) by `tools/make_checklist.py`. Do not edit by hand.

Method: M plain code, L language-model reading with a second pass, H staff judgement. Since: the kit version that added the check; a profile made with an older kit does not have it.

Framework items and AI4Data materials come from `spec/frameworks.json` and `spec/ai4data_resources.json` (full view: `docs/CROSSWALK.md`).

| Check | Since | Dimension | Method | Pass when | Points to |
|---|---|---|---|---|---|
| C1 Portal inventory | 1.0 | 2.3 Searchable data catalog | M+L | Every portal found was reached over https and its software was identified. | 2 |
| C2 Catalog search test | 1.0 | 2.3 Searchable data catalog | M | 16 or more of 20 queries (80 percent) are hits. | 8, 7 |
| C3 Search engine reach | 1.0 | 2.3 Searchable data catalog | M | A sitemap lists dataset or study pages AND the sampled dataset pages carry schema.org Dataset markup. | 5 |
| C4 Identifiers and citation | 1.0 | 2.3 Searchable data catalog | M+L | All three sampled pages show a persistent identifier and a recommended citation. | 5 |
| C5 Languages | 1.1 | 2.3 Searchable data catalog | M+L | Interface and flagship metadata are offered in every main national language, or the country has one main language and everything is in it. | 8, 5 |
| C6 Data-use statistics | 1.1 | 2.3 Searchable data catalog | M+L | Usage figures for data products (downloads or API calls) are published for a period within the last two years. | 3, 0 |
| C7 Local-language catalog search | 1.2 | 2.3 Searchable data catalog | M+L+H | Every tested language finds the target in the top five for at least 5 of 8 queries (60 percent), no query errors or comes back garbled, and every spelling variant finds what the native form found. In a one-language country whose language uses accents or another script, every variant holds. | 8, 7 |
| M1 Standard metadata exports | 1.0 | 2.1 Metadata standards and classifications | M | A standard export is offered and parses for every sampled record. | 7 |
| M2 Metadata completeness | 1.0 | 2.1 Metadata standards and classifications | M+L | Mean completeness is 0.8 or higher. | 5 |
| M3 Metadata errors | 1.0 | 2.1 Metadata standards and classifications | L+H | No errors found in the sampled records. | 5 |
| M4 Standard classifications | 1.0 | 2.1 Metadata standards and classifications | L | Two or more standard classifications are referenced. | 5 |
| M5 Area codes and boundaries | 1.2 | 2.1 Metadata standards and classifications | M+L | Subnational data carry area codes, the office or the national mapping agency publishes a downloadable boundary file with the same codes, and 95 percent or more of the table's areas join. | 5, 4 |
| Q1 Release calendar | 1.0 | 2.2 Quality control procedures | M | Exact release dates for at least the next three months, in HTML text, iCal, CSV or an API. | 2 |
| Q2 Timeliness | 1.0 | 2.2 Quality control procedures | M | All three series are released within their thresholds. | 0 |
| Q3 Consistency | 1.0 | 2.2 Quality control procedures | M+H | Values agree everywhere they appear, and no page shows an outdated figure as current. | 2 |
| Q4 Revision notes | 1.0 | 2.2 Quality control procedures | L | A revision policy and revision notes on headline series are both published. | 5 |
| Q5 Quality information and corrections | 1.1 | 2.2 Quality control procedures | M+L | Quality reports or indicators for headline series are published, observation status is machine-readable, and corrections are published. | 5, 8 |
| Q6 Versions and change logs | 1.1 | 2.2 Quality control procedures | M+L | Flagship records show a version or date, earlier releases or vintages of a headline series can be retrieved, and a change log exists. | 7, 2 |
| Q7 Disaggregation | 1.2 | 2.2 Quality control procedures | M+L | At least 5 of the 6 indicators are published by sex and by subnational area in machine-readable form, and at least 4 by age group. | 4, 0 |
| A1 API endpoints | 1.0 | 2.4 API access | M | A documented API returns records for at least two main data products (CPI, GDP, labour force, microdata catalog). | 7, 2 |
| A2 Open formats | 1.0 | 2.4 API access | M | All three headline series are offered in an open machine-readable format (CSV, JSON or SDMX). | 2 |
| A3 API documentation | 1.0 | 2.4 API access | M+L | Docs are reachable, list endpoints with examples, and an example call works. | 7 |
| G1 AI access points | 1.0 | 2.5 Agentic AI access and GenAI for dissemination | M+L | An MCP server or documented agent endpoint returns results to a test call. | 7, 8 |
| G2 AI crawler policy | 1.0 | 2.5 Agentic AI access and GenAI for dissemination | M | No AI crawler is blocked on the main site or the data portals. | 0 |
| G3 AI answer test | 1.0 | 2.5 Agentic AI access and GenAI for dissemination | M+H | 70 percent or more of answers are correct and at least half cite the office. | 8, 6 |
| L1 Licence statements | 1.0 | 2.6 Data licensing | M+L | A named open licence is stated on every data portal and they agree. | 5, 0 |
| L2 Microdata access tiers | 1.0 | 2.6 Data licensing | L | Access tiers and their conditions are stated. | 0 |
| S1 Statistics strategy | 1.0 | 1.1 Strategy and governance | L | A current strategy is online and mentions AI or data science. | 0 |
| S2 National AI policy | 1.0 | 1.1 Strategy and governance | L | A national AI policy is in force and names official statistics, the office or data infrastructure. | 0 |
| S3 Laws published | 1.0 | 1.2 Legal environment | L | Both laws are published and current. | 0 |
| S4 Platform health | 1.0 | 1.4 Technical environment | M | All portals use https, none runs end-of-life software, and under 5 percent of sampled links are broken. | 7, 2 |
| S5 NSDS funding | 1.0 | 1.5 Funding and resources | M | 17.18.3 reports a plan that is fully funded and under implementation. | 0 |
| S6 Partners named | 1.0 | 1.6 Partnerships | L | At least one named partner supports AI or data dissemination. | 0 |
| S7 Skills | 1.0 | 1.3 Skills and capacity | L | Public evidence of a data science or AI unit, or staff trained in those skills, and no reported capacity crisis. | 5 |
| S8 AI and data governance policies | 1.1 | 1.1 Strategy and governance | L | A published AI-use policy or ethics principles that cover AI, and a named body or procedure that reviews AI or new-data projects. | 0, 1 |
| S9 Transparency of AI use | 1.1 | 1.1 Strategy and governance | L | A public register or list of the office's AI uses exists, or every AI use found is disclosed in its methodology and any assistant labels its answers and shows sources. | 0, 8 |
| S10 AI work in practice | 1.1 | 1.3 Skills and capacity | L+H | At least one AI or ML use is in regular production, documented in a release or methodology. | 0, 8 |
| S11 Data access mandate | 1.1 | 1.2 Legal environment | L+H | The law gives the office explicit access to administrative data, and data-sharing agreements are listed publicly. | 0 |
| S12 Open-source code | 1.1 | 1.6 Partnerships | M+L | The office runs a public code account with a repository updated in the last two years, or is named as a contributor to a shared open-source tool. | 0, 7 |
| S13 Accessibility | 1.2 | 1.4 Technical environment | M+L | All six criteria are met on every page checked. | 7, 2 |
| S14 Low bandwidth | 1.2 | 1.4 Technical environment | M | Every page is 2 MB or less and loads in an estimated 10 seconds or less, text is compressed, the pages have a mobile layout, and the download shows its size or offers a lighter option. | 7, 2 |
| T1 Standards and methods in use (SPI 5.2) | 1.3 | 2.1 Metadata standards and classifications | M | 8 or more of the 10 items score 1 and none scores 0. | 0, 5 |
| T2 IMF data dissemination standard | 1.3 | 2.2 Quality control procedures | M+L | SDDS or SDDS Plus subscriber, and the NSDP loads with data no older than the standard's periodicity allows. | 0, 7 |
| T3 SDMX publication and DSD alignment | 1.3 | 2.4 API access | M | A live SDMX service run by the office answers, and at least one dataflow uses a global DSD or a national DSD whose dimensions match a global DSD. | 7, 2 |
| T4 Classification versions | 1.3 | 2.1 Metadata standards and classifications | M+L | Every domain checked names a current or previous version and none names a superseded one. | 5, 0 |
| T5 Platform lifecycle | 1.3 | 1.4 Technical environment | M | No data platform is at end of life. | 7, 2 |
| I1 Statistics plan cycle | 1.3 | 1.5 Funding and resources | M+L | A plan is in force on the audit date with more than 24 months left, and a published source shows it funded and under implementation. | 4, 1 |
| I2 World Bank financing for statistics | 1.3 | 1.5 Funding and resources | M | An active statistics operation has more than 18 months to closing. | 0, 4 |
| I3 Donor financing for statistics | 1.3 | 1.6 Partnerships | M | Two or more donors committed to purpose 16062 in the last three reported years. | 0 |

## C1 Portal inventory

**Dimension:** 2.3 Searchable data catalog. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.0.

Which public portals does the office run, on what software, and can each be reached?

**Where to look:** Main site navigation, footer and any 'data', 'statistics', 'portals', 'open data' or 'services' page; Known subdomains: microdata., nada., catalog., data., statsbank., dataportal., sdg., gis., opendata., api., dashboard.; Open SDG sites on GitHub Pages; ArcGIS Hub sites; Open Data for Africa / Knoema country portals; The National Summary Data Page linked from the IMF Dissemination Standards Bulletin Board; Release calendar and publications pages

**Steps:**

1. Start from the main site and follow every link that leads to data, not only documents.
2. For each portal record one estate entry: role (from spec/enums.json portal_roles), label, url, platform name, version, how it was detected and a confidence.
3. Record whether the portal answers over https, whether the content needs JavaScript, whether it needs a login, and its status (spec/enums.json portal_status).
4. Run tools/probe.py on the main site and each portal host where the network allows it; keep its evidence records.
5. Stop when no new data portal turns up from the main site, the known subdomains and one web search for '<office name> data portal'.

**Status:**

- pass: Every portal found was reached over https and its software was identified.
- partial: At least one portal is unreachable, needs a login, is served over plain http, or its software could not be identified.
- fail: Only the main site was found and it offers no data beyond documents (PDF), or the main site itself is down.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `portals_found`, `portals_unreachable`, `portals_http_only`, `portals_login`, `portals_js_only`, `platforms`

**Framework items:** speed En.6, ccsa R.24, oxford_insights Open Data portal

**AI4Data materials:** [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice); [NADA catalog](https://nada.ihsn.org/)

## C2 Catalog search test

**Dimension:** 2.3 Searchable data catalog. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Does the office's own catalog search put the right study or table in the top five results for common user queries?

**Where to look:** Keyword search of the microdata catalog and of the indicator or table platform

**Steps:**

1. Build the query set with the fixed rules in protocols/c2-search-test.md (20 queries, or at least 10 when the catalog is small).
2. Run each query once on each catalog that has keyword search. Record the top five titles.
3. Mark a hit when the target study or table is in the top five.

**Status:**

- pass: 16 or more of 20 queries (80 percent) are hits.
- partial: Between 50 and 79 percent of queries are hits.
- fail: Fewer than 50 percent are hits, or no catalog offers keyword search.
- could_not_check: The search could not be run (catalog unreachable, search needs a login, or the run was skipped). Say which.

**Record:** `queries_run`, `hits_top5`, `hit_rate`, `search_available`, `catalog_searched`

Full protocol: `protocols/c2-search-test.md`.

**Framework items:** speed En.6, ccsa R.19, ai4data_ai_ready_data Findable, ai4data_cookbook 1 Find, ai4data_cookbook 4 Ask, ai4data_cookbook 6 Evaluate

**AI4Data materials:** [Cookbook ch. 1 Find](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/find); [Data Discoverability](https://worldbank.github.io/ai4data/docs/data-discoverability/); [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate)

## C3 Search engine reach

**Dimension:** 2.3 Searchable data catalog. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Can search engines and dataset search find the office's data?

**Where to look:** /robots.txt and /sitemap.xml on every portal host; schema.org Dataset JSON-LD on three sampled dataset pages; Google Dataset Search for the office's name

**Steps:**

1. Run tools/probe.py for robots.txt and sitemap.xml on each portal host.
2. Open three dataset or study pages and look for JSON-LD with @type Dataset.
3. Search Google Dataset Search for the office's name and record the number of results, if reachable.

**Status:**

- pass: A sitemap lists dataset or study pages AND the sampled dataset pages carry schema.org Dataset markup.
- partial: Only one of the two: a sitemap that lists dataset pages, or Dataset markup.
- fail: No sitemap that lists dataset pages and no Dataset markup on the sampled pages.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `sitemap_xml`, `sitemap_line_in_robots`, `sitemap_lists_datasets`, `sitemap_lastmod_distinct`, `dataset_markup_pages`, `dataset_search_results`

**Framework items:** speed En.2, ccsa R.1, ccsa R.18, ai4data_ai_ready_data Findable, ai4data_cookbook 1 Find

**AI4Data materials:** [Cookbook ch. 1 Find](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/find)

## C4 Identifiers and citation

**Dimension:** 2.3 Searchable data catalog. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.0.

Do dataset pages carry a persistent identifier and a recommended citation?

**Where to look:** Three flagship study or dataset pages (census, labour force survey, household survey, CPI table)

**Steps:**

1. Open three flagship dataset pages.
2. Record whether each shows a DOI or other persistent identifier and a recommended citation text.

**Status:**

- pass: All three sampled pages show a persistent identifier and a recommended citation.
- partial: Some sampled pages show one or both.
- fail: None of the sampled pages shows either.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `pages_sampled`, `with_pid`, `with_citation`

**Framework items:** speed En.2, ccsa R.3, ccsa R.16, ccsa R.18, ai4data_ai_ready_data Findable, ai4data_cookbook 1 Find, ai4data_cookbook 5 Trust, imf_statgpt Data governance and ownership

**AI4Data materials:** [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust)

## C5 Languages

**Dimension:** 2.3 Searchable data catalog. **Method:** M+L. **Severity if it fails:** low. **Since:** kit 1.1.

Are the office's data, metadata and search offered in the country's main languages?

**Where to look:** Language switcher on the main site and each data portal; Titles and descriptions of the flagship records used in M2, in each language offered; The country's official languages (constitution or statistics law), and the languages listed in nso.languages

**Steps:**

1. List the official or main national languages; use nso.languages from scoping and add any the constitution names.
2. For the main site and each data portal from C1, record which of those languages the interface offers.
3. For the four flagship records from M2, record whether the title and description exist in each language offered, not only the menus.
4. Run the C2 catalog search once in a second national language with two of the C2 queries translated, if the catalog offers that language; record hits in the top five. From kit 1.2 the full local-language search test is check C7; in a 1.2 profile, take this step's result from C7 instead of running it again.

**Status:**

- pass: Interface and flagship metadata are offered in every main national language, or the country has one main language and everything is in it.
- partial: Only the menus are translated, only some portals or records are, or search fails in the second language.
- fail: The country has more than one main language and data and metadata are offered in one only.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `national_languages`, `languages_by_portal`, `flagship_records_by_language`, `second_language_hits_top5`

Note: Kit 1.2 adds C7, which scores search in the national languages on its own. C5 keeps its 1.1 rules so 1.1 audits stay comparable; in a 1.2 audit C5 still records the search result, taken from C7.

**Framework items:** speed En.6, ai4data_ai_ready_data Inclusive, ai4data_cookbook 4 Ask

**AI4Data materials:** [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/)

## C6 Data-use statistics

**Dimension:** 2.3 Searchable data catalog. **Method:** M+L. **Severity if it fails:** low. **Since:** kit 1.1.

Does the office publish how its data are used: views, downloads, API calls or citations?

**Where to look:** Counters on catalog and dataset pages (NADA shows views and downloads); Annual report sections on dissemination, website or user statistics; API or open data portal statistics pages; user satisfaction survey results

**Steps:**

1. Open the four flagship records from M2 and note any view, download or citation counts shown.
2. Search the annual report and the dissemination pages for usage figures (downloads, API calls, visits, user survey).
3. Record the latest period the figures cover and whether they are machine-readable.

**Status:**

- pass: Usage figures for data products (downloads or API calls) are published for a period within the last two years.
- partial: Only website visits or older figures, or counts on some catalog pages only.
- fail: No usage figures found after the known paths and the site search.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `counters_on_records`, `usage_report`, `period`, `api_usage`, `user_survey`

**Framework items:** speed En.6, speed D.4, ai4data_cookbook 7 Monitor use

**AI4Data materials:** [Cookbook ch. 7 Monitor use](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/monitor-use); [Monitoring of Data Use](https://worldbank.github.io/ai4data/docs/data_use/)

## C7 Local-language catalog search

**Dimension:** 2.3 Searchable data catalog. **Method:** M+L+H. **Severity if it fails:** medium. **Since:** kit 1.2.

Can users find the main data products by searching the catalog in the country's own languages, including non-Latin scripts and accented letters?

**Where to look:** The catalogs searched in C2 (microdata catalog, indicator or table platform), with the same search box; The office's own words for each concept in each national language: local-language pages, releases, questionnaires, census reports, glossaries; C5 national_languages and flagship_records_by_language

**Steps:**

1. Choose up to four national languages other than the catalog's working language, official languages first, then by number of speakers (protocols/c7-local-language-search.md step 1).
2. Translate the eight fixed C2 concepts into each language, taking the office's own word first, then a terminology source, then Wikipedia, then a model translation; record the source of each, and write the list into the evidence before searching.
3. Run each query on each catalog C2 searched; record the top five titles, the result count, any error, and whether the query shows back correctly on the results page. tools/langsearch.py nada does this for a NADA catalog.
4. On queries 1 and 8 of each language, run the decomposed-Unicode and accent-free variants that apply (tools/langsearch.py plan lists them), and traditional characters for Chinese.
5. Mark hits as in C2, then grade with tools/langsearch.py grade; for each language under the pass bar, record whether the catalog lacks metadata in that language or the search fails on text it holds.

**Status:**

- pass: Every tested language finds the target in the top five for at least 5 of 8 queries (60 percent), no query errors or comes back garbled, and every spelling variant finds what the native form found. In a one-language country whose language uses accents or another script, every variant holds.
- partial: At least one tested language reaches 2 of 8 (25 percent) but not every language reaches 60 percent; or every language reaches 60 percent but a spelling variant loses results or a query comes back garbled.
- fail: Every tested language is under 25 percent, or accented or non-Latin queries give errors in every tested language, or no catalog offers keyword search.
- could_not_check: The search could not be run (catalog unreachable, search needs a login, or the run was skipped). Say which.
- not_applicable: The country has one main language, it is the catalog's working language, and it is written in plain Latin letters without accents; C2 already covers it.

**Record:** `languages_tested`, `worst_hit_rate`, `best_hit_rate`, `script_handling_ok`, `diacritic_variants_ok`, `search_available`, `catalog_searched`

Full protocol: `protocols/c7-local-language-search.md`.

Note: Queries from a model translation need a speaker of the language to confirm them before the report (needs_review). A failure has two causes with different fixes: no metadata in that language (multilingual metadata or cross-language search) or search that breaks on text it holds (Unicode normalization, accent folding, language analyzers or semantic search).

**Framework items:** speed En.6, ccsa R.19, ai4data_ai_ready_data Inclusive, ai4data_cookbook 4 Ask, ai4data_cookbook 6 Evaluate

**AI4Data materials:** [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate); [Data Discoverability](https://worldbank.github.io/ai4data/docs/data-discoverability/)

## M1 Standard metadata exports

**Dimension:** 2.1 Metadata standards and classifications. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Are metadata exported in a standard (DDI, SDMX, DCAT, Dublin Core) that parses?

**Where to look:** Export links on study and table pages (DDI XML, JSON, RDF); SDMX structure endpoints; DCAT catalog files

**Steps:**

1. Look for export links on the three sampled study pages and on the indicator platform.
2. Download one export of each kind found and parse it (XML well-formed, root element or JSON keys as expected). Record the schema version.

**Status:**

- pass: A standard export is offered and parses for every sampled record.
- partial: A standard export exists but fails to parse, or exists on only some portals.
- fail: Metadata come only as PDF or HTML pages.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `formats_found`, `schema_versions`, `parse_ok`, `records_sampled`

**Framework items:** speed En.2, ccsa R.1, ccsa R.3, ccsa R.17, ai4data_ai_ready_data Interoperable, imf_statgpt AI-ready data models and metadata, unece_hlgmos Technology and data

**AI4Data materials:** [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## M2 Metadata completeness

**Dimension:** 2.1 Metadata standards and classifications. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.0.

How complete are the metadata on flagship studies and indicators?

**Where to look:** Four flagship records: the latest census, labour force survey, household or living-standards survey, and the CPI series

**Steps:**

1. Score each record on nine fields: title, abstract, geographic coverage, time period, sampling or methodology, unit and universe, producer or source, citation, contact.
2. A field counts as filled only when it holds real content (not '0', 'N/A', 'TBD' or a template token).
3. Record the score per record and the mean.

**Status:**

- pass: Mean completeness is 0.8 or higher.
- partial: Mean completeness is from 0.5 to under 0.8.
- fail: Mean completeness is under 0.5.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `records_scored`, `fields_per_record`, `mean_completeness`, `per_record`

**Framework items:** speed En.2, ccsa R.5, ai4data_ai_ready_data Findable, ai4data_ai_ready_data Reusable, ai4data_cookbook 3 Understand, imf_statgpt AI-ready data models and metadata, unece_hlgmos Technology and data

**AI4Data materials:** [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## M3 Metadata errors

**Dimension:** 2.1 Metadata standards and classifications. **Method:** L+H. **Severity if it fails:** low. **Since:** kit 1.0.

Do the sampled records contain placeholder values, typos or conflicting titles?

**Where to look:** The same four records as M2, plus file and table names on the download pages

**Steps:**

1. List each error with record, field and the exact text: placeholder values, template tokens, typos in titles, duplicate or conflicting titles, wrong years.
2. Mark needs_review: staff confirm each error before it goes in a finding.

**Status:**

- pass: No errors found in the sampled records.
- partial: One to three errors.
- fail: More than three errors, or errors in at least half of the sampled records.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `records_checked`, `errors_found`, `errors`

**Framework items:** ccsa R.5

**AI4Data materials:** [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview)

## M4 Standard classifications

**Dimension:** 2.1 Metadata standards and classifications. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Do metadata and tables reference standard classifications?

**Where to look:** Metadata of the M2 records, CPI tables, labour and business tables

**Steps:**

1. Look for ISIC, ISCO, COICOP, ISO 3166 or M49 codes, HS, SDG codes or their national adaptations, named in metadata or table labels.

**Status:**

- pass: Two or more standard classifications are referenced.
- partial: One standard classification is referenced.
- fail: None is referenced although the series need them.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `classifications_found`

**Framework items:** speed En.2, ccsa R.2, ai4data_ai_ready_data Interoperable, ai4data_cookbook 3 Understand, imf_statgpt AI-ready data models and metadata

**AI4Data materials:** [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards)

## M5 Area codes and boundaries

**Dimension:** 2.1 Metadata standards and classifications. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.2.

Do subnational data carry standard area codes, and is there an official boundary file with the same codes, so the data can be mapped and joined?

**Where to look:** The subnational tables and API responses used in Q7; The office's GIS or geoportal from C1, census cartography pages, and the national mapping agency; Third-party copies (HDX common operational datasets, geoBoundaries): record them, but they do not count as the office's own

**Steps:**

1. In two subnational tables or API responses (from Q7), record whether areas carry codes (official national codes, ISO 3166-2, P-codes) or names only, and which code system.
2. Find a boundary file for the first subnational level from the office or the national mapping agency (shapefile, GeoJSON, GeoPackage, KML, or a WFS or ArcGIS feature service). Record source, format, the date of the boundaries, the licence, and whether it carries the same codes.
3. Join test: run tools/geojoin.py on the codes in one table and the code field of the boundary file; record the share of the table's areas that match. With names only, run it with --names (case and accents folded) and say so.
4. Grade with tools/geojoin.py --grade, or by the status rules.

**Status:**

- pass: Subnational data carry area codes, the office or the national mapping agency publishes a downloadable boundary file with the same codes, and 95 percent or more of the table's areas join.
- partial: Codes without an official boundary file, a boundary file without codes in the data, boundaries only from a third party, a join under 95 percent, or names only that join after folding.
- fail: Subnational data use names only and no boundary file can be found from any source, or the office publishes no subnational data.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `area_codes_in_data`, `code_system`, `boundary_source`, `boundary_formats`, `boundary_date`, `boundary_licence`, `join_match_rate`

Full protocol: `protocols/m5-area-codes-and-boundaries.md`.

Note: A desk check of whether data and maps can be joined; it does not judge the accuracy of the boundaries.

**Framework items:** ccsa R.2, ccsa R.10, ai4data_ai_ready_data Interoperable, imf_statgpt Open data and APIs

**AI4Data materials:** [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## Q1 Release calendar

**Dimension:** 2.2 Quality control procedures. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Is there an advance release calendar, and can machines read it?

**Where to look:** Release calendar or scheduled publications page; IMF NSDP calendar

**Steps:**

1. Open the calendar and record: exact dates or only weeks or months; how far ahead it runs; format (HTML table, iCal, CSV, API, PDF, JavaScript only).

**Status:**

- pass: Exact release dates for at least the next three months, in HTML text, iCal, CSV or an API.
- partial: A calendar exists but only as PDF, as week-of-month dates, or in a page whose dates need JavaScript.
- fail: No advance release calendar found.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `calendar_found`, `exact_dates`, `months_ahead`, `format`

**Framework items:** ccsa R.23

## Q2 Timeliness

**Dimension:** 2.2 Quality control procedures. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

How many days pass from the end of the reference period to release for CPI, quarterly GDP and the labour force survey?

**Where to look:** Latest CPI, GDP and labour force survey releases and their publication dates

**Steps:**

1. For each series compute lag_days = release date minus last day of the reference period.
2. Thresholds follow the IMF SDDS periodicity and timeliness: CPI 30 days, quarterly GDP 90 days, quarterly labour force survey 90 days (annual LFS: 180 days).

**Status:**

- pass: All three series are released within their thresholds.
- partial: One or two series are within their thresholds.
- fail: None is within its threshold.
- could_not_check: Release dates could not be found for any of the three series.

**Record:** `cpi_lag_days`, `gdp_lag_days`, `lfs_lag_days`, `reference_periods`

## Q3 Consistency

**Dimension:** 2.2 Quality control procedures. **Method:** M+H. **Severity if it fails:** low. **Since:** kit 1.0.

Is the same headline figure shown the same way on the homepage, the release, the indicator portal and the SDG portal?

**Where to look:** Homepage key figures, the latest release, the indicator platform, the SDG portal

**Steps:**

1. Pick two headline figures (CPI inflation and population or GDP growth). Record each value, period and page side by side.
2. Compare only values that refer to the same series and period (evidence rule 7).

**Status:**

- pass: Values agree everywhere they appear, and no page shows an outdated figure as current.
- partial: A page shows an older vintage or stale figure as current, or differences are explained by vintage.
- fail: Conflicting values for the same series and period.
- could_not_check: Fewer than two places that show the same figure could be read.

**Record:** `figures_compared`, `values`

**Framework items:** ai4data_ai_ready_data Trustworthy

**AI4Data materials:** [Anomaly Detection in Data](https://worldbank.github.io/ai4data/docs/anomaly-detection/); [Proof-Carrying Numbers](https://worldbank.github.io/ai4data/docs/pcn/)

## Q4 Revision notes

**Dimension:** 2.2 Quality control procedures. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Are revision policies and revision notes published for headline series?

**Where to look:** Revision policy page; notes in the latest CPI and GDP releases

**Steps:**

1. Look for a revision policy and for revision notes in the latest CPI and GDP releases.

**Status:**

- pass: A revision policy and revision notes on headline series are both published.
- partial: Only one of the two.
- fail: Neither was found after the known paths and the site search.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `revision_policy`, `revision_notes_series`

**Framework items:** speed En.4, ai4data_ai_ready_data Reusable, ai4data_ai_ready_data Trustworthy, ai4data_cookbook 3 Understand, ai4data_cookbook 5 Trust, unece_hlgmos Reliability, traceability and transparency

**AI4Data materials:** [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## Q5 Quality information and corrections

**Dimension:** 2.2 Quality control procedures. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.1.

Are quality reports, known limitations and corrections published, and can users report an error?

**Where to look:** Quality page, quality assurance framework, quality reports or methodological notes for CPI, GDP and the labour force survey; Observation status flags in tables and API responses (provisional, estimated, break); Errata, corrections or 'notice' pages; contact or feedback forms that name errors; statements correcting misuse of statistics

**Steps:**

1. Look for a quality assurance framework and for a quality report or quality indicators on two headline series.
2. In one API response or downloadable table from A1 or A2, check whether observations carry status flags.
3. Look for an errata or corrections page and for a channel to report errors or misuse; record the latest correction date if any.
4. Do the second pass on any quoted policy text.

**Status:**

- pass: Quality reports or indicators for headline series are published, observation status is machine-readable, and corrections are published.
- partial: One or two of the three.
- fail: None of the three found after the known paths and the site search.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `quality_framework`, `quality_reports_series`, `status_flags_machine_readable`, `corrections_page`, `error_report_channel`, `latest_correction`

**Framework items:** speed En.3, ccsa R.8, ccsa R.11, ccsa R.36, ai4data_ai_ready_data Trustworthy, ai4data_cookbook 5 Trust

**AI4Data materials:** [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust); [Anomaly Detection in Data](https://worldbank.github.io/ai4data/docs/anomaly-detection/)

## Q6 Versions and change logs

**Dimension:** 2.2 Quality control procedures. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.1.

Can a user or an agent tell which version of a dataset a figure came from, and what changed since?

**Where to look:** Version numbers, release dates and 'last updated' fields on the flagship records from M2; Change logs, release notes, vintage or real-time databases, archived releases; API documentation for version or vintage parameters; SDMX dataflow versions; DDI version statements; Update notifications: RSS, email alerts, API change feeds

**Steps:**

1. For the four flagship records, record whether a version or vintage and a last-updated date are shown.
2. Look for a change log or release notes for data and for the API, and for archived earlier releases or vintages of one headline series.
3. Check the API documentation (A3) for a version or vintage parameter.
4. Note any update notification channel.

**Status:**

- pass: Flagship records show a version or date, earlier releases or vintages of a headline series can be retrieved, and a change log exists.
- partial: Dates only, or a change log without retrievable earlier releases, or the reverse.
- fail: No version, date or change log found on the flagship records.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `records_with_version`, `records_with_date`, `change_log`, `vintages_available`, `api_version_parameter`, `update_notifications`

**Framework items:** speed En.4, ccsa R.2, ccsa R.4, ccsa R.18, ccsa R.22, ccsa R.23, ai4data_ai_ready_data Trustworthy, ai4data_cookbook 5 Trust, imf_statgpt Data governance and ownership, unece_hlgmos Reliability, traceability and transparency

**AI4Data materials:** [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust)

## Q7 Disaggregation

**Dimension:** 2.2 Quality control procedures. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.2.

Are key indicators published by sex, age group and subnational area, in a form a machine can read?

**Where to look:** Indicator platform, data portal tables and API; Statistical tables of the latest census, labour force survey and household survey reports; The SDG portal, when the office runs one

**Steps:**

1. Take six indicators in this order: total population; unemployment rate; labour force participation rate; poverty headcount rate; school attendance or enrolment rate; literacy rate. Reserve, when the office does not produce one: infant mortality rate, births.
2. For each, look for the latest edition broken down by sex, by age group and by the first subnational level (region, province or state): indicator platform and API first, then data tables, then reports.
3. Record each of the 18 cells as machine (table on a web page, CSV or Excel, API or database query), pdf_only, or none, with the year and the address.
4. Grade with tools/disagg.py, which counts the cells and applies the status rules.

**Status:**

- pass: At least 5 of the 6 indicators are published by sex and by subnational area in machine-readable form, and at least 4 by age group.
- partial: Neither pass nor fail: some breakdowns are machine-readable, or most exist only in PDF reports.
- fail: At most one indicator has any breakdown at all (machine-readable or PDF).
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `indicators_checked`, `by_sex_machine`, `by_age_machine`, `by_region_machine`, `pdf_only_cells`, `none_cells`

Full protocol: `protocols/q7-disaggregation.md`.

Note: Breakdowns that exist only in PDF tables count for partial, not pass: people can read them, agents and analysts cannot reuse them easily. Representativeness of the data itself needs a deep dive.

**Framework items:** ai4data_ai_ready_data Inclusive, imf_statgpt Open data and APIs

**AI4Data materials:** [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework); [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## A1 API endpoints

**Dimension:** 2.4 API access. **Method:** M. **Severity if it fails:** high. **Since:** kit 1.0.

Do public APIs answer with records for the main data products?

**Where to look:** NADA /index.php/api/catalog/search, PxWeb /api/v1 and /api/v2, SDMX /rest/dataflow, CKAN /api/3/action/package_list, ArcGIS Hub /api/feed and OGC endpoints, OpenAPI files

**Steps:**

1. Run tools/probe.py with --api on each portal host. Record request, HTTP status and record count.
2. Try one documented call that should return headline data (CPI or GDP) when docs exist.

**Status:**

- pass: A documented API returns records for at least two main data products (CPI, GDP, labour force, microdata catalog).
- partial: An API exists but errors, returns no records, or covers only one product.
- fail: No public API found.
- could_not_check: API hosts refused the request on every allowed route.

**Record:** `endpoints_probed`, `endpoints_answering`, `records_returned`, `products_covered`

**Framework items:** speed En.2, speed En.6, ccsa R.17, ccsa R.22, ccsa R.24, ai4data_ai_ready_data Accessible, ai4data_cookbook 2 Retrieve, imf_statgpt Open data and APIs, unece_hlgmos Technology and data

**AI4Data materials:** [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [NADA catalog](https://nada.ihsn.org/)

## A2 Open formats

**Dimension:** 2.4 API access. **Method:** M. **Severity if it fails:** high. **Since:** kit 1.0.

In which formats are the headline series published?

**Where to look:** Latest CPI, GDP and labour force releases and their download pages; time series pages

**Steps:**

1. For CPI, GDP and labour force record every format offered: CSV, JSON, SDMX, XLSX/XLS, ASCII/TXT, PDF, image.

**Status:**

- pass: All three headline series are offered in an open machine-readable format (CSV, JSON or SDMX).
- partial: Some are in an open format, or only Excel or zipped text files are offered.
- fail: The headline series are PDF or images only.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `formats_by_series`

**Framework items:** speed En.6, ccsa R.22, ai4data_ai_ready_data Accessible, ai4data_cookbook 2 Retrieve

**AI4Data materials:** [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve)

## A3 API documentation

**Dimension:** 2.4 API access. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.0.

Is API documentation reachable and current?

**Where to look:** API docs pages, OpenAPI or Swagger files, developer pages

**Steps:**

1. Open the docs and try one example call from them.

**Status:**

- pass: Docs are reachable, list endpoints with examples, and an example call works.
- partial: Docs exist but are broken, outdated or the example call fails.
- fail: No API documentation found.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `docs_url`, `openapi_spec`, `example_call_ok`

**Framework items:** speed En.6, ccsa R.17, ccsa R.22, ai4data_ai_ready_data Interoperable, ai4data_cookbook 2 Retrieve, imf_statgpt Open data and APIs

**AI4Data materials:** [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve)

## G1 AI access points

**Dimension:** 2.5 Agentic AI access and GenAI for dissemination. **Method:** M+L. **Severity if it fails:** high. **Since:** kit 1.0.

Can AI assistants and agents reach the office's data through a dedicated access point?

**Where to look:** /llms.txt on each host; MCP endpoints and their documentation; chatbot or assistant pages; documented agent endpoints

**Steps:**

1. Run tools/probe.py for llms.txt.
2. Look for MCP server pages and AI assistant links on each portal. If an MCP server is documented and open, list its tools and make one search call; record the result count.
3. If a chatbot exists, ask it one question about the latest headline figure and record the answer and whether it cites a source.

**Status:**

- pass: An MCP server or documented agent endpoint returns results to a test call.
- partial: An AI access point exists but is limited: llms.txt only, an empty MCP server, or a chatbot that covers only some publications.
- fail: No llms.txt, MCP server, agent endpoint or chatbot found.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `llms_txt`, `mcp_endpoint`, `mcp_tools`, `mcp_test_results`, `chatbot`, `chatbot_test`

**Framework items:** speed En.6, ccsa R.20, ccsa R.38, ai4data_ai_ready_data Accessible, ai4data_cookbook 2 Retrieve, ai4data_cookbook 4 Ask, unece_hlgmos Technology and data

**AI4Data materials:** [Model Context Protocol (MCP)](https://worldbank.github.io/ai4data/docs/mcp/); [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask)

## G2 AI crawler policy

**Dimension:** 2.5 Agentic AI access and GenAI for dissemination. **Method:** M. **Severity if it fails:** low. **Since:** kit 1.0.

Does robots.txt block AI crawlers?

**Where to look:** /robots.txt on the main site and each data portal host

**Steps:**

1. Run tools/probe.py; it parses robots.txt for the AI user agents listed in spec/enums.json ai_user_agents and for a site-wide Disallow.

**Status:**

- pass: No AI crawler is blocked on the main site or the data portals.
- partial: Some AI crawlers are blocked, or the policy differs between hosts.
- fail: All AI crawlers are blocked, or the whole site is disallowed for all agents.
- could_not_check: robots.txt could not be fetched on any host.

**Record:** `hosts_checked`, `ai_agents_blocked`, `site_wide_disallow`

Note: A pass here describes access, not a recommendation: blocking can be a deliberate policy. Raise at the mission.

**Framework items:** ccsa R.37, ai4data_ai_ready_data Accessible

**AI4Data materials:** [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework)

## G3 AI answer test

**Dimension:** 2.5 Agentic AI access and GenAI for dissemination. **Method:** M+H. **Severity if it fails:** medium. **Since:** kit 1.0.

Do public AI assistants give the office's latest official figures, and do they cite the office?

**Where to look:** Two or three public AI assistants the team can use; the official values found in Q2 and Q3

**Steps:**

1. Run the fixed 20-question protocol in protocols/g3-answer-test.md.
2. Grade each answer against the official value: correct, outdated, wrong or no answer; record whether the office is cited.
3. Record assistant name, version or date, and whether web search was on.

**Status:**

- pass: 70 percent or more of answers are correct and at least half cite the office.
- partial: From 30 to 69 percent correct, or 70 percent correct but fewer than half cite the office.
- fail: Under 30 percent correct.
- could_not_check: No public assistant was available to the run, or the test was skipped. Say which.

**Record:** `assistants`, `questions`, `correct`, `outdated`, `wrong`, `no_answer`, `cites_office`

Full protocol: `protocols/g3-answer-test.md`.

**Framework items:** ccsa R.37, ai4data_ai_ready_data Trustworthy, ai4data_cookbook 5 Trust, ai4data_cookbook 6 Evaluate, unece_hlgmos Reliability, traceability and transparency

**AI4Data materials:** [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate); [Proof-Carrying Numbers](https://worldbank.github.io/ai4data/docs/pcn/); [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust)

## L1 Licence statements

**Dimension:** 2.6 Data licensing. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.0.

Is a licence stated on each portal, and is it the same everywhere?

**Where to look:** Terms, copyright, disclaimer and licence pages and footers of every portal; licence fields in metadata

**Steps:**

1. Quote the licence or terms line from each portal in the estate.
2. Name the licence when it is a standard one (CC BY 4.0, CC0, ODbL, OGL).

**Status:**

- pass: A named open licence is stated on every data portal and they agree.
- partial: A licence on some portals only, custom permissive terms instead of a named licence, or portals disagree.
- fail: No licence anywhere, or 'All rights reserved' on the data portals.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `licence_by_portal`, `named_licence`, `consistent`

**Framework items:** speed En.6, ccsa R.3, ccsa R.15, ccsa R.16, ccsa R.35, ai4data_ai_ready_data Accessible, ai4data_ai_ready_data Reusable, ai4data_cookbook 5 Trust, imf_statgpt Data governance and ownership, unece_hlgmos Sharing

**AI4Data materials:** [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust)

## L2 Microdata access tiers

**Dimension:** 2.6 Data licensing. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Are microdata access tiers (public use, licensed, enclave) and their conditions stated?

**Where to look:** Microdata catalog access policy, terms of use, data request pages

**Steps:**

1. Quote the policy text for each tier offered.

**Status:**

- pass: Access tiers and their conditions are stated.
- partial: Some access information, but tiers or conditions are unclear or the policy pages were not all read.
- fail: No access policy found although microdata are offered.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `tiers`, `policy_url`

**Framework items:** ai4data_ai_ready_data Reusable

## S1 Statistics strategy

**Dimension:** 1.1 Strategy and governance. **Method:** L. **Severity if it fails:** medium. **Since:** kit 1.0.

Is a current statistics strategy (NSDS) online, and does it mention AI, open data or data governance?

**Where to look:** NSDS or strategic plan page; annual work programme; annual report

**Steps:**

1. Find the current strategy (covering the audit year). Read it and quote the lines on AI, data science, open data and data governance.

**Status:**

- pass: A current strategy is online and mentions AI or data science.
- partial: A current strategy without AI, or AI plans found only in other documents, or the strategy was found but not read.
- fail: No current strategy found.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `document`, `period`, `mentions`

Note: Pillar I: desk signal only, no level.

**Framework items:** speed S.1, speed P.3, unece_hlgmos Governance and ethics

**AI4Data materials:** [WBG AI-Readiness Assessment Framework for NSOs](https://worldbank.github.io/ai4data/assessment-framework/); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso)

## S2 National AI policy

**Dimension:** 1.1 Strategy and governance. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Is there a national AI policy or strategy, and does it link to statistics?

**Where to look:** Ministry of ICT or digital economy; OECD.AI policy observatory; national news

**Steps:**

1. Record title, status (in force, draft, withdrawn), date and any mention of the statistics office or official data.

**Status:**

- pass: A national AI policy is in force and names official statistics, the office or data infrastructure.
- partial: A policy is in force but does not link to statistics, or only a draft exists.
- fail: No national AI policy, or it was withdrawn.
- could_not_check: Sources could not be read.

**Record:** `title`, `status`, `date`, `mentions_statistics`

Note: Pillar I: national context only.

**Framework items:** speed S.1, oxford_insights National AI Strategy, oxford_insights AI Ethics Principles published

## S3 Laws published

**Dimension:** 1.2 Legal environment. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Are the statistics law and the data protection law published?

**Where to look:** Office's legal page; national gazette; data protection authority

**Steps:**

1. Record the statistics act (number, year, amendments) and the data protection act, with links.

**Status:**

- pass: Both laws are published and current.
- partial: Only one of the two was found, or the published file is missing.
- fail: Neither was found.
- could_not_check: Sources could not be read.

**Record:** `statistics_law`, `data_protection_law`

Note: Pillar I: desk signal only.

**Framework items:** speed S.2, oxford_insights Data protection regulation

## S4 Platform health

**Dimension:** 1.4 Technical environment. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Are the office's platforms secure, responsive, current and readable?

**Where to look:** Every portal in the estate

**Steps:**

1. Run tools/probe.py with --links on each portal: https, response time (median of three), broken links among up to 50 same-host links on the home page, end-of-life software (NADA 4.x, Nesstar, DevInfo, old CMS versions in headers), pages that need JavaScript.

**Status:**

- pass: All portals use https, none runs end-of-life software, and under 5 percent of sampled links are broken.
- partial: Any one of: a portal on http, end-of-life software, 5 percent or more broken links, or content that needs JavaScript.
- fail: The main site or main data portal is down, or the main data portal runs end-of-life software over http.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `https_by_portal`, `median_response_ms`, `broken_links`, `eol_software`, `js_only_pages`

**Framework items:** speed En.5, speed En.10, ccsa R.27, ai4data_cookbook 9 Sustain, unece_hlgmos Robustness, security and safety

**AI4Data materials:** [Cookbook ch. 9 Sustain](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/sustain)

## S5 NSDS funding

**Dimension:** 1.5 Funding and resources. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.0.

Is the statistics plan funded, and do Bank or donor projects fund statistics?

**Where to look:** UN SDG Global Database, series SG_STT_NSDSFND (17.18.3); PARIS21 NSDS status; World Bank projects; annual report and budget speech

**Steps:**

1. Pull 17.18.3 for the country with tools/fetch_external.py or by hand.
2. List World Bank or donor projects that fund statistics, with dates.
3. Quote budget statements from the office's annual report.

**Status:**

- pass: 17.18.3 reports a plan that is fully funded and under implementation.
- partial: A plan under implementation but not fully funded, or published budget concerns.
- fail: No plan, or the plan is not funded.
- could_not_check: No funding source could be read.

**Record:** `sdg_17_18_3`, `projects`, `budget_statements`

Note: Pillar I: desk signal only.

**Framework items:** speed S.4

## S6 Partners named

**Dimension:** 1.6 Partnerships. **Method:** L. **Severity if it fails:** low. **Since:** kit 1.0.

Which partners are named on the office's sites and reports?

**Where to look:** Partners page, annual report, project pages, news

**Steps:**

1. List partners and what each supports. Mark those working on AI, data dissemination or open data.

**Status:**

- pass: At least one named partner supports AI or data dissemination.
- partial: Partners are named, but none on AI or dissemination.
- fail: No partners named.
- could_not_check: Sources could not be read.

**Record:** `partners`

Note: Pillar I: desk signal only.

**Framework items:** speed S.3, ccsa R.31

## S7 Skills

**Dimension:** 1.3 Skills and capacity. **Method:** L. **Severity if it fails:** medium. **Since:** kit 1.0.

What public signals exist about staff skills and capacity?

**Where to look:** Annual report (vacancy rate, staff numbers, training), data science or AI unit pages, job adverts

**Steps:**

1. Quote figures on staffing and any data science or AI unit.

**Status:**

- pass: Public evidence of a data science or AI unit, or staff trained in those skills, and no reported capacity crisis.
- partial: Mixed signals, for example AI plans alongside a high vacancy rate.
- fail: Public evidence of severe capacity gaps and no data science capacity.
- could_not_check: No public signal. This is expected: the mission covers skills.

**Record:** `vacancy_rate`, `staff`, `units`, `training`

Note: Pillar I: the design leaves skills to the mission; record only what is public.

**Framework items:** speed E.1, speed E.2, ccsa R.28, ccsa R.29, unece_hlgmos Skills

**AI4Data materials:** [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso)

## S8 AI and data governance policies

**Dimension:** 1.1 Strategy and governance. **Method:** L. **Severity if it fails:** medium. **Since:** kit 1.1.

Has the office published its own rules for data and AI: a data or AI strategy, ethics principles, a governance body or an ethics or privacy impact procedure?

**Where to look:** About, governance, policies and legal pages; data governance or data management policy; Ethics committee or statistical ethics board pages, with terms of reference or members; AI policy, AI-use policy, generative AI guidance, responsible AI or ethics principles; Privacy notice, data protection impact assessment (DPIA) template or procedure, confidentiality policy

**Steps:**

1. Search the site and one web search ('<office> AI policy', '<office> ethics committee', '<office> data governance policy').
2. Record each document found: kind (data or AI strategy, AI-use policy, ethics principles, governance body, DPIA or ethics procedure, data governance policy), title, date and status.
3. Quote the passage that says the rule applies to AI, machine learning or new data sources, if any.
4. Do the second pass on each quote.

**Status:**

- pass: A published AI-use policy or ethics principles that cover AI, and a named body or procedure that reviews AI or new-data projects.
- partial: Only one of the two, or only a general data governance or privacy policy that does not mention AI.
- fail: No data governance, ethics or AI policy found after the known paths, the site search and a web search.
- could_not_check: Policy pages could not be loaded. Most offices do not publish these: record what was tried.

**Record:** `documents`, `ai_use_policy`, `ethics_principles`, `governance_body`, `impact_assessment_procedure`, `data_governance_policy`

Note: Pillar I: desk signal only, no level. Whether a body works in practice is a mission question.

**Framework items:** speed P.3, speed P.4, speed P.5, speed En.1, ccsa R.13, ccsa R.20, ai4data_cookbook 8 Govern, oxford_insights AI Ethics Principles published, oxford_insights Data governance policy for public administration, unece_hlgmos Governance and ethics

**AI4Data materials:** [Cookbook ch. 8 Govern](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/govern)

## S9 Transparency of AI use

**Dimension:** 1.1 Strategy and governance. **Method:** L. **Severity if it fails:** medium. **Since:** kit 1.1.

Does the office say publicly where it uses AI: a register of AI models or components, notes in methodology, or labels on AI-made content?

**Where to look:** AI register, algorithm register or 'how we use AI' page; Methodology notes of releases that use machine learning (coding, imputation, nowcasting, satellite data); Chatbot or assistant pages: disclosure that answers are AI-generated, sources shown, limits stated; National algorithm or AI register run by government, filtered to the office

**Steps:**

1. Search the site and the national AI or algorithm register, if one exists, for the office's AI uses.
2. In the methodology of two releases most likely to use ML (classification coding, nowcasts, imputation), look for a statement of the method and its checks.
3. If G1 found a chatbot, record whether it says it is AI, shows sources and states its limits.
4. Do the second pass on each quote.

**Status:**

- pass: A public register or list of the office's AI uses exists, or every AI use found is disclosed in its methodology and any assistant labels its answers and shows sources.
- partial: Some AI uses are disclosed and others found are not, or an assistant does not label answers or show sources.
- fail: The office uses AI in public outputs (found in S10 or G1) with no disclosure.
- could_not_check: Pages could not be loaded.
- not_applicable: No AI use found in S10 or G1: nothing to disclose. Raise as a mission question.

**Record:** `register_url`, `uses_listed`, `uses_found_undisclosed`, `methodology_disclosures`, `assistant_labels_answers`, `assistant_shows_sources`

Note: Run after S10 and G1. Pillar I: desk signal only.

**Framework items:** speed P.6, ccsa R.13, ccsa R.20, ai4data_ai_ready_data Trustworthy, ai4data_cookbook 8 Govern, oxford_insights Algorithmic transparency, unece_hlgmos Reliability, traceability and transparency

**AI4Data materials:** [Cookbook ch. 8 Govern](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/govern)

## S10 AI work in practice

**Dimension:** 1.3 Skills and capacity. **Method:** L+H. **Severity if it fails:** low. **Since:** kit 1.1.

What AI or machine-learning work has the office made public, and has any of it reached regular production?

**Where to look:** News, innovation lab or data science unit pages, annual report; Methodology notes and working papers; conference papers (IAOS, UNECE, ISI, regional statistics weeks); Partner pages: PARIS21, UNSD, regional commissions, Bank and donor projects; Code repositories found in S12

**Steps:**

1. List each AI or ML project found: what it does, the GSBPM phase it supports, stage (idea, pilot, production) and source.
2. Count a use as production only when a regular release states that it uses the method.
3. Note any stated selection criteria, business case or evaluation of a project.

**Status:**

- pass: At least one AI or ML use is in regular production, documented in a release or methodology.
- partial: Pilots or experiments are published but none is stated to be in production.
- fail: No AI or ML work found after the known paths, the site search and a web search.
- could_not_check: Sources could not be read.

**Record:** `projects`, `in_production`, `pilots`, `gsbpm_phases`, `selection_or_evaluation_stated`

Note: Pillar I: desk signal only. How projects are chosen, justified and moved to production is a mission question (SPEED D.1 to D.4).

**Framework items:** speed D.1, speed D.3, ccsa R.33, ccsa R.34

**AI4Data materials:** [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso); [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice)

## S11 Data access mandate

**Dimension:** 1.2 Legal environment. **Method:** L+H. **Severity if it fails:** medium. **Since:** kit 1.1.

Does the statistics law let the office obtain administrative and other non-survey data, and are its data-sharing agreements public?

**Where to look:** Statistics law found in S3: sections on access to administrative records, obligation to supply data, confidentiality; Pages on memoranda of understanding or data-sharing agreements; annual report; national data strategy or data governance law

**Steps:**

1. In the statistics law, quote the section that gives (or limits) access to administrative data held by other bodies, and any mention of private or new data sources.
2. List data-sharing agreements named on the office's sites or reports (partner, data, year).
3. Do the second pass on each quote; legal reading always needs staff review.

**Status:**

- pass: The law gives the office explicit access to administrative data, and data-sharing agreements are listed publicly.
- partial: Explicit access in law but no agreements listed, or agreements listed but the law is silent or limited.
- fail: The law is silent on or restricts access to non-survey data and no agreements are named.
- could_not_check: The law text could not be read (S3 could not check), or only an older version was found.

**Record:** `law_section`, `admin_data_access`, `private_data_mentioned`, `agreements_listed`, `agreements`

Note: Pillar I: desk signal only. Whether data holders comply is a mission question.

**Framework items:** speed S.3, speed P.1, speed P.2

## S12 Open-source code

**Dimension:** 1.6 Partnerships. **Method:** M+L. **Severity if it fails:** low. **Since:** kit 1.1.

Does the office publish code or take part in shared open-source tools for statistics?

**Where to look:** Links to GitHub, GitLab or other code hosts on the office's sites; A web search and a code-host search for the office's name and short name; Membership or contributions named in shared tool communities (SDMX, Open SDG, NADA, Survey Solutions, .Stat Suite, R or Python packages)

**Steps:**

1. Find any code organisation or account the office runs; confirm it is the office's (linked from its site or named in its README).
2. Record public repositories, the latest commit date and any licence.
3. List shared open-source tools the office says it uses or contributes to.

**Status:**

- pass: The office runs a public code account with a repository updated in the last two years, or is named as a contributor to a shared open-source tool.
- partial: Only an inactive account, or open-source tools used but no contribution or code published.
- fail: No code or open-source participation found after the known paths and the searches.
- could_not_check: Code hosts or the office's pages could not be reached.

**Record:** `code_accounts`, `repositories`, `latest_commit`, `licences`, `shared_tools`

Note: Pillar I: desk signal only.

**Framework items:** speed S.3, speed E.3, ccsa R.6, ccsa R.27, ccsa R.30, ccsa R.32, ccsa R.34, ai4data_cookbook 9 Sustain, unece_hlgmos Sharing

**AI4Data materials:** [Cookbook ch. 9 Sustain](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/sustain); [worldbank/ai4data repository](https://github.com/worldbank/ai4data)

## S13 Accessibility

**Dimension:** 1.4 Technical environment. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.2.

Can people who use screen readers or keyboards use the main site and data pages, and do charts have a table or text alternative?

**Where to look:** Home page, catalog search results page, and one flagship indicator or table page with a chart (from Q7 or G3); An accessibility statement on the main site

**Steps:**

1. Run tools/pagecheck.py a11y on the three pages (on saved copies from the cloud browser where the content needs JavaScript). It records page language, title, images without alt text, form fields and search boxes without a label, links and buttons without text, heading structure, and charts with no text alternative.
2. On the chart page, read whether each chart offers a data table, a download or a text description beside it.
3. In the cloud browser, reach the catalog search box with the Tab key and run a search with Enter; record whether it worked.
4. Look for an accessibility statement; record its address and date.
5. Grade with tools/pagecheck.py a11y-grade, or by the status rules on the six criteria: language set, fields labelled, 90 percent of images with alt text, headings present, chart alternative, keyboard search.

**Status:**

- pass: All six criteria are met on every page checked.
- partial: One or two criteria are not met.
- fail: Three or more criteria are not met.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `pages_checked`, `criteria_failed`, `images_missing_alt`, `unlabelled_fields`, `charts_without_alternative`, `keyboard_search_ok`, `accessibility_statement`

Full protocol: `protocols/s13-accessibility.md`.

Note: A spot check against WCAG 2.1 success criteria 1.1.1, 1.3.1, 2.1.1, 2.4.2, 3.1.1 and 4.1.2, not a conformance audit. The same page structure that helps screen readers helps AI agents read the page.

**Framework items:** speed En.6, ai4data_ai_ready_data Inclusive

**AI4Data materials:** [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso)

## S14 Low bandwidth

**Dimension:** 1.4 Technical environment. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.2.

Can the main pages and a typical download be used on a slow mobile connection?

**Where to look:** The three pages from S13; One typical download: the headline CPI or labour force table file from Q7 or A2

**Steps:**

1. Run tools/pagecheck.py weight on the three pages: total bytes, number of requests, compression of text resources, mobile layout (viewport), largest resource, and estimated load time on the kit's slow mobile profile (1.6 Mbit/s, 150 ms round trip). If the page needs JavaScript or the probe is blocked, read transferred bytes in the cloud browser and record retrieved_via headless_browser.
2. For the download, record file size and format, whether the size is shown before downloading, and whether a lighter option exists (CSV beside Excel, a filtered extract, a compressed file, or an API query for a subset).
3. Grade with tools/pagecheck.py weight-grade, or by the status rules.

**Status:**

- pass: Every page is 2 MB or less and loads in an estimated 10 seconds or less, text is compressed, the pages have a mobile layout, and the download shows its size or offers a lighter option.
- partial: A page between 2 and 5 MB or 10 and 30 seconds, text not compressed, no mobile layout, or a download that shows no size and offers no lighter option.
- fail: A main page over 5 MB or over an estimated 30 seconds.
- could_not_check: The page or service could not be loaded by any allowed route (direct request, cloud browser, headless browser, stored copy) after the known paths and the site search were tried. Never report this as missing.

**Record:** `pages_checked`, `max_page_bytes`, `max_estimated_seconds`, `compressed`, `viewport`, `download_size_shown`, `lighter_option`

Full protocol: `protocols/s14-low-bandwidth.md`.

Note: The estimate is a fixed formula so runs compare: round trip times (2 plus one per 6 requests) plus bytes at 1.6 Mbit/s. It is not a field measurement.

**Framework items:** speed En.6, ai4data_ai_ready_data Inclusive

**AI4Data materials:** [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso)

## T1 Standards and methods in use (SPI 5.2)

**Dimension:** 2.1 Metadata standards and classifications. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.3.

Which international statistical standards and methods does the national system use, as scored by the World Bank SPI (dimension 5.2: national accounts, base years, classifications, government finance, monetary statistics, business process)?

**Where to look:** SPI data file (worldbank/SPI on GitHub, 03_output_data/SPI_index.csv), columns SPI.D5.2.1.SNAU to SPI.D5.2.10.GSBP, latest year with values; The office's own methodology pages, to confirm or contest any item scored 0 or 0.5

**Steps:**

1. Run tools/opscheck.py spi-standards --iso3 ISO3 (fetches the SPI file or reads --csv). It records the ten items for the latest year and the two years before, the file's sha256 and a stored copy.
2. For each item scored 0 or 0.5, look on the office's site for its own statement (for example the CPI base period printed in the latest CPI release) and add it as evidence. Where the office's page contradicts the SPI score, keep both and raise an inconsistency finding; do not change the SPI value.
3. Grade with the status rules; opscheck.py prints the grade.

**Status:**

- pass: 8 or more of the 10 items score 1 and none scores 0.
- partial: Fewer than 8 items score 1, or 1 to 3 items score 0.
- fail: 4 or more items score 0.
- could_not_check: The SPI file could not be read by any route, or the country has no SPI values for these items. Never report this as missing.

**Record:** `spi_year`, `items`, `count_full`, `count_half`, `count_zero`, `count_missing`, `office_statements`

Note: SPI scores lag about a year and score the whole national system, not only the office. Item meanings and the offer for each item scored below 1 are in spec/standards.json. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**Framework items:** speed En.2

**AI4Data materials:** [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand)

## T2 IMF data dissemination standard

**Dimension:** 2.2 Quality control procedures. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.3.

Does the country take part in the IMF data standards (e-GDDS, SDDS or SDDS Plus), and does its National Summary Data Page (NSDP) load and carry current data?

**Where to look:** SPI data file, column SPI.D2.1.GDDS (1 SDDS or SDDS Plus, 0.5 e-GDDS, 0 none); IMF Dissemination Standards Bulletin Board country page; The NSDP link on the office's site or the bulletin board; The office's statistics strategy, for plans to move to SDDS

**Steps:**

1. Run tools/opscheck.py spi-standards (the same run as T1 records SPI.D2.1.GDDS).
2. Open the NSDP from the office's site or the bulletin board. Record whether it loads, the latest period shown for two headline categories (CPI and GDP), and whether it offers SDMX.
3. Quote any plan in the statistics strategy to subscribe to SDDS or SDDS Plus.

**Status:**

- pass: SDDS or SDDS Plus subscriber, and the NSDP loads with data no older than the standard's periodicity allows.
- partial: e-GDDS participant; or SDDS subscriber whose NSDP does not load or is out of date.
- fail: No participation in any IMF data standard.
- could_not_check: Neither the SPI file nor the bulletin board could be read. Never report this as missing.

**Record:** `standard`, `spi_d2_1`, `spi_year`, `nsdp_url`, `nsdp_loads`, `nsdp_latest_cpi`, `nsdp_latest_gdp`, `nsdp_sdmx`, `sdds_plan`

Note: The status rules follow the SPI scoring (SDDS 1, e-GDDS 0.5). A loading, current NSDP is what a machine user sees. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**AI4Data materials:** [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards)

## T3 SDMX publication and DSD alignment

**Dimension:** 2.4 API access. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.3.

Does the office publish data in SDMX, through a service or in files, and do its data structures follow a global data structure definition such as the SDG DSD?

**Where to look:** SDMX REST paths on every portal host: /rest/dataflow, /sdmx/rest/dataflow, /ws/public/sdmxapi/rest/dataflow (probe.py --api already tries the first); The NSDP (often SDMX-backed); SDG reporting repositories (Open SDG sites keep SDMX-ML inputs and a DSD file); Data portal export menus

**Steps:**

1. For each SDMX service or file found, run tools/opscheck.py sdmx PATH_OR_URL. It parses SDMX-ML 2.1 structure and data messages, lists data structures, dataflows and code lists by maintenance agency, and compares each DSD's dimensions with the global DSDs in spec/standards.json.
2. Record whether the SDMX is served by a live service run by the office, published as files, or only exists on a partner's platform.
3. Grade with the status rules; opscheck.py prints the grade from the analysis and the flags --service and --third-party.

**Status:**

- pass: A live SDMX service run by the office answers, and at least one dataflow uses a global DSD or a national DSD whose dimensions match a global DSD.
- partial: SDMX is published only as files, or only on a partner's platform, or the service uses national DSDs that match no global DSD.
- fail: No SDMX publication found after the known paths, the NSDP, the SDG platform and a web search.
- could_not_check: SDMX hosts refused every allowed route. Never report this as missing.

**Record:** `sources`, `service_live`, `third_party_only`, `dsds`, `global_match`, `agencies`, `dataflows`

Note: Alignment is a dimension-set comparison, so it is the same on every run. A DSD maintained by the office but copied from a global one counts as aligned and is reported as such. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**Framework items:** speed En.2, ccsa R.2, imf_statgpt AI-ready data models and metadata

**AI4Data materials:** [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards)

## T4 Classification versions

**Dimension:** 2.1 Metadata standards and classifications. **Method:** M+L. **Severity if it fails:** low. **Since:** kit 1.3.

Which version of each international classification do the office's metadata and data structures name for prices, labour and national accounts, and are any of them superseded?

**Where to look:** DDI export of the latest labour force survey (M2 sample); The latest CPI release or methodology note; National accounts methodology note or GDP release

**Steps:**

1. Save each source as text or XML in snapshots/, then run tools/opscheck.py classif --domain prices=FILE --domain labour=FILE --domain national_accounts=FILE. It matches the patterns in spec/standards.json (ISIC, ISCO, COICOP, ICSE, ICLS labour framework, SNA, ISCED, CPC, BPM) and marks each match current, previous or superseded by the kit's dated table.
2. Do not scan the code lists of a DSD copied from a global DSD (for example the SDG DSD): they list every version the global structure allows, such as ISCO-08 and ISCO-88 together, so they show capability, not use. Scan the office's own metadata and releases.
3. Where a source was read only in part, say so in the evidence note and keep the domain as read in part.
4. A reading by a language model (L) of a PDF is allowed when no text copy can be saved; then quote the passage.

**Status:**

- pass: Every domain checked names a current or previous version and none names a superseded one.
- partial: A domain names a superseded version, names a classification without its version, or names none while another domain does.
- fail: No domain checked names any international classification although the series need them.
- could_not_check: No source for any domain could be read. Never report this as missing.

**Record:** `domains`, `matches`, `superseded`, `unversioned`, `read_in_part`

Note: Goes further than M4: M4 asks whether classifications are named; T4 asks which version, domain by domain. The version table carries the date it was set and needs a yearly review. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**Framework items:** speed En.2, ccsa R.2

**AI4Data materials:** [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview)

## T5 Platform lifecycle

**Dimension:** 1.4 Technical environment. **Method:** M. **Severity if it fails:** medium. **Since:** kit 1.3.

Is each data platform in the estate on a supported version, and where one is at end of life, is a supported replacement live and holding the data?

**Where to look:** The estate (C1) and its platform fingerprints (probe.py); spec/platforms.json, the kit's dated lifecycle table

**Steps:**

1. Run tools/opscheck.py lifecycle PROFILE. It matches each portal's platform name and version against spec/platforms.json and lists supported, end-of-life and unknown platforms, and whether each end-of-life platform has a live replacement in the estate with the same role.
2. Confirm unknown platforms by hand; leave them unknown rather than guess.

**Status:**

- pass: No data platform is at end of life.
- partial: An end-of-life platform is still linked, but a supported platform with the same role is live and not empty.
- fail: A data platform at end of life has no live, non-empty replacement with the same role.
- could_not_check: No platform in the estate could be identified. Never report this as missing.

**Record:** `supported`, `end_of_life`, `unknown`, `replacements`

Note: S4 notes end-of-life software as one sign of platform health; T5 turns it into a migration status that fixes the timing and size of tool support. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**Framework items:** speed En.10

**AI4Data materials:** [NADA catalog](https://nada.ihsn.org/); [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice)

## I1 Statistics plan cycle

**Dimension:** 1.5 Funding and resources. **Method:** M+L. **Severity if it fails:** medium. **Since:** kit 1.3.

Where is the country in its statistics plan (NSDS) cycle: when does the current plan end, when is its mid-term review, and is it funded and under implementation?

**Where to look:** The plan itself (S1); PARIS21 NSDS status page; SPI data file, SPI.D5.5.DIFI (dimension 5.5, finance); UN SDG database, series SG_STT_NSDSFND (17.18.3)

**Steps:**

1. Quote the plan's period. Convert fiscal years to dates (the office's fiscal year start goes in the record).
2. Run tools/opscheck.py nsds --start YYYY-MM-DD --end YYYY-MM-DD --audit-date YYYY-MM-DD [--funded 1|0] [--midterm YYYY-MM-DD]. It computes months left, the mid-term point (the plan's halfway date unless a date is quoted), and the design window for the next plan (18 months before the end).
3. Record the SPI finance value and SG_STT_NSDSFND where they can be read.

**Status:**

- pass: A plan is in force on the audit date with more than 24 months left, and a published source shows it funded and under implementation.
- partial: A plan is in force but 24 months or less remain, or no source shows it funded.
- fail: No plan is in force on the audit date.
- could_not_check: No plan or plan status could be read. Never report this as missing.

**Record:** `plan`, `start`, `end`, `months_left`, `midterm_point`, `next_design_window`, `funded_source`, `spi_d5_5`

Note: The status describes where the plan stands, not how well the office runs it. The dates tell staff when support can be built into the plan: a mid-term review or the design of the next plan. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status.

**Framework items:** speed S.4

**AI4Data materials:** [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso)

## I2 World Bank financing for statistics

**Dimension:** 1.5 Funding and resources. **Method:** M. **Severity if it fails:** low. **Since:** kit 1.3.

Does a World Bank operation finance the national statistical system now or in the pipeline, and when does it close?

**Where to look:** World Bank projects API: search.worldbank.org/api/v2/projects, by country code, all active and pipeline projects, with the objective (pdo) and abstract; World Bank documents API (search.worldbank.org/api/v2/wds): the appraisal or program document of each screen candidate, as plain text; Project pages for any match

**Steps:**

1. Stage 1, project text. Run tools/opscheck.py wbprojects --iso2 CC --audit-date YYYY-MM-DD. It pages through every active and pipeline project, keeps the name, objective (pdo) and abstract, and stores each response with its sha256. If the API is refused, open the same query in the browser, save what it shows (fl=id,pdo adds the objective) and run with --json FILE.
2. Stage 2, screen. The tool labels each project with the fixed patterns in spec/standards.json (wb_patterns) and scores its text against the fixed seed descriptions (wb_screen) with a stdlib TF-IDF cosine. A project is a candidate when its score reaches the cutoff for that backend or a pattern matches. Scores, cutoff and candidates are stored as i2-screen.json. A neural screen can replace the lexical one with --vectors FILE (embeddings made elsewhere, model named in the file; the cutoff for that model must be set in wb_screen.thresholds).
3. Stage 3, document reading, only for candidates and for projects with no text. Find the appraisal or program document with the documents API (wb_screen.documents_api), read it, and record one verdict per document in a verdicts file: statistics, data_component or none, with an exact quoted passage, where it is, the amount if given, whether the office is named, and who read it. Save the document text in snapshots/ and give doc_snapshot and doc_sha256 when you can; the passage is then checked against it on every rerun. Run wbprojects again with --verdicts FILE. A verdict overrides the pattern label for that project.
4. The verdicts file is a cache: a later audit reuses a verdict when the document is the same (sha256, or URL and date), so each document is read once. Verdicts stay needs_review until a staff member fills reviewed_by.
5. Check the cutoff with tools/opscheck.py wbcalibrate --json FILE --labels CSV on a set labelled by staff from several countries; raise or lower wb_screen.thresholds with a new set_on date. Until that is done, say in the result that the cutoff is provisional.
6. Note regional operations that include the country under project pages, when found.

**Status:**

- pass: An active statistics operation has more than 18 months to closing.
- partial: An active statistics operation closes within 18 months; or statistics are financed only in the pipeline; or only data components of other operations were found.
- fail: No active or pipeline operation finances statistics or data systems.
- could_not_check: The projects API could not be read by any route. Never report this as missing.

**Record:** `active_total`, `pipeline_total`, `statistics_ops`, `data_components`, `nearest_close`, `last_closed_statistics_op`, `screen_backend`, `screen_threshold`, `screen_candidates`, `documents_read`, `not_read`

Note: The status describes financing coverage, not the office's performance. Closing dates in the projects API can lag; the record keeps the date as published. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status. The screen exists because title patterns miss projects whose wording they do not list and the API's sector and theme codes are often empty; it costs nothing for stages 1 and 2 and one document reading per candidate for stage 3.

**Framework items:** speed S.4

**AI4Data materials:** [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice)

## I3 Donor financing for statistics

**Dimension:** 1.6 Partnerships. **Method:** M. **Severity if it fails:** low. **Since:** kit 1.3.

Which donors have committed aid to statistical capacity building (CRS purpose code 16062) for the country in the last three reported years?

**Where to look:** OECD Creditor Reporting System, dataflow OECD.DCD.FSD DSD_CRS@DF_CRS, purpose 16062; CRS bulk files on the OECD site; PARIS21 PRESS country figures; The office's plan or annual report, for partners and amounts

**Steps:**

1. Run tools/opscheck.py crs --iso3 ISO3. It reads the CRS data structure, builds the query for recipient and purpose 16062, stores the response and sums commitments by donor and year. If the API is refused, download the CRS extract by hand and run opscheck.py crs --csv FILE.
2. Record the latest CRS year available; CRS lags a year or more.

**Status:**

- pass: Two or more donors committed to purpose 16062 in the last three reported years.
- partial: One donor committed, or commitments stopped in the latest reported year.
- fail: No commitments to purpose 16062 in the last three reported years.
- could_not_check: The CRS could not be read by any route. Never report this as missing.

**Record:** `crs_years`, `donors`, `commitments_by_donor`, `total_commitments`, `latest_year`

Note: Purpose 16062 misses statistics work inside sector projects, so a fail means no dedicated aid, not no support. Read with I2 and S6. Every evidence record keeps a rerun block (R-EVID-8): the exact request or command, the rule version applied and the extracted values, plus a stored copy and its sha256, so a reviewer can rerun the check and get the same status. Purpose 16062 depends on donors coding statistics correctly. The I2 screen can be applied to CRS project titles and descriptions of other purpose codes to find statistics work coded elsewhere; this is not built in kit 1.3.

**Framework items:** speed S.3, speed S.4

**AI4Data materials:** [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice)
