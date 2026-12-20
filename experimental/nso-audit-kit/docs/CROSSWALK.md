# Readiness frameworks crosswalk

Generated from `spec/frameworks.json`, `spec/mission_question_bank.json` and `spec/ai4data_resources.json` (spec 1.3) by `tools/crosswalk.py --docs`. Do not edit by hand.

What each published AI-readiness framework assesses, and which audit checks see it from public evidence. **covered**: the checks answer it. **partly**: the checks see part; the rest is a mission question. **not_covered**: checkable, but no check yet. **mission**: only the office can answer.

## Summary

| Framework | Items | Covered 1.0 → 1.1 → 1.3 | Partly 1.0 → 1.1 → 1.3 | Not covered 1.0 → 1.1 → 1.3 | Mission only (1.3) |
|---|---|---|---|---|---|
| PARIS21 / TTAI AI Readiness SPEEDometer (SPEED), version 1.0 | 28 | 3 → 5 → 5 | 9 → 18 → 18 | 16 → 0 → 0 | 5 |
| CCSA, AI-Ready Official Statistics (UNSC 57 background paper), recommendations R.1 to R.39 | 39 | 5 → 15 → 15 | 15 → 15 → 16 | 19 → 1 → 1 | 7 |
| AI4Data AI-ready data framework (FAIR plus Trustworthy and Inclusive) | 6 | 4 → 5 → 5 | 1 → 1 → 1 | 1 → 0 → 0 | 0 |
| AI4Data AI-ready dissemination cookbook self-assessment (9 chapters) | 9 | 3 → 6 → 6 | 4 → 3 → 3 | 2 → 0 → 0 | 0 |
| Oxford Insights Government AI Readiness Index (methodology, May 2026) | 6 | 2 → 2 → 2 | 2 → 4 → 4 | 2 → 0 → 0 | 0 |
| IMF, StatGPT: AI for Official Statistics (departmental paper, March 2026) | 3 | 2 → 2 → 2 | 1 → 1 → 1 | 0 → 0 → 0 | 0 |
| UNECE HLG-MOS, Generative AI for Official Statistics (2025) | 6 | 1 → 3 → 3 | 5 → 3 → 3 | 0 → 0 → 0 | 0 |

In 1.0 an item no check could see counted as not covered; 1.1 splits those into new checks, partial checks and mission questions. 1.2 adds five checks on who the data reach: C7 local-language search, Q7 disaggregation, M5 area codes and boundaries, S13 accessibility and S14 low bandwidth. 1.3 adds eight operational checks that inform standards adoption, tools and investment: T1 standards and methods (SPI 5.2), T2 IMF data standard, T3 SDMX and DSD alignment, T4 classification versions, T5 platform lifecycle, I1 statistics plan cycle, I2 World Bank financing and I3 donor financing (CRS 16062). They see few AI-readiness framework items, so the crosswalk changes little.

## Checks added after 1.0

| Check | Since | Dimension | Question | Drawn from |
|---|---|---|---|---|
| C5 Languages | 1.1 | 2.3 Searchable data catalog | Are the office's data, metadata and search offered in the country's main languages? | AI4Data AI-ready data framework: Inclusive; SPEED En.6 (level 10: multilingual discovery); AI4Data cookbook ch. 4 Ask |
| C6 Data-use statistics | 1.1 | 2.3 Searchable data catalog | Does the office publish how its data are used: views, downloads, API calls or citations? | SPEED En.6 (suggested evidence: download and API usage statistics); SPEED D.4; AI4Data cookbook ch. 7 Monitor use |
| C7 Local-language catalog search | 1.2 | 2.3 Searchable data catalog | Can users find the main data products by searching the catalog in the country's own languages, including non-Latin scripts and accented letters? | AI4Data AI-ready data framework: Inclusive; SPEED En.6 (level 10: multilingual discovery); CCSA R.19 semantic search in the catalog; AI4Data cookbook ch. 4 Ask and ch. 6 Evaluate |
| M5 Area codes and boundaries | 1.2 | 2.1 Metadata standards and classifications | Do subnational data carry standard area codes, and is there an official boundary file with the same codes, so the data can be mapped and joined? | CCSA R.2 standard taxonomies and code lists; CCSA R.10 quality checks on geospatial data; AI4Data AI-ready data framework: Interoperable; IMF StatGPT: queries by geography |
| Q5 Quality information and corrections | 1.1 | 2.2 Quality control procedures | Are quality reports, known limitations and corrections published, and can users report an error? | CCSA R.8, R.11, R.36; SPEED En.3 (quality report as evidence); AI4Data AI-ready data framework: Trustworthy; AI4Data cookbook ch. 5 Trust |
| Q6 Versions and change logs | 1.1 | 2.2 Quality control procedures | Can a user or an agent tell which version of a dataset a figure came from, and what changed since? | SPEED En.4; CCSA R.4, R.18, R.22, R.23; AI4Data cookbook ch. 5 Trust |
| Q7 Disaggregation | 1.2 | 2.2 Quality control procedures | Are key indicators published by sex, age group and subnational area, in a form a machine can read? | AI4Data AI-ready data framework: Inclusive; SDG 17.18.1 (disaggregation) and leave no one behind; IMF StatGPT: queries by geography |
| S8 AI and data governance policies | 1.1 | 1.1 Strategy and governance | Has the office published its own rules for data and AI: a data or AI strategy, ethics principles, a governance body or an ethics or privacy impact procedure? | SPEED P.3, P.4, P.5, En.1; CCSA R.13, R.20; Oxford Insights: AI ethics principles published; data governance policy; AI4Data cookbook ch. 8 Govern |
| S9 Transparency of AI use | 1.1 | 1.1 Strategy and governance | Does the office say publicly where it uses AI: a register of AI models or components, notes in methodology, or labels on AI-made content? | SPEED P.6 (level 10: public register); CCSA R.13, R.20; UNECE HLG-MOS GenAI risk: reliability, traceability and transparency; AI4Data cookbook ch. 8 Govern |
| S10 AI work in practice | 1.1 | 1.3 Skills and capacity | What AI or machine-learning work has the office made public, and has any of it reached regular production? | SPEED D.1, D.2, D.3, D.4; WBG framework: adoption and maturity; CCSA R.34 |
| S11 Data access mandate | 1.1 | 1.2 Legal environment | Does the statistics law let the office obtain administrative and other non-survey data, and are its data-sharing agreements public? | SPEED P.1, P.2; SPEED S.3 |
| S12 Open-source code | 1.1 | 1.6 Partnerships | Does the office publish code or take part in shared open-source tools for statistics? | SPEED E.3 (shared code as evidence); CCSA R.27, R.30, R.34; AI4Data cookbook ch. 9 Sustain |
| S13 Accessibility | 1.2 | 1.4 Technical environment | Can people who use screen readers or keyboards use the main site and data pages, and do charts have a table or text alternative? | WCAG 2.1 (W3C), spot check of level A and AA criteria; AI4Data AI-ready data framework: Inclusive; SPEED En.6 (dissemination platform) |
| S14 Low bandwidth | 1.2 | 1.4 Technical environment | Can the main pages and a typical download be used on a slow mobile connection? | AI4Data AI-ready data framework: Inclusive; SPEED En.6 (dissemination platform) |
| T1 Standards and methods in use (SPI 5.2) | 1.3 | 2.1 Metadata standards and classifications | Which international statistical standards and methods does the national system use, as scored by the World Bank SPI (dimension 5.2: national accounts, base years, classifications, government finance, monetary statistics, business process)? | World Bank Statistical Performance Indicators, dimension 5.2 (standards and methods); SPEED En.2 (metadata and data standards) |
| T2 IMF data dissemination standard | 1.3 | 2.2 Quality control procedures | Does the country take part in the IMF data standards (e-GDDS, SDDS or SDDS Plus), and does its National Summary Data Page (NSDP) load and carry current data? | IMF Data Standards Initiatives (e-GDDS, SDDS, SDDS Plus); World Bank SPI indicator 2.1 (data releases) |
| T3 SDMX publication and DSD alignment | 1.3 | 2.4 API access | Does the office publish data in SDMX, through a service or in files, and do its data structures follow a global data structure definition such as the SDG DSD? | SDMX 2.1 and SDG data structure definition (IAEG-SDGs); IMF StatGPT: AI-ready data models (SDMX structures); CCSA R.2 (standard taxonomies and versioned code lists) |
| T4 Classification versions | 1.3 | 2.1 Metadata standards and classifications | Which version of each international classification do the office's metadata and data structures name for prices, labour and national accounts, and are any of them superseded? | UN international statistical classifications (ISIC, ISCO, COICOP, ICSE, CPC, ISCED); System of National Accounts; CCSA R.2 (standard taxonomies and versioned code lists) |
| T5 Platform lifecycle | 1.3 | 1.4 Technical environment | Is each data platform in the estate on a supported version, and where one is at end of life, is a supported replacement live and holding the data? | SPEED En.10 (infrastructure resilience); AI4Data operational playbook, component 7 (tool implementation) |
| I1 Statistics plan cycle | 1.3 | 1.5 Funding and resources | Where is the country in its statistics plan (NSDS) cycle: when does the current plan end, when is its mid-term review, and is it funded and under implementation? | PARIS21 NSDS guidelines; SDG indicator 17.18.3; SPEED S.4 (sustainable financing) |
| I2 World Bank financing for statistics | 1.3 | 1.5 Funding and resources | Does a World Bank operation finance the national statistical system now or in the pipeline, and when does it close? | World Bank projects and operations data; SPEED S.4 (sustainable financing) |
| I3 Donor financing for statistics | 1.3 | 1.6 Partnerships | Which donors have committed aid to statistical capacity building (CRS purpose code 16062) for the country in the last three reported years? | OECD DAC Creditor Reporting System (purpose 16062); PARIS21 Partner Report on Support to Statistics (PRESS); SPEED S.3 (partnerships) and S.4 (financing) |

## Checks by dimension (WBG AI-Readiness Assessment Framework)

| Dimension | Desk view | Checks in 1.0 | Added in 1.1 | Added in 1.2 | Added in 1.3 |
|---|---|---|---|---|---|
| 1.1 Strategy and governance | signals only | S1, S2 | S8, S9 | - | - |
| 1.2 Legal environment | signals only | S3 | S11 | - | - |
| 1.3 Skills and capacity | signals only | S7 | S10 | - | - |
| 1.4 Technical environment | partial | S4 | - | S13, S14 | T5 |
| 1.5 Funding and resources | signals only | S5 | - | - | I1, I2 |
| 1.6 Partnerships | signals only | S6 | S12 | - | I3 |
| 2.1 Metadata standards and classifications | full | M1, M2, M3, M4 | - | M5 | T1, T4 |
| 2.2 Quality control procedures | partial | Q1, Q2, Q3, Q4 | Q5, Q6 | Q7 | T2 |
| 2.3 Searchable data catalog | full | C1, C2, C3, C4 | C5, C6 | C7 | - |
| 2.4 API access | full | A1, A2, A3 | - | - | T3 |
| 2.5 Agentic AI access and GenAI for dissemination | full | G1, G2, G3 | - | - | - |
| 2.6 Data licensing | full | L1, L2 | - | - | - |

## PARIS21 / TTAI AI Readiness SPEEDometer (SPEED), version 1.0

Source read: <https://www.paris21.org/sites/default/files/media/document/2026-04/ttai-self-assessment-methodology-report.pdf>

How it assesses: Self-assessment by the office over 8 to 10 weeks: 5 pillars, 28 indicators scored 2 to 10 from documentary and operational evidence, validated by the head of office.

Use in the audit: Most Pillar I indicators need internal documents; the audit takes what is public and turns the rest into mission questions. Where the office has published SPEED results, record them (external_sources: paris21).

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| S.1 | National Digital and AI Strategy Alignment | covered (S1, S2) | covered: S1, S2 | as 1.1 | - | Desk signal only; coordination minutes are internal. |
| S.2 | Legal and Regulatory Framework | partly (S3) | partly: S3 | as 1.1 | MQ08 | The laws can be found; the office's analysis of their effect cannot. |
| S.3 | National Data Ecosystem and Partnerships | partly (S6) | partly: S6, S11, S12 | partly: S6, S11, S12, I3 | MQ17 |  |
| S.4 | Sustainable Financing and Procurement | partly (S5) | partly: S5 | partly: S5, I1, I2, I3 | MQ16 | Procurement rules are a mission question. |
| P.1 | Legal Mandate for Data Access | not_covered | covered: S11 | as 1.1 | MQ07 | S11 reads the law; whether data holders comply is asked at the mission. |
| P.2 | Formal Data-Sharing Agreements | not_covered | partly: S11 | as 1.1 | MQ07 | Only agreements the office lists publicly can be seen. |
| P.3 | Institutional Data and AI Strategy | partly (S1) | covered: S1, S8 | as 1.1 | MQ03 |  |
| P.4 | AI Governance and Ethics Committee | not_covered | partly: S8 | as 1.1 | MQ01 | S8 finds a body's terms of reference; whether it meets is asked. |
| P.5 | Ethics-by-Design Process (DPIA) | not_covered | partly: S8 | as 1.1 | MQ01 | A published DPIA template or procedure counts; use in practice is asked. |
| P.6 | AI Algorithm and Model Register | not_covered | partly: S9 | as 1.1 | MQ02 | S9 finds a public register (SPEED level 10); the internal register is asked. |
| E.1 | Foundational Data and AI Literacy | partly (S7) | partly: S7 | as 1.1 | MQ10 |  |
| E.2 | Data Science Competency Framework | partly (S7) | partly: S7 | as 1.1 | MQ10 | Job adverts are the only public signal. |
| E.3 | Knowledge Sharing and Communities of Practice | not_covered | partly: S12 | as 1.1 | MQ11 |  |
| E.4 | Leadership and Culture of Innovation | not_covered | mission | as 1.1 | MQ12 | Not checkable from public evidence. |
| En.1 | Data Governance and Stewardship | not_covered | partly: S8 | as 1.1 | MQ20 |  |
| En.2 | Metadata and Data Standards (FAIR) | covered (M1, M2, M4, C3, C4, A1) | covered: M1, M2, M4, C3, C4, A1 | covered: M1, M2, M4, C3, C4, A1, T1, T3, T4 | - |  |
| En.3 | Automated Data Quality Monitoring | not_covered | partly: Q5 | as 1.1 | MQ18 | Q5 sees published quality reports and status flags, not the production checks behind them. |
| En.4 | Data Versioning and Lineage Tracking | partly (Q4) | partly: Q4, Q6 | as 1.1 | MQ19 | Public versions and change logs only; internal lineage is asked. |
| En.5 | Data Security and Privacy Controls | partly (S4) | partly: S4 | as 1.1 | MQ14 |  |
| En.6 | Open Data and Dissemination Platform | covered (C1, C2, A1, A2, A3, L1, G1) | covered: C1, C2, C5, C6, A1, A2, A3, L1, G1 | covered: C1, C2, C5, C6, C7, A1, A2, A3, G1, L1, S13, S14 | - | ODIN is also pulled as an external score. |
| En.7 | GPU and Compute Acceleration Readiness | not_covered | mission | as 1.1 | MQ13 |  |
| En.8 | Digital Sovereignty and Data Localisation Controls | not_covered | mission | as 1.1 | MQ09 |  |
| En.9 | AI Infrastructure Cost Monitoring and Optimisation | not_covered | mission | as 1.1 | MQ13 |  |
| En.10 | Infrastructure Resilience and Redundancy | partly (S4) | partly: S4 | partly: S4, T5 | MQ14 | Response time and broken links only. |
| D.1 | Use Case Prioritisation Process | not_covered | partly: S10 | as 1.1 | MQ04 |  |
| D.2 | AI Project Justification | not_covered | mission | as 1.1 | MQ04 |  |
| D.3 | Pilot-to-Production Pathway | not_covered | partly: S10 | as 1.1 | MQ05 | S10 separates pilots from production uses. |
| D.4 | Value Tracking and Performance Metrics | not_covered | partly: C6 | as 1.1 | MQ06, MQ21 |  |

## CCSA, AI-Ready Official Statistics (UNSC 57 background paper), recommendations R.1 to R.39

Source read: <https://unstats.un.org/UNSDWebsite/statcom/session_57/documents/BG-5h-CCSA_AI_Readiness_Official_Statistics_v2-E.pdf>

How it assesses: Recommendations, not a scored instrument. The WBG framework's questions map to them.

Use in the audit: Most dissemination recommendations (R.1 to R.23) are visible on public pages; skills, infrastructure and partnership ones mostly are not.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| R.1 | Standards-based metadata with a web-ready subset mapped to catalog profiles | covered (M1, C3) | covered: M1, C3 | as 1.1 | - |  |
| R.2 | Standard taxonomies; versioned code lists through stable APIs | partly (M4) | partly: M4, Q6 | partly: M4, M5, Q6, T3, T4 | - |  |
| R.3 | Machine-readable metadata with persistent ids, licensing and provenance | covered (M1, C4, L1) | covered: M1, C4, L1 | as 1.1 | - |  |
| R.4 | Versioned metadata with changelogs and deprecation notices | not_covered | covered: Q6 | as 1.1 | MQ19 |  |
| R.5 | Metadata quality criteria and workflows | partly (M2, M3) | partly: M2, M3 | as 1.1 | MQ20 |  |
| R.6 | Co-develop open-source metadata quality tools | not_covered | partly: S12 | as 1.1 | - |  |
| R.7 | Anomaly-detection pipelines with human review | not_covered | mission | as 1.1 | MQ18 |  |
| R.8 | Fix errors and annotate outliers, exposed in APIs and charts | not_covered | covered: Q5 | as 1.1 | - |  |
| R.9 | Quality checks on microdata | not_covered | mission | as 1.1 | MQ18 |  |
| R.10 | Quality checks on geospatial data | not_covered | mission | partly: M5 | MQ18, MQ26 | M5 sees whether boundaries and area codes are published and join; quality checks on the geodata are a mission question. |
| R.11 | Machine-readable quality information and known limitations | not_covered | covered: Q5 | as 1.1 | - |  |
| R.12 | AI-aware data quality metrics | not_covered | mission | as 1.1 | MQ06 |  |
| R.13 | Governance for AI-assisted statistics, model documentation, bias checks | not_covered | partly: S8, S9 | as 1.1 | MQ01 |  |
| R.14 | Quality assurance framework updated for AI-assisted processes | not_covered | mission | as 1.1 | MQ01 |  |
| R.15 | Open access under permissive licences shown on dataset and API pages | covered (L1) | covered: L1 | as 1.1 | - |  |
| R.16 | Licensing and attribution guidance, citation formats | covered (L1, C4) | covered: L1, C4 | as 1.1 | - |  |
| R.17 | Full metadata through documented APIs | covered (A1, A3, M1) | covered: A1, A3, M1 | as 1.1 | - |  |
| R.18 | HTML catalog pages and JSON/JSON-LD with provenance, versions, licences | partly (C3, C4) | covered: C3, C4, Q6 | as 1.1 | - |  |
| R.19 | Semantic search in the catalog, by UI and API | partly (C2) | partly: C2 | partly: C2, C7 | MQ24 | C2 measures whether search finds the right record, not how it works; C7 measures it in the national languages. |
| R.20 | Chatbots only with guardrails and a published ethical framework | partly (G1) | covered: G1, S8, S9 | as 1.1 | - |  |
| R.21 | Publish eligible datasets in reputable data commons | not_covered | not_covered | as 1.1 | - | Checkable from public evidence; not added in 1.1 (candidate for a later version). |
| R.22 | Versioned APIs, bulk downloads and sample code | partly (A1, A2, A3) | covered: A1, A2, A3, Q6 | as 1.1 | - |  |
| R.23 | Machine-readable release calendar, update notifications, change logs | partly (Q1) | covered: Q1, Q6 | as 1.1 | - |  |
| R.24 | Managed APIs, data catalogs, pipeline observability | partly (A1, C1) | partly: A1, C1 | as 1.1 | - | Observability is internal. |
| R.25 | Secure cloud or hybrid architecture | not_covered | mission | as 1.1 | MQ09, MQ13 |  |
| R.26 | Sandboxes and staging environments | not_covered | mission | as 1.1 | MQ15 |  |
| R.27 | Open-source, vendor-neutral designs for sustainability | partly (S4) | partly: S4, S12 | as 1.1 | MQ16 |  |
| R.28 | Reskilling and targeted recruitment | partly (S7) | partly: S7 | as 1.1 | MQ10 |  |
| R.29 | Multidisciplinary teams for AI-ready data products | partly (S7) | partly: S7 | as 1.1 | MQ10 |  |
| R.30 | Co-develop shared open-source tools | not_covered | covered: S12 | as 1.1 | - |  |
| R.31 | Regional and international forums | partly (S6) | partly: S6 | as 1.1 | - |  |
| R.32 | Reference implementations and validation tests for metadata standards | not_covered | partly: S12 | as 1.1 | - |  |
| R.33 | Joint pilots on semantic discoverability | not_covered | partly: S10 | as 1.1 | MQ17 |  |
| R.34 | Share case studies and code in common repositories | not_covered | covered: S10, S12 | as 1.1 | - |  |
| R.35 | Attribution and provenance terms with redistributors | partly (L1) | partly: L1 | as 1.1 | MQ23, MQ22 |  |
| R.36 | Correct misuse publicly; reporting channels | not_covered | covered: Q5 | as 1.1 | - |  |
| R.37 | Working groups or MOUs with aggregators, search engines, AI assistants | partly (G2, G3) | partly: G2, G3 | as 1.1 | MQ22 |  |
| R.38 | Technical exchanges on MCP and API harmonisation | partly (G1) | partly: G1 | as 1.1 | MQ21 |  |
| R.39 | Advocate for affordable tooling and API pricing | not_covered | mission | as 1.1 | MQ16 | An advocacy recommendation; at most a mission topic. |

## AI4Data AI-ready data framework (FAIR plus Trustworthy and Inclusive)

Source read: <https://worldbank.github.io/ai4data/docs/ai-ready-framework>

How it assesses: Definition of AI-ready data in six dimensions with foundational, GenAI and training attributes.

Use in the audit: Pillar II checks map one to one.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| Findable | Can AI find the right data? | covered (C2, C3, C4, M2) | covered: C2, C3, C4, M2 | as 1.1 | - |  |
| Accessible | Can AI retrieve it, with context? | covered (A1, A2, L1, G1, G2) | covered: A1, A2, L1, G1, G2 | as 1.1 | - |  |
| Interoperable | Can AI combine and interpret it? | covered (M1, M4, A3) | covered: M1, M4, A3 | covered: M1, M4, M5, A3 | - |  |
| Reusable | Is it documented well enough to reuse? | covered (M2, L1, L2, Q4) | covered: M2, L1, L2, Q4 | as 1.1 | - |  |
| Trustworthy | Can answers be traced and verified? | partly (Q3, Q4, G3) | covered: Q3, Q4, Q5, Q6, G3, S9 | as 1.1 | - |  |
| Inclusive | Does it work across languages and countries? | not_covered | partly: C5 | partly: C5, C7, Q7, S13, S14 | MQ24, MQ25, MQ27 | Languages (C5 offer, C7 search), breakdowns by group and area (Q7), accessibility (S13) and slow connections (S14); representativeness of the data needs a deep dive. |

## AI4Data AI-ready dissemination cookbook self-assessment (9 chapters)

Source read: <https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/start-here>

How it assesses: Five-minute self-assessment, one question per chapter, levels Not yet, Foundational, AI-ready, AI-native.

Use in the audit: The audit gives an outside view of the same nine chapters; findings can point the office to the chapter to read first.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| 1 Find | How complete and visible is catalog metadata? | covered (C2, C3, C4) | covered: C2, C3, C4 | as 1.1 | - |  |
| 2 Retrieve | How can software obtain the data? | covered (A1, A2, A3, G1) | covered: A1, A2, A3, G1 | as 1.1 | - |  |
| 3 Understand | How is the meaning of each series documented? | covered (M2, M4, Q4) | covered: M2, M4, Q4 | as 1.1 | - |  |
| 4 Ask | How do users ask for statistics? | partly (G1, C2) | covered: G1, C2, C5 | covered: C2, C5, C7, G1 | - |  |
| 5 Trust | How are source and freshness shown? | partly (C4, L1, Q4, G3) | covered: C4, L1, Q4, Q5, Q6, G3 | as 1.1 | - |  |
| 6 Evaluate | How do you measure whether search and answers work? | partly (C2, G3) | partly: C2, G3 | partly: C2, C7, G3 | MQ06 | The audit runs its own tests; the office's own evaluation is asked. |
| 7 Monitor use | How do you track use of your data? | not_covered | partly: C6 | as 1.1 | MQ21 |  |
| 8 Govern | How is AI use governed? | not_covered | covered: S8, S9 | as 1.1 | MQ01, MQ02 |  |
| 9 Sustain | How maintainable is the system? | partly (S4) | partly: S4, S12 | as 1.1 | MQ14, MQ16 |  |

## Oxford Insights Government AI Readiness Index (methodology, May 2026)

Source read: <https://oxfordinsights.com/wp-content/uploads/2026/05/Methodology-Report-2025-1.pdf>

How it assesses: National index, 6 pillars, desk research and third-party data. Scores the government, not the statistics office.

Use in the audit: Context only: pulled as an external score; only the items below touch the office.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| National AI Strategy | Policy Capacity: national AI strategy and its updates | covered (S2) | covered: S2 | as 1.1 | - |  |
| Data protection regulation | Governance: data protection law and authority | covered (S3) | covered: S3 | as 1.1 | - |  |
| AI Ethics Principles published | Governance: national AI ethics principles | partly (S2) | partly: S2, S8 | as 1.1 | - | Oxford scores the government; S8 looks for the office's own principles. |
| Open Data portal | AI Infrastructure / Data Quality: national open data portal | partly (C1) | partly: C1 | as 1.1 | - |  |
| Data governance policy for public administration | Public Sector Adoption: government data governance policy | not_covered | partly: S8 | as 1.1 | - |  |
| Algorithmic transparency | Governance: legal right to algorithmic transparency | not_covered | partly: S9 | as 1.1 | - | S9 checks the national register, if any, for the office's entries. |

## IMF, StatGPT: AI for Official Statistics (departmental paper, March 2026)

Source read: <https://www.imf.org/-/media/files/publications/dp/2026/english/saiosea.pdf.md>

How it assesses: Not a scored instrument: three steps for AI-ready data (APIs, data models and metadata, ownership).

Use in the audit: Covered by the API and metadata checks.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| Open data and APIs | Robust APIs with structured queries by indicator, geography and period | covered (A1, A3) | covered: A1, A3 | covered: M5, Q7, A1, A3 | - |  |
| AI-ready data models and metadata | SDMX structures; complete, precise, harmonised metadata | covered (M1, M2, M4) | covered: M1, M2, M4 | covered: M1, M2, M4, T3 | - |  |
| Data governance and ownership | Ownership embedded in metadata and API design | partly (C4, L1) | partly: C4, L1, Q6 | as 1.1 | - |  |

## UNECE HLG-MOS, Generative AI for Official Statistics (2025)

Source read: <https://unstats.un.org/bigdata/events/2025/ai-data-science/webinar2/presentations/Vytas and Olivier -  HLG-MOS on Generative AI _UNSD.pdf>

How it assesses: Building blocks and risk areas for GenAI adoption, not a scored instrument.

Use in the audit: Read from the UNSD webinar slides only: the network refused unece.org for the full report on 17 Dec 2026. Recheck against the report.

| Item | Assesses | 1.0 | 1.1 checks | Current checks (1.2 or 1.3) | Mission questions | Note |
|---|---|---|---|---|---|---|
| Governance and ethics | Balance innovation and compliance; ethics as stewardship | partly (S1) | covered: S1, S8 | as 1.1 | MQ01 |  |
| Skills | AI literacy and proficiency | partly (S7) | partly: S7 | as 1.1 | MQ10 |  |
| Technology and data | Unstructured data; making data AI-ready; architecture | covered (M1, M2, A1, G1) | covered: M1, M2, A1, G1 | as 1.1 | MQ13 |  |
| Reliability, traceability and transparency | Risk area | partly (G3, Q4) | covered: G3, Q4, Q6, S9 | as 1.1 | - |  |
| Robustness, security and safety | Risk area | partly (S4) | partly: S4 | as 1.1 | MQ14 |  |
| Sharing | Openness of metadata and code versus sovereignty | partly (L1) | partly: L1, S12 | as 1.1 | MQ09 |  |

## Related frameworks

- **WBG AI-Readiness Assessment Framework for NSOs**: The kit's 12 dimensions. The page is public (2 pillars, 12 dimensions, 69 questions plus a gateway question, levels A to D). See docs/CROSSWALK.md for checks per dimension.
- **PARIS21, Towards AI-Ready National Statistical Offices (Dec 2025)**: The conceptual framework SPEED operationalises; covered through the SPEED indicators.
- **World Bank Statistical Performance Indicators**: Pulled as an external score (spec/external_sources.json).
- **Open Data Watch ODIN**: Pulled as an external score (spec/external_sources.json).
- **OECD OURdata Index**: Not mapped: its pages did not give the criteria when read on 17 Dec 2026. Recheck before a later version.

## Mission question bank

Stage 4 picks from these for what a desk audit cannot see, rewords them for the office and cites the related checks.

| Id | Dimension | Question | Sources | Related checks |
|---|---|---|---|---|
| MQ01 | 1.1 | Who reviews a new AI or new-data project before it starts, and on what criteria? Could we see the terms of reference and a recent decision? | SPEED P.4, SPEED P.5, CCSA R.13, CCSA R.14 | S8 |
| MQ02 | 1.1 | Do you keep an internal list of the AI and machine-learning models in use, with an owner and a review date for each? | SPEED P.6 | S9 |
| MQ03 | 1.1 | How is progress on the data and AI strategy tracked: who owns each milestone, and which indicators does management review? | SPEED P.3, SPEED D.4 | S1, S8 |
| MQ04 | 1.1 | How do you choose AI pilots, and what written case and success criteria must a pilot have before it starts? | SPEED D.1, SPEED D.2 | S10 |
| MQ05 | 1.1 | Has any AI pilot moved into regular production? What made that possible, and what stopped the others? | SPEED D.3 | S10 |
| MQ06 | 1.1 | How do you measure whether AI work has improved timeliness, cost or quality? | SPEED D.4, CCSA R.12 | S10, C6 |
| MQ07 | 1.2 | Do ministries and agencies supply administrative data as the statistics law provides? Which data holders are hardest, and are the agreements kept in a register? | SPEED P.1, SPEED P.2 | S11 |
| MQ08 | 1.2 | Has the office reviewed what the data protection and cybersecurity laws mean for using cloud services or AI models? | SPEED S.2 | S3 |
| MQ09 | 1.2 | Where may the office's data be stored and processed (in the country, in the region, in any cloud), and who decides? | SPEED En.8, CCSA R.25 | S3, S11 |
| MQ10 | 1.3 | What data and AI training do all staff get, and is there a job profile and career path for data scientists and data engineers? | SPEED E.1, SPEED E.2, CCSA R.28, CCSA R.29 | S7 |
| MQ11 | 1.3 | How do staff share code and lessons across divisions: a community of practice, shared repositories, regular showcases? | SPEED E.3, CCSA R.34 | S12, S7 |
| MQ12 | 1.3 | How does management encourage experiments that may not work, and how are innovative projects recognised? | SPEED E.4 | S10 |
| MQ13 | 1.4 | What computing power is available for machine learning (GPUs on premises or in the cloud), and how are its costs tracked? | SPEED En.7, SPEED En.9, CCSA R.25 | S4 |
| MQ14 | 1.4 | Is there a tested backup and disaster recovery plan that covers the data portals and any AI services? When was it last tested? | SPEED En.5, SPEED En.10 | S4 |
| MQ15 | 1.4 | Is there a sandbox or staging environment where staff can try models on non-sensitive data? | CCSA R.26 | S4 |
| MQ16 | 1.5 | How are software, cloud and data services bought, and can the procurement rules handle open-source tools and pay-per-use cloud? | SPEED S.4, CCSA R.27, CCSA R.39 | S5, S12 |
| MQ17 | 1.6 | Which partnerships with universities, private firms, search engines or AI companies exist or are planned for data or AI work? | SPEED S.3, CCSA R.33, CCSA R.37 | S6, S12 |
| MQ18 | 2.2 | Which validation and anomaly checks run automatically in production, and does a person review every flag? | SPEED En.3, CCSA R.7, CCSA R.9, CCSA R.10 | Q3, Q5 |
| MQ19 | 2.2 | Could you reproduce a figure from an earlier release: are the data, code and processing steps versioned? | SPEED En.4, CCSA R.4 | Q6 |
| MQ20 | 2.1 | Who owns each flagship dataset and its metadata, and what quality criteria must a metadata record meet before release? | SPEED En.1, CCSA R.5 | M2, M3 |
| MQ21 | 2.3 | Which usage figures do you collect (downloads, API calls, traffic from AI assistants), and who looks at them? | SPEED D.4, CCSA R.38 | C6 |
| MQ22 | 2.5 | Have you been in contact with search engines or AI assistant providers about how they use and cite your statistics? | CCSA R.35, CCSA R.37 | G2, G3 |
| MQ23 | 2.6 | Do agreements with organisations that republish your data require attribution and a link back to the source? | CCSA R.35 | L1 |
| MQ24 | 2.3 | In which languages do people search your catalog and data portal, and do you store titles, keywords or descriptions in the national languages? Is multilingual search (translated metadata or cross-language search) planned? | SPEED En.6, CCSA R.19, AI4Data AI-ready data: Inclusive | C7, C5 |
| MQ25 | 2.2 | Which indicators could you publish by sex, age, disability or district that you do not publish today, and what stops you: sample size, confidentiality rules, processing time or the dissemination platform? | SDG 17.18.1, AI4Data AI-ready data: Inclusive | Q7 |
| MQ26 | 2.1 | Who maintains the official administrative boundaries and area codes, how are boundary changes between censuses handled in the data, and can the boundaries be published under an open licence? | CCSA R.2, CCSA R.10 | M5 |
| MQ27 | 1.4 | What do you know about how people reach your website: share of visits from phones, from slow connections, from screen readers? Has the site been tested for accessibility or for low-bandwidth use? | WCAG 2.1, AI4Data AI-ready data: Inclusive | S13, S14, C6 |
| MQ28 | 2.1 | Which international standards are you moving to next (for example COICOP 2018, ISIC Rev.5, the 2025 SNA, a new CPI or GDP base year), and what stands in the way: staff time, source data or funding? | World Bank SPI dimension 5.2, UN international statistical classifications | T1, T4, M4 |
| MQ29 | 2.4 | Who produces your SDMX today (SDG reporting, the IMF NSDP, other agencies), on which tools, and would you run your own SDMX service if support were available? | SDMX 2.1, IMF Data Standards Initiatives | T2, T3, A1 |
| MQ30 | 1.5 | When is the mid-term review of the statistics plan, which activities are unfunded, and which partners are you talking to about them? | PARIS21 NSDS guidelines, SDG indicator 17.18.3 | I1, I2, S5 |
| MQ31 | 1.6 | Which partners fund statistics now, inside or outside dedicated statistics projects, and where would new support duplicate what is already planned? | OECD CRS purpose 16062, PARIS21 PRESS | I3, I2, S6 |

## AI4Data materials by check

Addresses opened on 2026-12-17. Cite them in recommendations where they help the office act.

| Check | Materials |
|---|---|
| C1 Portal inventory | [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice); [NADA catalog](https://nada.ihsn.org/) |
| C2 Catalog search test | [Cookbook ch. 1 Find](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/find); [Data Discoverability](https://worldbank.github.io/ai4data/docs/data-discoverability/); [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate) |
| C3 Search engine reach | [Cookbook ch. 1 Find](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/find) |
| C4 Identifiers and citation | [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust) |
| C5 Languages | [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/) |
| C6 Data-use statistics | [Cookbook ch. 7 Monitor use](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/monitor-use); [Monitoring of Data Use](https://worldbank.github.io/ai4data/docs/data_use/) |
| C7 Local-language catalog search | [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate); [Data Discoverability](https://worldbank.github.io/ai4data/docs/data-discoverability/) |
| M1 Standard metadata exports | [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| M2 Metadata completeness | [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| M3 Metadata errors | [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview) |
| M4 Standard classifications | [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards) |
| M5 Area codes and boundaries | [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| Q1 Release calendar | - |
| Q2 Timeliness | - |
| Q3 Consistency | [Anomaly Detection in Data](https://worldbank.github.io/ai4data/docs/anomaly-detection/); [Proof-Carrying Numbers](https://worldbank.github.io/ai4data/docs/pcn/) |
| Q4 Revision notes | [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| Q5 Quality information and corrections | [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust); [Anomaly Detection in Data](https://worldbank.github.io/ai4data/docs/anomaly-detection/) |
| Q6 Versions and change logs | [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust) |
| Q7 Disaggregation | [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework); [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| A1 API endpoints | [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [NADA catalog](https://nada.ihsn.org/) |
| A2 Open formats | [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve) |
| A3 API documentation | [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve) |
| G1 AI access points | [Model Context Protocol (MCP)](https://worldbank.github.io/ai4data/docs/mcp/); [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask) |
| G2 AI crawler policy | [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework) |
| G3 AI answer test | [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate); [Proof-Carrying Numbers](https://worldbank.github.io/ai4data/docs/pcn/); [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust) |
| L1 Licence statements | [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust) |
| L2 Microdata access tiers | - |
| S1 Statistics strategy | [WBG AI-Readiness Assessment Framework for NSOs](https://worldbank.github.io/ai4data/assessment-framework/); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso) |
| S2 National AI policy | - |
| S3 Laws published | - |
| S4 Platform health | [Cookbook ch. 9 Sustain](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/sustain) |
| S5 NSDS funding | - |
| S6 Partners named | - |
| S7 Skills | [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso) |
| S8 AI and data governance policies | [Cookbook ch. 8 Govern](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/govern) |
| S9 Transparency of AI use | [Cookbook ch. 8 Govern](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/govern) |
| S10 AI work in practice | [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso); [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice) |
| S11 Data access mandate | - |
| S12 Open-source code | [Cookbook ch. 9 Sustain](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/sustain); [worldbank/ai4data repository](https://github.com/worldbank/ai4data) |
| S13 Accessibility | [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso) |
| S14 Low bandwidth | [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/); [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso) |
| T1 Standards and methods in use (SPI 5.2) | [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand) |
| T2 IMF data dissemination standard | [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards) |
| T3 SDMX publication and DSD alignment | [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards) |
| T4 Classification versions | [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand); [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards); [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview) |
| T5 Platform lifecycle | [NADA catalog](https://nada.ihsn.org/); [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice) |
| I1 Statistics plan cycle | [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice); [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso) |
| I2 World Bank financing for statistics | [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice) |
| I3 Donor financing for statistics | [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice) |

### All materials

- [WBG AI-Readiness Assessment Framework for NSOs](https://worldbank.github.io/ai4data/assessment-framework/): The 2 pillars and 12 dimensions the kit's checks are grouped by; links SPEED and the CCSA paper.
- [Operationalizing the assessment](https://worldbank.github.io/ai4data/ai-readiness-in-practice): Maps each dimension to AI4Data tools, cookbook recipes and the evidence they produce.
- [AI-ready data framework](https://worldbank.github.io/ai4data/docs/ai-ready-framework): FAIR plus Trustworthy and Inclusive; attributes for GenAI context and training use.
- [A modern statistical office](https://worldbank.github.io/ai4data/modern-nso): A fictional office at three AI maturity levels: units, staff, tools, compute.
- [AI-ready dissemination: self-assessment](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/start-here): Five-minute self-assessment, one question per cookbook chapter.
- [Cookbook ch. 1 Find](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/find): Complete catalog records, schema.org or DCAT markup, search that matches meaning.
- [Cookbook ch. 2 Retrieve](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/retrieve): Open files at stable URLs, a documented OpenAPI or SDMX API, an optional MCP server.
- [Cookbook ch. 3 Understand](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/understand): Units, definitions, methods, code lists, series breaks and revisions.
- [Cookbook ch. 4 Ask](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/ask): Natural-language access, grounded assistants, questions in the languages users use.
- [Cookbook ch. 5 Trust](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/trust): Citation blocks, provenance in API responses, status codes, notices for replaced series.
- [Cookbook ch. 6 Evaluate](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/evaluate): Versioned test questions, retrieval scoring, checks on numbers, citations and refusals.
- [Cookbook ch. 7 Monitor use](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/monitor-use): Counting views and downloads, publication mentions, how AI assistants cite the data.
- [Cookbook ch. 8 Govern](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/govern): One-page AI-use policy, register of AI components, publishing what AI is used for.
- [Cookbook ch. 9 Sustain](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/sustain): Switch-off test, cost per query, version-controlled code, open-source and shared test sets.
- [Cookbook: standards](https://worldbank.github.io/ai4data/cookbook/ai-ready-dissemination/standards): The published data standards the cookbook builds on and where each is used.
- [Model Context Protocol (MCP)](https://worldbank.github.io/ai4data/docs/mcp/): How AI applications connect to statistical data through MCP.
- [Proof-Carrying Numbers](https://worldbank.github.io/ai4data/docs/pcn/): Checks each number in model-generated text against the source record it cites.
- [Data Discoverability](https://worldbank.github.io/ai4data/docs/data-discoverability/): Semantic (dense, sparse, hybrid) search for datasets; the @ai4data/search package.
- [Monitoring of Data Use](https://worldbank.github.io/ai4data/docs/data_use/): NLP pipeline that finds mentions of datasets in reports and papers.
- [Metadata Reviewer](https://worldbank.github.io/ai4data/docs/metadata-reviewer/overview): LLM agents that catch metadata errors and propose fixes.
- [Anomaly Detection in Data](https://worldbank.github.io/ai4data/docs/anomaly-detection/): LLM explanations for anomalies flagged in indicator time series.
- [Efficient and Inclusive AI Applications](https://worldbank.github.io/ai4data/docs/inclusive-ai/): Affordable AI for low- and middle-income countries, including low-resource languages.
- [worldbank/ai4data repository](https://github.com/worldbank/ai4data): The program's open tools, documentation and training.
- [NADA catalog](https://nada.ihsn.org/): Open-source catalog for microdata, documents and geospatial data, with an API.
