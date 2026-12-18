# S13 accessibility spot check

Goal: a short, repeatable check of whether people who use screen readers or keyboards can use
the main site and data pages. It follows six WCAG 2.1 success criteria and is not a
conformance audit. The same structure (labels, headings, text alternatives) also helps AI
agents read the pages.

## 1. Pages (fixed)

1. The home page of the main site.
2. The catalog search results page for C2 query 1.
3. One flagship indicator or table page with a chart (from Q7 or G3).

Save each page as the cloud browser renders it (`snapshots/`), since many charts and search
results are built by JavaScript.

## 2. Machine part

```bash
python3 KIT/tools/pagecheck.py a11y snapshots/home.html snapshots/search.html snapshots/chart.html > a11y.json
```

It records per page: language (`lang`), title, images without alt text, form fields and search
boxes without a label, links and buttons with no text, heading structure, and charts (svg,
canvas or a chart container) with no text alternative (an aria label, a title or description
inside, or a caption in the same `figure` counts as one).

## 3. Reading and keyboard part

- On the chart page, read whether each chart offers a data table, a download or a text
  description next to it (`--chart-alternative yes|no`).
- In the cloud browser, press Tab until the catalog search box has focus, type C2 query 1 and
  press Enter (`--keyboard-search yes|no`).
- Look for an accessibility statement (footer, about pages); record its address and date.

## 4. Grade

```bash
python3 KIT/tools/pagecheck.py a11y-grade --pages a11y.json --chart-alternative no --keyboard-search yes --statement https://...
```

Six criteria, each met only when met on every page: language set (WCAG 3.1.1), fields labelled
(1.3.1, 4.1.2), 90 percent of images with alt text (1.1.1), headings present (1.3.1, 2.4.6),
chart alternative (1.1.1), keyboard search (2.1.1). Pass: all six; partial: one or two missed;
fail: three or more.
