# S14 low-bandwidth test

Goal: see whether the site and a typical download work for people on slow or expensive mobile
data, which is how many users reach official statistics. The test uses a fixed estimate so runs
and offices compare; it is not a field measurement.

## 1. Pages and download (fixed)

The three S13 pages, and one typical download: the headline CPI table file, or the labour
force table file from Q7 or A2.

## 2. Measure

```bash
python3 KIT/tools/pagecheck.py weight https://home https://search https://chart > weight.json
```

For each page: bytes transferred for the page and the images, scripts, style sheets and frames
it links, number of requests, whether text is compressed, whether a mobile layout is declared
(viewport), the largest resource, and the estimated load time on the slow mobile profile
(1.6 Mbit/s, 150 ms round trip):

    seconds = 0.15 x (2 + ceil(requests / 6)) + bytes x 8 / 1,600,000

If the network blocks the probe or the page builds itself with JavaScript, open the page in the
cloud browser, read the transferred bytes of all resources (performance resource entries), and
record `retrieved_via` headless_browser.

For the download: file size and format, whether the size is shown before downloading, and
whether a lighter option exists (CSV beside Excel, a filtered extract, a compressed file, or an
API query for a subset).

## 3. Grade

```bash
python3 KIT/tools/pagecheck.py weight-grade --pages weight.json --size-shown yes --lighter-option no
```

- pass: every page 2 MB or less and 10 seconds or less, text compressed, mobile layout, and
  the download shows its size or offers a lighter option;
- fail: a page over 5 MB or over 30 seconds;
- partial: anything between.
