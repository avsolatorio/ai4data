#!/usr/bin/env python3
"""S13 accessibility and S14 low-bandwidth checks on a few pages (kit 1.2).

    python3 tools/pagecheck.py a11y   PAGE [PAGE ...]          # PAGE is a URL or a saved HTML file
    python3 tools/pagecheck.py a11y-grade --pages a11y.json --chart-alternative yes|no \
            --keyboard-search yes|no [--statement URL]
    python3 tools/pagecheck.py weight URL [URL ...]            # fetches the page and its resources
    python3 tools/pagecheck.py weight-grade --pages weight.json --size-shown yes|no --lighter-option yes|no

a11y reads the HTML only (no browser): page language, title, images without alt text, form fields
without a label, links and buttons without text, heading structure, and charts (svg, canvas or a
chart container) without a text alternative. Run it on a saved copy from the cloud browser when
the page builds its content with JavaScript.

weight fetches the page and the images, scripts, style sheets and frames it links (same request
budget as a browser's first view; fonts and lazy content are not counted), and estimates load
time on the kit's slow mobile profile: 1.6 Mbit/s and 150 ms round trip
(seconds = 0.15 * (2 + ceil(requests / 6)) + bytes * 8 / 1.6e6).

Each command prints JSON; the *-grade commands add the status from spec/checks.json. Record the
output with the Profile helpers in tools/auditkit.py. Standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

UA = "nso-audit-kit/1.2 (pre-mission desk audit; polite, one request at a time)"
BANDWIDTH_BPS, RTT_S, PARALLEL = 1.6e6, 0.15, 6
PAGE_PASS, PAGE_FAIL = 2_000_000, 5_000_000
SEC_PASS, SEC_FAIL = 10.0, 30.0
CHART_HINT = re.compile(r"(chart|graph|plot|highcharts|echarts|apexcharts|plotly|vega|recharts|c3|nvd3)", re.I)


class _A11y(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lang = None
        self.title = ""
        self._in_title = False
        self.images = self.images_no_alt = 0
        self.fields = []           # (id, has_aria_label, wrapped_in_label)
        self.label_for = set()
        self._label_depth = 0
        self.headings = []
        self.links_no_text = self.buttons_no_text = 0
        self._open = []            # stack of [tag, attrs, text, has_img_alt]
        self.charts = self.charts_no_alt = 0
        self.viewport = False
        self._chart = None
        self._figures = []         # open <figure>: [has_caption, charts_waiting]

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "html":
            self.lang = a.get("lang") or a.get("xml:lang") or None
        elif tag == "title":
            self._in_title = True
        elif tag == "meta" and a.get("name", "").lower() == "viewport":
            self.viewport = True
        elif tag == "img":
            self.images += 1
            if "alt" not in a and a.get("role") != "presentation" and a.get("aria-hidden") != "true":
                self.images_no_alt += 1
            for o in self._open:
                if a.get("alt", "").strip():
                    o[3] = True
        elif tag == "label":
            self._label_depth += 1
            if a.get("for"):
                self.label_for.add(a["for"])
        elif tag in ("input", "select", "textarea"):
            if a.get("type", "").lower() not in ("hidden", "submit", "button", "image", "reset"):
                self.fields.append((a.get("id"), bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("title")),
                                    self._label_depth > 0))
        elif re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if tag == "figure":
            self._figures.append([False, 0])
        elif tag == "figcaption" and self._figures:
            self._figures[-1][0] = True
        if tag in ("a", "button"):
            named = bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("title"))
            self._open.append([tag, a, "", named])
        if self._chart is None:
            if tag in ("svg", "canvas") or (tag in ("div", "figure") and CHART_HINT.search(a.get("class", "") + " " + a.get("id", ""))):
                hidden = a.get("aria-hidden") == "true" or a.get("role") == "presentation"
                skip = hidden or (tag == "svg" and _small_svg(a))
                alt = bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("aria-describedby")
                           or (a.get("role") == "img" and a.get("title")))
                self._chart = {"tag": tag, "depth": 1, "skip": skip, "alt": alt}
                if not skip:
                    self.charts += 1
        else:
            if tag == self._chart["tag"]:
                self._chart["depth"] += 1
            if tag in ("title", "desc", "table", "figcaption"):
                self._chart["alt"] = True

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag == "label":
            self._label_depth = max(0, self._label_depth - 1)
        if self._open and self._open[-1][0] == tag:
            t, a, text, named = self._open.pop()
            if not (text.strip() or named):
                if t == "a" and a.get("href") is not None:
                    self.links_no_text += 1
                elif t == "button":
                    self.buttons_no_text += 1
        if self._chart is not None and tag == self._chart["tag"]:
            self._chart["depth"] -= 1
            if self._chart["depth"] == 0:
                if not self._chart["skip"] and not self._chart["alt"]:
                    if self._figures:      # a caption anywhere in the same figure counts
                        self._figures[-1][1] += 1
                    else:
                        self.charts_no_alt += 1
                self._chart = None
        if tag == "figure" and self._figures:
            caption, waiting = self._figures.pop()
            if not caption:
                self.charts_no_alt += waiting

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        for o in self._open:
            o[2] += data


def _small_svg(a):
    """Icons are not charts: an svg under 48 px wide or tall, or one marked as an icon."""
    if re.search(r"icon|logo", a.get("class", "") + a.get("id", ""), re.I):
        return True
    for k in ("width", "height"):
        m = re.match(r"\s*(\d+)", a.get(k, ""))
        if m and int(m.group(1)) < 48:
            return True
    return False


def a11y(html):
    p = _A11y()
    p.feed(html)
    unlabelled = sum(1 for fid, aria, wrapped in p.fields if not (aria or wrapped or (fid and fid in p.label_for)))
    hs = p.headings
    skipped = any(b - a > 1 for a, b in zip(hs, hs[1:]))
    return {"lang": p.lang, "title": p.title.strip()[:120], "viewport": p.viewport,
            "images": p.images, "images_missing_alt": p.images_no_alt,
            "alt_share": round(1 - p.images_no_alt / p.images, 3) if p.images else 1.0,
            "fields": len(p.fields), "unlabelled_fields": unlabelled,
            "headings": len(hs), "has_h1": 1 in hs, "skipped_heading_levels": skipped,
            "links_without_text": p.links_no_text, "buttons_without_text": p.buttons_no_text,
            "charts": p.charts, "charts_without_alternative": p.charts_no_alt}


CRITERIA = ("language_set", "fields_labelled", "images_alt_90", "headings_present", "chart_alternative", "keyboard_search")


def a11y_grade(pages, chart_alternative, keyboard_search, statement=None):
    """pages: {name: a11y()}; chart_alternative and keyboard_search come from reading the pages (S13 steps 2, 3)."""
    met = {"language_set": all(p["lang"] for p in pages.values()),
           "fields_labelled": all(p["unlabelled_fields"] == 0 for p in pages.values()),
           "images_alt_90": all(p["alt_share"] >= 0.9 for p in pages.values()),
           "headings_present": all(p["headings"] > 0 for p in pages.values()),
           "chart_alternative": bool(chart_alternative),
           "keyboard_search": bool(keyboard_search)}
    failed = [c for c in CRITERIA if not met[c]]
    status = "pass" if not failed else ("partial" if len(failed) <= 2 else "fail")
    return {"status": status, "pages_checked": list(pages), "criteria_failed": failed,
            "images_missing_alt": sum(p["images_missing_alt"] for p in pages.values()),
            "unlabelled_fields": sum(p["unlabelled_fields"] for p in pages.values()),
            "charts_without_alternative": sum(p["charts_without_alternative"] for p in pages.values()),
            "keyboard_search_ok": bool(keyboard_search), "accessibility_statement": statement or None}


class _Res(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.urls = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag in ("img", "script", "iframe") and a.get("src"):
            self.urls.append(a["src"])
        elif tag == "link" and a.get("href") and re.search(r"stylesheet|preload|icon", a.get("rel", ""), re.I):
            self.urls.append(a["href"])


def resources(html, base):
    p = _Res()
    p.feed(html)
    out = []
    for u in p.urls:
        if u.startswith("data:"):
            continue
        full = urllib.parse.urljoin(base, u)
        if full.startswith(("http://", "https://")) and full not in out:
            out.append(full)
    return out


def estimate_seconds(total_bytes, requests):
    return round(RTT_S * (2 + math.ceil(requests / PARALLEL)) + total_bytes * 8 / BANDWIDTH_BPS, 1)


def _fetch(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return raw, (r.headers.get("Content-Encoding") or "").lower(), r.headers.get("Content-Type") or ""


def weight(url, pause=0.5, max_resources=150):
    raw, enc, ctype = _fetch(url)
    html = (gzip.decompress(raw) if enc == "gzip" else raw).decode("utf-8", errors="replace")
    total, n, errors, largest, uncompressed_text = len(raw), 1, 0, (len(raw), url), []
    if not enc:
        uncompressed_text.append(url)
    for r in resources(html, url)[:max_resources]:
        time.sleep(pause)
        try:
            b, e, ct = _fetch(r)
        except Exception:
            errors += 1
            continue
        n += 1
        total += len(b)
        if len(b) > largest[0]:
            largest = (len(b), r)
        if not e and re.search(r"javascript|css|html|json|svg", ct) and len(b) > 1400:
            uncompressed_text.append(r)
    return summarize(url, total, n, bool(re.search(r'<meta[^>]+name=["\']viewport', html, re.I)),
                     not uncompressed_text, largest, errors, uncompressed_text)


def summarize(url, total, requests, viewport, compressed, largest=None, errors=0, uncompressed=()):
    return {"url": url, "bytes": total, "requests": requests, "estimated_seconds": estimate_seconds(total, requests),
            "viewport": viewport, "compressed": compressed, "largest": {"bytes": largest[0], "url": largest[1]} if largest else None,
            "resource_errors": errors, "uncompressed_text": list(uncompressed)[:10]}


def weight_grade(pages, size_shown, lighter_option):
    mx_b = max(p["bytes"] for p in pages.values())
    mx_s = max(p["estimated_seconds"] for p in pages.values())
    comp = all(p["compressed"] for p in pages.values())
    vp = all(p["viewport"] for p in pages.values())
    dl_ok = bool(size_shown) or bool(lighter_option)
    if mx_b > PAGE_FAIL or mx_s > SEC_FAIL:
        status = "fail"
    elif mx_b <= PAGE_PASS and mx_s <= SEC_PASS and comp and vp and dl_ok:
        status = "pass"
    else:
        status = "partial"
    return {"status": status, "pages_checked": list(pages), "max_page_bytes": mx_b, "max_estimated_seconds": mx_s,
            "compressed": comp, "viewport": vp, "download_size_shown": bool(size_shown), "lighter_option": bool(lighter_option)}


def _yes(v):
    return str(v).lower() in ("yes", "y", "true", "1")


def _read(page):
    if re.match(r"https?://", page):
        raw, enc, _ = _fetch(page)
        return (gzip.decompress(raw) if enc == "gzip" else raw).decode("utf-8", errors="replace")
    return Path(page).read_text(encoding="utf-8", errors="replace")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("a11y")
    s1.add_argument("pages", nargs="+")
    s2 = sub.add_parser("a11y-grade")
    s2.add_argument("--pages", required=True, help="JSON written by the a11y command")
    s2.add_argument("--chart-alternative", required=True)
    s2.add_argument("--keyboard-search", required=True)
    s2.add_argument("--statement")
    s3 = sub.add_parser("weight")
    s3.add_argument("urls", nargs="+")
    s4 = sub.add_parser("weight-grade")
    s4.add_argument("--pages", required=True, help="JSON written by the weight command")
    s4.add_argument("--size-shown", required=True)
    s4.add_argument("--lighter-option", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "a11y":
        out = {}
        for pg in a.pages:
            try:
                out[pg] = a11y(_read(pg))
            except Exception as e:
                out[pg] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    elif a.cmd == "a11y-grade":
        pages = {k: v for k, v in json.loads(Path(a.pages).read_text()).items() if "error" not in v}
        out = a11y_grade(pages, _yes(a.chart_alternative), _yes(a.keyboard_search), a.statement)
    elif a.cmd == "weight":
        out = {}
        for u in a.urls:
            try:
                out[u] = weight(u)
            except Exception as e:
                out[u] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    else:
        pages = {k: v for k, v in json.loads(Path(a.pages).read_text()).items() if "error" not in v}
        out = weight_grade(pages, _yes(a.size_shown), _yes(a.lighter_option))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
