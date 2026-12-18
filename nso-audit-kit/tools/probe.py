#!/usr/bin/env python3
"""Machine checks on an office's hosts: robots.txt, llms.txt, sitemap, home page fingerprint,
known API endpoints and a broken-link sample. Standard library only.

    python3 tools/probe.py https://www.statssa.gov.za https://isibaloweb.statssa.gov.za --api --links 50
    python3 tools/probe.py https://statsghana.gov.gh --api --snapshots results/GHA/GHA-20270110/snapshots \
        --merge results/GHA/GHA-20270110/profile.json

Polite by design: one request at a time, a pause between requests (--delay, default 1.5 s),
fixed well-known paths only, robots.txt respected for every path except robots.txt itself,
and a plain user agent. It never logs in, posts forms or sends data.

Output: JSON on stdout (or --json FILE). With --merge, every result becomes an evidence
record (type measurement, retrieved_via live or api) appended to the profile; check
statuses are left to the agent, which applies the rules in spec/checks.json.
Feeds checks C1, C3, A1, A3, G1, G2 and S4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

UA = "nso-desk-review-kit/1.0 (public pages only)"
MAXB = 2_000_000
FINGERPRINTS = [
    ("WordPress", r"wp-content|wp-includes"), ("Drupal", r"Drupal\.settings|drupal\.js|content=\"Drupal"),
    ("Joomla", r"/media/jui/|content=\"Joomla"), ("NADA", r"Powered by NADA|/index\.php/catalog|nada\.css|ihsn"),
    ("PxWeb", r"PxWeb|pxweb"), (".Stat Suite", r"sis-cc|\.stat suite|data-explorer"),
    ("Open SDG", r"open-sdg|opensdg"), ("ArcGIS Hub", r"ArcGIS Hub|hub\.arcgis\.com|arcgis"),
    ("CKAN", r"ckan"), ("Knoema", r"knoema"), ("SuperSTAR", r"SuperWEB|SuperSTAR"),
    ("Nesstar", r"nesstar"), ("DevInfo", r"devinfo|DevInfo"), ("Power BI", r"app\.powerbi\.com"),
    ("Tableau", r"tableau"), ("Next.js", r"__NEXT_DATA__"), ("Angular", r"ng-version"), ("React", r"data-reactroot|react-dom"),
]
API_PATHS = {
    "nada": ["/index.php/api/catalog/search?ps=1", "/api/catalog/search?ps=1"],
    "pxweb": ["/api/v1/en/", "/api/v2/tables?pagesize=1"],
    "sdmx": ["/rest/dataflow", "/sdmx/rest/dataflow"],
    "ckan": ["/api/3/action/package_list?limit=1"],
    "dcat": ["/data.json", "/catalog.json", "/api/feed/dcat-us/1.1.json"],
    "openapi": ["/openapi.json", "/swagger.json", "/api-docs", "/api/docs"],
    "mcp": ["/mcp", "/api/mcp"],
}


def ctx():
    for k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        if os.environ.get(k) and os.path.exists(os.environ[k]):
            return ssl.create_default_context(cafile=os.environ[k])
    ccr = Path.home() / ".ccr" / "ca-bundle.crt"
    return ssl.create_default_context(cafile=str(ccr)) if ccr.exists() else ssl.create_default_context()


class Fetcher:
    def __init__(self, delay, timeout, snapshots=None):
        self.delay, self.timeout, self.snap = delay, timeout, snapshots
        self.ctx = ctx()
        self.last = 0.0
        self.robots = {}
        self.count = 0

    def allowed(self, url):
        u = urllib.parse.urlsplit(url)
        base = f"{u.scheme}://{u.netloc}"
        if u.path == "/robots.txt":
            return True
        rp = self.robots.get(base)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser()
            r = self.get(base + "/robots.txt")
            rp.parse((r.get("text") or "").splitlines() if r.get("status") == 200 else [])
            self.robots[base] = rp
        return rp.can_fetch(UA, url)

    def get(self, url, method="GET", accept=None, check_robots=False):
        if check_robots and not self.allowed(url):
            return {"url": url, "status": "robots_blocked"}
        wait = self.delay - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, "Accept": accept or "*/*"})
        t0 = time.time()
        out = {"url": url}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
                body = r.read(MAXB) if method == "GET" else b""
                out.update(status=r.status, final_url=r.geturl(), content_type=r.headers.get("Content-Type", ""),
                           server=r.headers.get("Server"), powered_by=r.headers.get("X-Powered-By"), bytes=len(body))
        except urllib.error.HTTPError as e:
            body = e.read(MAXB) if method == "GET" else b""
            out.update(status=e.code, content_type=e.headers.get("Content-Type", "") if e.headers else "", bytes=len(body))
        except Exception as e:  # network refusal, TLS, timeout
            body = b""
            out.update(status="error", error=f"{type(e).__name__}: {str(e)[:160]}")
        self.last = time.time()
        self.count += 1
        out["ms"] = round((self.last - t0) * 1000)
        out["text"] = body.decode("utf-8", "replace")
        if self.snap and body:
            Path(self.snap).mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256(body).hexdigest()
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("://", 1)[-1])[:120] + ".snap"
            p = Path(self.snap) / name
            p.write_bytes(body)
            out.update(snapshot_path=str(p), sha256=h)
        return out


def robots_info(text):
    agents = ak.enums()["ai_user_agents"]
    groups, cur, sitemaps = {}, [], []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        k = k.lower()
        if k == "user-agent":
            if cur and cur[-1][1]:
                cur = []
            cur.append([v, False])
            groups.setdefault(v.lower(), [])
        elif k in ("disallow", "allow"):
            for c in cur:
                c[1] = True
                groups.setdefault(c[0].lower(), []).append((k, v))
        elif k == "sitemap":
            sitemaps.append(v)

    def blocked(agent):
        rules = groups.get(agent.lower())
        if rules is None:
            rules = groups.get("*", [])
        return any(k == "disallow" and v == "/" for k, v in rules)
    return {"ai_agents_blocked": [a for a in agents if a.lower() in groups and blocked(a)],
            "all_agents_site_wide_disallow": blocked("*"), "sitemap_lines": sitemaps,
            "agents_named": sorted(groups)}


def page_info(text):
    jsonld = []
    for m in re.finditer(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', text, re.S | re.I):
        try:
            d = json.loads(m.group(1))
            for x in (d if isinstance(d, list) else d.get("@graph", [d])):
                t = x.get("@type") if isinstance(x, dict) else None
                if t:
                    jsonld += t if isinstance(t, list) else [t]
        except Exception:
            jsonld.append("unparsed")
    gen = re.search(r'<meta[^>]+name=["\']generator["\'][^>]+content=["\']([^"\']+)', text, re.I)
    visible = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", text, flags=re.S | re.I)
    visible = re.sub(r"\s+", " ", visible).strip()
    scripts = len(re.findall(r"<script", text, re.I))
    hints = [n for n, rx in FINGERPRINTS if re.search(rx, text, re.I)]
    if gen:
        hints += [n for n, rx in FINGERPRINTS if (re.search(rx, gen.group(1), re.I) or n.lower() in gen.group(1).lower()) and n not in hints]
    return {"platform_hints": hints,
            "generator": gen.group(1) if gen else None, "jsonld_types": sorted(set(jsonld)),
            "visible_text_chars": len(visible), "script_tags": scripts,
            "likely_needs_js": len(visible) < 400 and scripts >= 3 or bool(re.search(r"enable javascript", text, re.I) and len(visible) < 1500),
            "title": (re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I) or [None, None])[1]}


def count_records(path_kind, r):
    t = r.get("text") or ""
    if r.get("status") != 200:
        return None
    try:
        d = json.loads(t)
    except Exception:
        return "not json" if path_kind not in ("sdmx",) else ("xml" if t.lstrip().startswith("<") else None)
    if path_kind == "nada":
        return (d.get("result") or {}).get("found") or (d.get("result") or {}).get("total")
    if path_kind == "ckan":
        return len(d.get("result", [])) if isinstance(d.get("result"), list) else None
    if path_kind == "pxweb":
        return len(d) if isinstance(d, list) else (d.get("page") or {}).get("totalElements")
    if path_kind == "dcat":
        return len(d.get("dataset", [])) if isinstance(d, dict) else None
    if path_kind == "openapi":
        return len(d.get("paths", {})) if isinstance(d, dict) else None
    return "json"


def probe(base, f, api=False, links=0, timing=False):
    u = urllib.parse.urlsplit(base)
    root = f"{u.scheme}://{u.netloc}"
    res = {"base": base}
    rb = f.get(root + "/robots.txt")
    res["robots"] = {"url": rb["url"], "status": rb["status"]}
    if rb["status"] == 200:
        res["robots"].update(robots_info(rb["text"]))
        res["robots"]["text"] = rb["text"][:3000]
    for k in ("snapshot_path", "sha256"):
        if k in rb:
            res["robots"][k] = rb[k]
    for path in ("/llms.txt", "/sitemap.xml"):
        r = f.get(root + path, check_robots=True)
        info = {"url": r["url"], "status": r["status"], "content_type": r.get("content_type")}
        if path == "/llms.txt" and r.get("status") == 200:
            info["looks_like_llms_txt"] = (r["text"].lstrip().startswith("#") and "<html" not in r["text"][:500].lower())
            info["first_lines"] = r["text"][:400]
        if path == "/sitemap.xml" and r.get("status") == 200:
            locs = re.findall(r"<loc>(.*?)</loc>", r["text"])
            lm = re.findall(r"<lastmod>(.*?)</lastmod>", r["text"])
            info.update(urls=len(locs), sitemap_index="<sitemapindex" in r["text"], lastmod_distinct=len(set(lm)), sample=locs[:5])
        for k in ("snapshot_path", "sha256"):
            if k in r:
                info[k] = r[k]
        res[path.strip("/")] = info
    h = f.get(base, check_robots=True)
    res["home"] = {k: h.get(k) for k in ("url", "status", "final_url", "content_type", "server", "powered_by", "ms", "snapshot_path", "sha256")}
    res["home"]["https"] = (h.get("final_url") or base).startswith("https://")
    if h.get("status") == 200:
        res["home"].update(page_info(h["text"]))
    if timing and h.get("status") == 200:
        ms = [h["ms"]] + [f.get(base)["ms"] for _ in range(2)]
        res["home"]["median_ms"] = statistics.median(ms)
    if api:
        res["api"] = []
        for kind, paths in API_PATHS.items():
            for p in paths:
                acc = "application/vnd.sdmx.structure+json, application/json" if kind == "sdmx" else "application/json"
                r = f.get(root + p, accept=acc, check_robots=True)
                res["api"].append({"kind": kind, "url": r["url"], "status": r["status"],
                                   "content_type": r.get("content_type"), "records": count_records(kind, r)})
    if links and h.get("status") == 200:
        hrefs = []
        for m in re.finditer(r'<a[^>]+href=["\']([^"\'#]+)', h["text"], re.I):
            full = urllib.parse.urljoin(h.get("final_url") or base, m.group(1).strip())
            if full.startswith(("http://", "https://")) and full not in hrefs:
                hrefs.append(full)
        same = [x for x in hrefs if urllib.parse.urlsplit(x).netloc == urllib.parse.urlsplit(h.get("final_url") or base).netloc][:links]
        broken, http_links = [], [x for x in hrefs if x.startswith("http://")]
        for x in same:
            r = f.get(x, method="HEAD", check_robots=True)
            if r["status"] in (405, 403, "error"):
                r = f.get(x, check_robots=True)
            if r["status"] == "error" or (isinstance(r["status"], int) and r["status"] >= 400):
                broken.append({"url": x, "status": r["status"]})
        res["links"] = {"sampled": len(same), "broken": broken,
                        "broken_share": round(len(broken) / len(same), 3) if same else None,
                        "http_links_on_page": http_links[:30]}
    return res


def merge(results, path):
    p = ak.Profile.load(path)
    added = []
    for r in results:
        rb = r["robots"]
        meas = {k: v for k, v in rb.items() if k not in ("text", "url", "snapshot_path", "sha256")}
        added.append(p.add_evidence("measurement", f"robots.txt, {urllib.parse.urlsplit(r['base']).netloc}", rb["url"], "live",
                                    quote=(rb.get("text") or None) and rb["text"][:600], measurement=meas,
                                    note="tools/probe.py", snapshot_path=rb.get("snapshot_path"), sha256=rb.get("sha256")))
        added.append(p.add_evidence("measurement", f"llms.txt and sitemap.xml, {urllib.parse.urlsplit(r['base']).netloc}",
                                    r["llms.txt"]["url"], "live",
                                    measurement={"llms_txt": r["llms.txt"], "sitemap_xml": r["sitemap.xml"]}, note="tools/probe.py"))
        hm = dict(r["home"])
        added.append(p.add_evidence("measurement", f"Home page fingerprint, {urllib.parse.urlsplit(r['base']).netloc}", hm.pop("url"), "live",
                                    measurement={k: v for k, v in hm.items() if k not in ("snapshot_path", "sha256")},
                                    note="tools/probe.py", snapshot_path=hm.get("snapshot_path"), sha256=hm.get("sha256"),
                                    http_status=hm.get("status") if isinstance(hm.get("status"), int) else None))
        if "api" in r:
            added.append(p.add_evidence("measurement", f"API endpoint probe, {urllib.parse.urlsplit(r['base']).netloc}", r["base"], "api",
                                        measurement=r["api"], note="tools/probe.py: fixed list of well-known paths"))
        if "links" in r:
            added.append(p.add_evidence("measurement", f"Broken-link sample, {urllib.parse.urlsplit(r['base']).netloc}", r["base"], "live",
                                        measurement=r["links"], note="tools/probe.py"))
    p.save()
    return added


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--api", action="store_true", help="probe the well-known API paths")
    ap.add_argument("--links", type=int, default=0, help="check up to N same-host links on the home page")
    ap.add_argument("--timing", action="store_true", help="median of three home page loads")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--timeout", type=float, default=25)
    ap.add_argument("--snapshots", help="folder for raw copies of what was fetched (evidence rule 3)")
    ap.add_argument("--json", help="write results here instead of stdout")
    ap.add_argument("--merge", help="append the results as evidence records to this profile")
    a = ap.parse_args(argv)
    f = Fetcher(a.delay, a.timeout, a.snapshots)
    results = [probe(u, f, a.api, a.links, a.timing) for u in a.urls]
    out = json.dumps(results, ensure_ascii=False, indent=1)
    if a.json:
        Path(a.json).write_text(out, encoding="utf-8")
    elif not a.merge:
        print(out)
    if a.merge:
        ids = merge(results, a.merge)
        print(f"added evidence {ids[0]}..{ids[-1]} to {a.merge} ({f.count} requests)")
    errors = [r["base"] for r in results if r["home"]["status"] == "error"]
    if errors:
        print("could not reach: " + ", ".join(errors) + " (record could_not_check, or retry in a browser)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
