"""Render the audit bundle as one self-contained HTML page with no JavaScript.

The content and order follow the interactive page (template/report.html), so the
two can be read side by side. Evidence sits in an annex with anchors; findings and
checks link to it. Used for phone previews (iPhone Files shows no JavaScript pages),
email attachments and printing to PDF.
"""
from __future__ import annotations

import json
import re
from html import escape as _esc
from pathlib import Path

import auditkit as ak

E = ak.enums()
WORDS = {**{k: v for k, v in E["check_status"].items()}, **E["portal_status"]}
WORDS.update({"pass": "Pass", "partial": "Partial", "fail": "Fail", "could_not_check": "Could not check",
              "not_applicable": "Not applicable", "not_run": "Not run", "ok": "Works"})
PROV = E["score_provenance"]
VIA = E["retrieved_via"]
ROLES = E["portal_roles"]
METH = {"M": "machine", "L": "language model", "H": "staff"}

EXTRA_CSS = """
.tile{display:block;text-decoration:none}
details{margin-top:10px}
details>summary{cursor:pointer;font-size:14px;font-weight:600;min-height:32px}
.evl{font-size:13.5px;color:var(--soft);margin-top:6px}
.evl a{color:inherit}
.ev{scroll-margin-top:72px}
.ev:target{border-color:var(--green);box-shadow:0 0 0 2px var(--green)}
.static-note{font-size:13px;color:var(--soft);margin-top:8px}
@media print{
 nav.scroll,.static-note{display:none}
 .band{padding:14px 0}
 .card,.ev,tr{break-inside:avoid}
 details{display:block}details>summary{list-style:none}
 a{text-decoration:none}
 body{font-size:12px}
 .draft{background:#000;color:#fff}
}
"""


def esc(v):
    return _esc("" if v is None else str(v), quote=True)


def css():
    t = (ak.KIT / "template" / "report.html").read_text(encoding="utf-8")
    m = re.search(r"<style>(.*?)</style>", t, re.S)
    return m.group(1) + EXTRA_CSS


def st(s):
    return f'<span class="status st-{esc(s)}">{esc(WORDS.get(s, s))}</span>'


def sev_tag(f):
    if f["kind"] == "strength" or f["severity"] == "none":
        return '<span class="tag strength">Strength</span>'
    return f'<span class="tag sev-{esc(f["severity"])}">{esc(f["severity"])} severity</span>'


def ev_links(ids):
    if not ids:
        return ""
    return '<div class="evl">Evidence: ' + ", ".join(f'<a href="#{esc(i)}">{esc(i)}</a>' for i in ids) + "</div>"


def ev_block(e, anchor=False):
    m = ""
    if e.get("measurement") is not None:
        m = f"<pre>{esc(json.dumps(e['measurement'], ensure_ascii=False, indent=1))}</pre>"
    parts = [(f'<div class="ev" id="{esc(e["id"])}"><div>' if anchor else '<div class="ev"><div>') + f'<b>{esc(e.get("title") or e["id"])}</b> '
             f'<span class="k">{esc(e["id"])}</span></div>']
    if e.get("url"):
        parts.append(f'<div><a href="{esc(e["url"])}" rel="noopener">{esc(e["url"])}</a></div>')
    meta = f'{esc(VIA.get(e["retrieved_via"], e["retrieved_via"]))} · {esc(e["retrieved_at"])}'
    if e.get("cached_copy_date"):
        meta += f' · stored copy dated {esc(e["cached_copy_date"])}'
    if e.get("http_status"):
        meta += f' · HTTP {esc(e["http_status"])}'
    parts.append(f'<div class="k">{meta}</div>')
    if e.get("quote"):
        parts.append(f"<q>{esc(e['quote'])}</q>")
    if e.get("gloss_en"):
        parts.append(f'<div class="k">English: {esc(e["gloss_en"])}</div>')
    parts.append(m)
    if e.get("note"):
        parts.append(f'<div class="k" style="margin-top:6px">{esc(e["note"])}</div>')
    if e.get("snapshot_path"):
        parts.append(f'<div class="k">Snapshot {esc(e["snapshot_path"])} · sha256 {esc((e.get("sha256") or "")[:12])}</div>')
    parts.append("</div>")
    return "".join(parts)


def render(bundle):
    P, DIMS, OFF = bundle["profile"], bundle["dimensions"], bundle["offers"]
    dim_name = {d["id"]: d["name"] for d in DIMS}
    off_name = {o["component"]: o["name"] for o in OFF}
    CK = {c["id"]: c for c in P["checks"]}
    EV = {e["id"]: e for e in P["evidence"]}
    a, nso = P["audit"], P["nso"]
    approved = a.get("review_status") == "approved"
    findings = [f for f in P["findings"] if not (approved and f.get("review", {}).get("status") == "rejected")]
    summ = {s["dimension"]: s for s in P["dimension_summaries"]}
    short = nso.get("short_name") or nso["name"]
    o = []
    w = o.append
    w('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
      '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
      f"<title>{esc(short)} pre-mission audit</title>\n<style>{css()}</style>\n</head>\n<body>\n")
    if approved:
        banner = f"Reviewed by {a.get('operator') or 'staff'}" + (f" on {a['approved_at']}" if a.get("approved_at") else "") \
                 + ". Internal to the AI4Data team."
    else:
        banner = "Internal draft. Not reviewed. Do not share outside the AI4Data team."
    w(f'<div class="draft">{esc(banner)}</div>\n')
    nav = [("overview", "Overview"), ("top", "Top findings"), ("findings", "All findings"), ("estate", "Portals"),
           ("scores", "External scores"), ("offers", "Support offers"), ("checks", "Checks"),
           ("questions", "Mission questions"), ("limits", "Not verified"), ("method", "Method"), ("evidence", "Evidence")]
    w('<nav class="scroll" aria-label="Sections">' + "".join(f'<a href="#{i}">{t}</a>' for i, t in nav) + "</nav>\n")

    # overview
    meta = f"{nso['name']} · {nso.get('country') or nso['iso3']} · Audit {a['id']} · {(a.get('started_at') or '')[:10]}"
    if a.get("mode") == "findings_only":
        meta += " · Findings only, no maturity levels"
    n_fail = sum(1 for c in P["checks"] if c["status"] == "fail")
    offers_used = {f["offer"]["component"] for f in findings if f["offer"]["component"] > 0}
    figs = [(len(P["estate"]), "public portals found"), (f"{n_fail}/{len(P['checks'])}", "checks failed"),
            (len(findings), "findings with evidence"), (len(offers_used), "support offers matched")]
    tiles = []
    for d in DIMS:
        cs = [c for c in P["checks"] if c["dimension"] == d["id"]]
        n = len(cs) or 1
        seg = "".join(f'<i class="{k}" style="width:{len([c for c in cs if c["status"] == k]) / n * 100:g}%"></i>'
                      for k in ak.STATUS_COUNTED if any(c["status"] == k for c in cs))
        tiles.append(f'<a class="tile" href="#dim-{esc(d["id"])}"><div class="n">{esc(d["id"])} {esc(d["name"])}</div>'
                     f'<div class="h">{esc(summ.get(d["id"], {}).get("headline", ""))}</div>'
                     f'<div class="seg" aria-label="{len(cs)} checks">{seg}</div></a>')
    w('<section class="band" id="overview"><div class="wrap hero"><div>'
      f'<div class="meta">{esc(meta)}</div><h1>{esc(a.get("headline") or "Pre-mission audit of " + nso["name"])}</h1>'
      f'<p class="lede">{esc(a.get("lede", ""))}</p><div class="figs">'
      + "".join(f"<div><b>{esc(b)}</b><span>{esc(s)}</span></div>" for b, s in figs) + "</div>"
      '<p class="static-note">This is the version of the report that needs no JavaScript. The interactive page has the same content.</p></div>'
      '<div class="map"><h3>Checks by framework dimension</h3><div class="sub">Each bar shows the checks run for that dimension. '
      'Choose a dimension to see its findings.</div><div class="pill">' + "".join(tiles) + "</div>"
      '<div class="key"><span><i style="background:#fff"></i>Pass</span><span><i style="background:rgba(255,255,255,.6)"></i>Partial</span>'
      '<span><i style="background:#0b0b10"></i>Fail</span><span><i></i>Could not check</span></div></div></div></section>\n')

    def card(f, with_ev=True):
        tags = (f'<span class="tag">{esc(f["dimension"])} {esc(dim_name.get(f["dimension"]))}</span>{sev_tag(f)}'
                f'<span class="tag">{esc(f["confidence"])} confidence</span>')
        if not approved:
            tags += f'<span class="tag">Review: {esc(f.get("review", {}).get("status", "pending"))}</span>'
        off = esc(off_name.get(f["offer"]["component"], "")) + (" · " + esc(f["offer"]["text"]) if f["offer"].get("text") else "")
        body = (f'<div class="card" id="{esc(f["id"])}"><div class="tags">{tags}</div><h3>{esc(f["title"])}</h3>'
                f'<div>{esc(f["observation"])}</div><div class="offer"><b>We recommend:</b> {esc(f["recommendation"]["action"])}'
                f'<br><b>Support:</b> {off}</div>')
        if not with_ev:
            return body + f'<div class="evl"><a href="#{esc(f["id"])}-full">Details and evidence</a></div></div>'
        rec = f["recommendation"]
        det = []
        if rec.get("unlocks"):
            det.append(f"<p><b>What it unlocks:</b> {esc(rec['unlocks'])}</p>")
        det.append(f'<p class="k" style="color:var(--soft)">Effort: {esc(str(rec.get("effort", "")).replace("_", " "))} · '
                   f'{esc(f["verification"])} · {esc(f["id"])}</p>')
        if f.get("self_report_contrast"):
            det.append(f"<p><b>How this tests a self-reported answer:</b> {esc(f['self_report_contrast'])}</p>")
        if f.get("check_ids"):
            det.append('<ul class="plain">' + "".join(
                f'<li>{esc(c)} {esc(CK[c]["name"])} {st(CK[c]["status"])} <span style="color:var(--soft)">{esc(CK[c].get("result", ""))}</span></li>'
                for c in f["check_ids"] if c in CK) + "</ul>")
        det.append("".join(ev_block(EV[i]) for i in f["evidence_ids"] if i in EV))
        return (body.replace(f'id="{esc(f["id"])}"', f'id="{esc(f["id"])}-full"', 1)
                + f'<details><summary>Evidence and checks ({len(f["evidence_ids"])})</summary>{"".join(det)}</details></div>')

    top = [f for f in findings if f["severity"] == "high"] + [f for f in findings if f["kind"] == "strength"][:3]
    w('<section class="band alt" id="top"><div class="wrap"><h2>What matters most</h2>'
      "<p>High-severity gaps and the office's strengths. Each links to its evidence.</p>"
      '<div class="grid2">' + "".join(card(f, False) for f in top) + "</div></div></section>\n")

    w('<section class="band" id="findings"><div class="wrap"><h2>All findings</h2>'
      "<p>Each finding states what was seen, what we recommend and which AI4Data support fits. Open one to see every piece of evidence behind it.</p>"
      f'<div class="count">{len(findings)} findings</div>')
    for d in DIMS:
        fs = [f for f in findings if f["dimension"] == d["id"]]
        if not fs:
            continue
        s = summ.get(d["id"])
        vis = ""
        if s:
            vis = " · " + {"signals_only": "Desk signals only", "partial": "Partly visible from the desk"}.get(
                s.get("desk_visible"), "Visible from the desk")
        w(f'<div class="dimhead" id="dim-{esc(d["id"])}"><h3>{esc(d["id"])} {esc(d["name"])}</h3>'
          f'<p>{esc((s or {}).get("headline", ""))}{vis}</p></div><div class="grid2">' + "".join(card(f) for f in fs) + "</div>")
    for d in DIMS:  # anchors for dimensions without findings
        if not any(f["dimension"] == d["id"] for f in findings):
            w(f'<div id="dim-{esc(d["id"])}"></div>')
    w("</div></section>\n")

    # estate
    est = []
    for p in P["estate"]:
        pl = p.get("platform") or {}
        u = esc(ROLES.get(p["role"], p["role"]))
        if pl.get("name"):
            u += " · " + esc(pl["name"]) + (" " + esc(pl["version"]) if pl.get("version") else "") + \
                 (" (inferred)" if pl.get("confidence") and pl["confidence"] != "high" else "")
        if p.get("third_party"):
            u += " · partner-hosted"
        if p.get("https") is False:
            u += " · no HTTPS"
        est.append(f'<div class="card" id="{esc(p["id"])}"><div><b>{esc(p.get("label") or ROLES.get(p["role"]))}</b><div class="u">{u}</div></div>'
                   f'<div>{st(p["status"])}</div><div style="grid-column:1/-1;font-size:14px">{esc(p.get("summary", ""))}</div>'
                   f'<div class="u" style="grid-column:1/-1"><a href="{esc(p["url"])}" rel="noopener">{esc(p["url"])}</a></div>'
                   f'<div style="grid-column:1/-1">{ev_links(p.get("evidence_ids"))}</div></div>')
    w('<section class="band alt" id="estate"><div class="wrap"><h2>Public portals</h2>'
      "<p>Every portal the audit found, with its software and what happened when it was read.</p>"
      '<div class="est grid2">' + "".join(est) + "</div></div></section>\n")

    # scores
    wp = next((s for s in P["external_scores"] if s.get("peers") and isinstance(s.get("value"), (int, float))), None)
    if wp:
        rows = sorted([{"name": nso.get("country") or nso["iso3"], "value": wp["value"], "me": 1}] + wp["peers"],
                      key=lambda r: -r["value"])
        mx = max([r["value"] for r in rows] + [100])
        peers = "".join(f'<div class="row{" me" if r.get("me") else ""}"><span>{esc(r["name"])}</span>'
                        f'<div class="bar"><i style="width:{r["value"] / mx * 100:.1f}%"></i></div><span>{esc(r["value"])}</span></div>'
                        for r in rows)
        peerh = f"{wp['indicator']}, {wp['year']}"
        peernote = f"{PROV.get(wp['provenance'], '')}{' · older than the latest edition' if wp.get('stale') else ''}. {wp.get('note', '')}"
    else:
        peers, peerh, peernote = "", "No peer comparison in this run", ""
    trs = []
    for s in P["external_scores"]:
        v = s["value"] if s.get("value") is not None else "Not retrieved"
        yr = esc(s.get("year") if s.get("year") is not None else "")
        if s.get("edition"):
            yr += "<br>" + esc(s["edition"])
        if s.get("stale"):
            yr += '<br><span class="status st-partial">Older edition</span>'
        trs.append(f'<tr><td data-l="Source"><b>{esc(s["indicator"])}</b>' + (f'<br><span style="color:var(--soft)">{esc(s["rank"])}</span>' if s.get("rank") else "")
                   + f'</td><td data-l="Value">{esc(v)}</td><td data-l="Year">{yr}</td><td data-l="Where from">{esc(PROV.get(s["provenance"], s["provenance"]))}'
                   + (f'<br><span style="color:var(--soft)">{esc(s["note"])}</span>' if s.get("note") else "")
                   + ev_links(s.get("evidence_ids")) + "</td></tr>")
    w('<section class="band" id="scores"><div class="wrap"><h2>External scores</h2>'
      "<p>Scores from outside sources, with their year and where the figure came from.</p><div class=\"grid2\">"
      f'<div class="card"><h3>{esc(peerh)}</h3><div class="rows" style="margin-top:12px">{peers}</div>'
      f'<p class="count" style="margin-top:10px">{esc(peernote)}</p></div>'
      '<div class="card scroll"><table class="stack"><thead><tr><th>Source</th><th>Value</th><th>Year</th><th>Where from</th></tr></thead><tbody>'
      + "".join(trs) + "</tbody></table></div></div></div></section>\n")

    # offers
    used = [o_ for o_ in OFF if any(f["offer"]["component"] == o_["component"] for f in findings)]
    used.sort(key=lambda x: (-(x["component"] > 0), -x["component"]))
    oc = []
    for o_ in used:
        fs = [f for f in findings if f["offer"]["component"] == o_["component"]]
        oc.append(f'<div class="card"><div class="tags"><span class="tag">{"Component " + esc(o_["component"]) if o_["component"] else "No package"}</span>'
                  f'<span class="tag">{len(fs)} finding{"s" if len(fs) > 1 else ""}</span></div><h3>{esc(o_["name"])}</h3>'
                  f'<p style="color:var(--soft);font-size:14px">{esc(o_["offer"])}</p><ul class="plain">'
                  + "".join(f'<li><a href="#{esc(f["id"])}-full">{esc(f["title"])}</a></li>' for f in fs) + "</ul></div>")
    w('<section class="band alt" id="offers"><div class="wrap"><h2>Support that fits</h2>'
      "<p>Findings grouped by the AI4Data support component they point to.</p><div class=\"grid2\">" + "".join(oc) + "</div></div></section>\n")

    # checks
    counts = " · ".join(f"{WORDS[k]} {sum(1 for c in P['checks'] if c['status'] == k)}" for k in ["fail", "partial", "pass", "could_not_check"])
    rows = []
    for c in P["checks"]:
        rows.append(f'<tr id="check-{esc(c["id"])}"><td data-l="Check"><b>{esc(c["id"])}</b> {esc(c.get("name", ""))}'
                    + ('<br><span style="color:var(--soft)">Needs staff review</span>' if c.get("needs_review") else "")
                    + f'<br><span style="color:var(--soft);font-size:13px">Method: {esc(", ".join(METH.get(m, m) for m in c.get("method", [])) or "none")}</span></td>'
                    f'<td data-l="Dimension">{esc(c["dimension"])} {esc(dim_name.get(c["dimension"]))}</td><td data-l="Status">{st(c["status"])}</td>'
                    f'<td data-l="Result">{esc(c.get("result", ""))}{ev_links(c.get("evidence_ids"))}</td><td data-l="Confidence">{esc(c["confidence"])}</td></tr>')
    w('<section class="band" id="checks"><div class="wrap"><h2>All checks</h2>'
      f'<p class="count">{len(P["checks"])} checks · {esc(counts)}</p>'
      '<div class="scroll"><table class="stack"><thead><tr><th>Check</th><th>Dimension</th><th>Status</th><th>Result</th><th>Confidence</th></tr></thead><tbody>'
      + "".join(rows) + "</tbody></table></div></div></section>\n")

    qs = sorted(P.get("mission_questions", []), key=lambda q: q["dimension"])
    w('<section class="band alt" id="questions"><div class="wrap"><h2>Questions for the mission</h2><p>What the desk review could not settle.</p><div class="grid2">'
      + ("".join(f'<div class="card"><div class="tags"><span class="tag">{esc(q["dimension"])} {esc(dim_name.get(q["dimension"]))}</span></div>'
                 f'<h3>{esc(q["question"])}</h3>' + (f'<p style="color:var(--soft);font-size:14px;margin:0">{esc(q["why"])}</p>' if q.get("why") else "") + "</div>"
                 for q in qs) or "<p>No open questions.</p>") + "</div></div></section>\n")

    unv = "".join(f"<li><b>{esc(u['item'])}.</b> {esc(u['reason'])}" + (f' <span style="color:var(--soft)">Next: {esc(u["next_step"])}</span>' if u.get("next_step") else "") + "</li>"
                  for u in P.get("unverified", []))
    lim = "".join(f"<li>{esc(n)}</li>" for n in a.get("network_limits", [])) + (f"<li>{esc(a['notes'])}</li>" if a.get("notes") else "")
    w('<section class="band" id="limits"><div class="wrap"><h2>What we could not verify</h2><div class="grid2">'
      f'<div><ul class="plain">{unv}</ul></div><div class="lim"><h3>Limits of this run</h3><ul class="plain">{lim}</ul></div></div></div></section>\n')

    mode = ("This report shows findings only. It gives no maturity levels or overall rating, because a desk review sees public outputs and most of Pillar I needs the mission."
            if a.get("mode") == "findings_only" else "Provisional levels are shown for Pillar II only and need staff review.")
    cov = P.get("coverage", {})
    covr = [("Portals found", cov.get("portals_found")), ("Pages and files read", cov.get("pages_fetched")), ("Checks run", cov.get("checks_run")),
            ("Checks that could not run", cov.get("checks_could_not_check")), ("External sources pulled", cov.get("external_sources_pulled")),
            ("Evidence records", len(P["evidence"])), ("Review status", a.get("review_status"))]
    w('<section class="band alt" id="method"><div class="wrap"><h2>How this audit was made</h2><div class="grid2"><div>'
      "<p>Every finding rests on a page, file, API response or published score that anyone can check. Each piece of evidence records its address, the date it was read and how it was read. Exact quotes are kept in their original words.</p>"
      "<p>Confidence is high for machine checks with a stored response or a direct quote from the office's current page; medium for a reading confirmed by a second pass or a score under two years old; low for an inference, a stored copy or an older score. Low-confidence evidence never drives a recommendation alone.</p>"
      f"<p>{esc(mode)}</p></div><div class=\"card\"><table><tbody>"
      + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in covr if v is not None) + "</tbody></table></div></div></div></section>\n")

    w('<section class="band" id="evidence"><div class="wrap"><h2>Evidence</h2>'
      f"<p>All {len(P['evidence'])} evidence records, in the order they were collected.</p>"
      + "".join(ev_block(e, anchor=True) for e in P["evidence"]) +
      f'<footer style="margin-top:22px">Built from evidence profile {esc(a["id"])}, agent {esc(a.get("agent_version"))}, '
      f'report builder {esc(bundle["builder"])}. Profile sha256 {esc(bundle["sha"][:16])}. No-JavaScript version.</footer></div></section>\n')
    w("</body>\n</html>\n")
    return "".join(o)
