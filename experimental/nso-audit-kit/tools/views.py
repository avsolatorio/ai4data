#!/usr/bin/env python3
"""Report views (kit 1.3): technical, investment and institutional, and the combined packet.

A view is the same profile filtered by framework dimension (spec/views.json). Nothing is
re-graded and no text is added, except the packet's operational section, which is built only
from the findings and from checks I1 (plan cycle), I2 (World Bank) and I3 (donors).

Used by tools/build.py --view. The planning rule for the packet:
  quick_fix  -> "Now: no new financing needed"
  project    -> the plan's mid-term point when it is within 6 months of the audit date,
                otherwise the next plan's design window
  programme  -> the next plan's design window
"""
from __future__ import annotations

import copy
import datetime as dt
import re
from html import escape as _esc

import auditkit as ak

SEV = {"high": 0, "medium": 1, "low": 2, "none": 3}
EFFORT = {"quick_fix": "quick fix", "project": "project", "programme": "programme"}
WORDS = {"pass": "Pass", "partial": "Partial", "fail": "Fail", "could_not_check": "Could not check",
         "not_run": "Not run", "not_applicable": "Not applicable"}


def esc(v):
    return _esc("" if v is None else str(v), quote=True)


def views_spec():
    return ak.spec("views")["views"]


def track_of(dim, spec=None):
    spec = spec or views_spec()
    return "technical" if dim in spec["technical"]["dimensions"] else "investment"


def apply_view(profile, view):
    """Return a copy of the profile holding only the view's dimensions, and the evidence they cite."""
    spec = views_spec()[view]
    dims = set(spec["dimensions"])
    p = copy.deepcopy(profile)
    if view in ("full", "packet"):
        return p
    p["checks"] = [c for c in p["checks"] if c["dimension"] in dims]
    p["findings"] = [f for f in p["findings"] if f["dimension"] in dims]
    p["mission_questions"] = [q for q in p.get("mission_questions", []) if q["dimension"] in dims]
    p["dimension_summaries"] = [s for s in p.get("dimension_summaries", []) if s["dimension"] in dims]
    keep = set()
    shown_estate = [] if "estate" in spec.get("hide_sections", []) else p["estate"]
    for x in p["checks"] + p["findings"] + shown_estate + p.get("external_scores", []):
        keep.update(x.get("evidence_ids", []))
    p["evidence"] = [e for e in p["evidence"] if e["id"] in keep]
    cov = p.setdefault("coverage", {})
    cov["checks_run"] = sum(1 for c in p["checks"] if c["status"] != "not_run")
    cov["checks_could_not_check"] = sum(1 for c in p["checks"] if c["status"] == "could_not_check")
    return p


def _date(s):
    try:
        return dt.date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def plan_point(effort, i1, audit_date):
    """Where a fix fits in the statistics plan's cycle (rule in the module docstring)."""
    if effort == "quick_fix":
        return "Now: no new financing needed"
    if not i1:
        return "Plan cycle not checked (I1)"
    mid, nxt = _date(i1.get("midterm_point")), i1.get("next_design_window")
    t = _date(audit_date)
    if effort == "project" and mid and t and abs((mid - t).days) <= 183:
        return f"{i1.get('plan', 'Plan')} mid-term review ({i1.get('midterm_point')})"
    return f"Next plan's design (from {nxt})" if nxt else "Next plan's design"


def packet_data(profile, offers):
    spec = views_spec()
    ck = {c["id"]: c for c in profile["checks"]}
    off = {o["component"]: o for o in offers}
    i1c = ck.get("I1")
    i1 = i1c.get("measurements") if i1c and i1c["status"] not in ("not_run", "could_not_check") else None
    audit_date = (profile["audit"].get("started_at") or "")[:10]
    qs = profile.get("mission_questions", [])
    rows, strengths = [], []
    for f in profile["findings"]:
        tr = track_of(f["dimension"], spec)
        if f["kind"] == "strength":
            strengths.append({"id": f["id"], "track": tr, "title": f["title"]})
            continue
        o = off.get(f["offer"]["component"], {})
        rows.append({"id": f["id"], "title": f["title"], "track": tr, "severity": f["severity"], "kind": f["kind"],
                     "dimension": f["dimension"], "action": f["recommendation"]["action"],
                     "effort": f["recommendation"].get("effort"),
                     "support": (f"Component {f['offer']['component']}: " if f["offer"]["component"] else "") + o.get("name", ""),
                     "support_text": f["offer"].get("text") or "",
                     "plan_point": plan_point(f["recommendation"].get("effort"), i1, audit_date),
                     "questions": [q["id"] for q in qs if f["id"] in q.get("related_ids", [])]})
    rows.sort(key=lambda r: (SEV.get(r["severity"], 9), 0 if r["track"] == "technical" else 1, r["dimension"]))

    def line(cid):
        c = ck.get(cid)
        if not c or c["status"] == "not_run":
            return {"check": cid, "status": "not_run", "text": "Not run."}
        return {"check": cid, "status": c["status"], "text": c.get("result", "")}
    if i1:
        timing = (f"{i1.get('plan', 'The plan')} runs {i1.get('start')} to {i1.get('end')}: {i1.get('months_left')} months left "
                  f"at the audit date. Halfway point {i1.get('midterm_point')}; design of the next plan from about "
                  f"{i1.get('next_design_window')}. Funding: "
                  + {True: "shown as funded.", False: "shown as not funded."}.get(i1.get("funded"), "not shown in a published source."))
    else:
        timing = "The statistics plan's cycle was not checked (I1), so no planning points are given."
    by_track = {t: sum(1 for r in rows if r["track"] == t) for t in ("technical", "investment")}
    by_offer = {}
    for r in rows:
        by_offer.setdefault(r["support"], []).append(r["id"])
    return {"timing": timing, "financing": [line("I2"), line("I3")], "rows": rows, "strengths": strengths,
            "counts": by_track, "by_offer": by_offer}


def packet_html(d):
    fin = "".join(f'<li><b>{esc(x["check"])}</b> <span class="status st-{esc(x["status"])}">{esc(WORDS.get(x["status"], x["status"]))}</span> '
                  f'{esc(x["text"])}</li>' for x in d["financing"])
    trs = "".join(
        f'<tr><td data-l="Gap"><b>{esc(r["id"])}</b> {esc(r["title"])}</td>'
        f'<td data-l="Track">{"Technical" if r["track"] == "technical" else "Investment and institutional"}</td>'
        f'<td data-l="Severity"><span class="tag sev-{esc(r["severity"])}">{esc(r["severity"])}</span></td>'
        f'<td data-l="Fix">{esc(r["action"])} <span style="color:var(--soft)">({esc(EFFORT.get(r["effort"], r["effort"]))})</span></td>'
        f'<td data-l="Support">{esc(r["support"])}' + (f'<br><span style="color:var(--soft);font-size:13px">{esc(r["support_text"])}</span>' if r["support_text"] else "") + "</td>"
        f'<td data-l="When it can be planned">{esc(r["plan_point"])}</td>'
        f'<td data-l="Mission questions">{esc(", ".join(r["questions"]) or "None")}</td></tr>' for r in d["rows"])
    strs = "".join(f'<li><b>{esc(s["id"])}</b> {esc(s["title"])} <span style="color:var(--soft)">'
                   f'({"technical" if s["track"] == "technical" else "investment and institutional"})</span></li>' for s in d["strengths"])
    offers = "".join(f'<li><b>{esc(k)}</b>: {esc(", ".join(v))}</li>' for k, v in d["by_offer"].items())
    return ('<section class="band alt" id="packet"><div class="wrap"><h2>Operational investment packet</h2>'
            f'<p>{d["counts"]["technical"]} technical and {d["counts"]["investment"]} investment and institutional gaps, lined up with the support '
            "each points to, where it fits in the statistics plan, and the financing found. Every line comes from the findings and checks in this report; nothing is added.</p>"
            '<div class="grid2"><div class="card"><h3>When it can be planned</h3>'
            f'<p>{esc(d["timing"])}</p><p style="color:var(--soft);font-size:14px">Quick fixes need no new financing. Projects fit the mid-term review when it falls within six months of the audit, otherwise the next plan. Programmes fit the next plan\'s design.</p></div>'
            f'<div class="card"><h3>Who finances statistics now</h3><ul class="plain">{fin}</ul></div></div>'
            '<h3 style="margin-top:22px">What to fund, in order</h3><div class="scroll"><table class="stack"><thead><tr><th>Gap</th><th>Track</th><th>Severity</th>'
            f'<th>Fix</th><th>Support</th><th>When it can be planned</th><th>Mission questions</th></tr></thead><tbody>{trs}</tbody></table></div>'
            f'<div class="grid2" style="margin-top:22px"><div class="card"><h3>Support packages, by gap</h3><ul class="plain">{offers}</ul></div>'
            f'<div class="card"><h3>Strengths to build on</h3><ul class="plain">{strs or "<li>None recorded.</li>"}</ul></div></div>'
            "</div></section>\n")


def packet_md(d, profile, view_title="Operational investment packet"):
    nso, a = profile["nso"], profile["audit"]
    L = [f"# {view_title}: {nso.get('short_name') or nso['name']}", "",
         f"Audit {a['id']}. Internal draft for the AI4Data team; not reviewed. Built from the profile; nothing is added.", "",
         "## When it can be planned", "", d["timing"], "",
         "## Who finances statistics now", ""]
    L += [f"- **{x['check']}** ({WORDS.get(x['status'], x['status'])}): {x['text']}" for x in d["financing"]]
    L += ["", "## What to fund, in order", "",
          "| Gap | Track | Severity | Fix | Support | When it can be planned | Mission questions |", "|---|---|---|---|---|---|---|"]
    for r in d["rows"]:
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")  # noqa: E731
        L.append(f"| {r['id']} {cell(r['title'])} | {'Technical' if r['track'] == 'technical' else 'Investment and institutional'} | "
                 f"{r['severity']} | {cell(r['action'])} ({EFFORT.get(r['effort'], r['effort'])}) | {cell(r['support'])} | "
                 f"{cell(r['plan_point'])} | {', '.join(r['questions']) or 'None'} |")
    L += ["", "## Strengths to build on", ""] + [f"- {s['id']} {s['title']}" for s in d["strengths"]]
    return "\n".join(L) + "\n"


def decorate(page, view, packet=None):
    """Add the view line, hide sections the view leaves out, and insert the packet section."""
    spec = views_spec()[view]
    if view == "full":
        return page
    other = spec.get("other_view")
    line = f"{spec['title']}. {spec['about']}" + (
        f" The {views_spec()[other]['title'].lower()} report is separate." if other else "")
    page = re.sub(r'(<div class="draft"[^>]*>.*?</div>\n)', lambda m: m.group(1) + f'<div class="viewline">{esc(line)}</div>\n', page, count=1, flags=re.S)
    css = ".viewline{padding:10px max(5vw,16px);border-bottom:1px solid var(--line);font-size:14px;background:var(--bg)}"
    for sec in spec.get("hide_sections", []):
        css += f"#{sec}{{display:none}}"
        page = re.sub(rf'<a href="#{sec}">[^<]*</a>', "", page, count=1)
    page = page.replace("</style>", css + "</style>", 1)
    if packet is not None:
        page = page.replace('<section class="band alt" id="top">', packet_html(packet) + '<section class="band alt" id="top">', 1)
        page = re.sub(r'(<nav class="scroll"[^>]*>\s*<a href="#overview">Overview</a>)', r'\1<a href="#packet">Investment packet</a>', page, count=1)
    return page
