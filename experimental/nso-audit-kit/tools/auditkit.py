"""Shared library for the pre-mission NSO audit kit.

Standard library only. Import it from the other tools, or from an authoring
script an agent writes for one audit:

    import sys; sys.path.insert(0, "<kit>/tools")
    from auditkit import Profile
    p = Profile.load("audits/GHA-20270110/profile.json")
    e = p.add_evidence(type="page", title="robots.txt", url="https://...",
                       retrieved_via="live", quote="User-agent: * Allow: /")
    p.set_check("G2", "pass", "robots.txt blocks no AI crawler.", "high", [e])
    p.save()
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from pathlib import Path

KIT_VERSION = "1.3"
BUILDER_LABEL = "kit-1.3"
KIT = Path(__file__).resolve().parent.parent
SPEC = KIT / "spec"

CHECK_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "M1", "M2", "M3", "M4", "M5",
               "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "A1", "A2", "A3", "G1", "G2", "G3", "L1", "L2",
               "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
               "T1", "T2", "T3", "T4", "T5", "I1", "I2", "I3"]
STATUS_COUNTED = ["pass", "partial", "fail", "could_not_check"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def spec(name):
    return load_json(SPEC / f"{name}.json")


def checks_spec():
    return {c["id"]: c for c in spec("checks")["checks"]}


def _v(x):
    return tuple(int(p) for p in str(x).split("."))


def profile_kit_version(profile):
    """The kit version a profile was made with. Profiles from before 1.1 may lack it: 1.0."""
    return str(profile.get("audit", {}).get("kit_version") or "1.0")


def checks_for_version(version=KIT_VERSION):
    """Check ids a profile made with this kit version must carry, in catalogue order.

    Checks added in a later version (spec field `since`) are optional in older profiles,
    so the 1.0 audits stay valid and rebuild exactly.
    """
    spec_ = checks_spec()
    return [i for i in CHECK_ORDER if _v(spec_[i].get("since", "1.0")) <= _v(version)]


def dimensions():
    return spec("dimensions")["dimensions"]


def offers():
    return spec("offers")["offers"]


def enums():
    return spec("enums")


def profile_sha(profile):
    """sha256 of the profile, canonical form (sorted keys, UTF-8)."""
    return hashlib.sha256(json.dumps(profile, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_input(data):
    """Return (profile, bundle_or_None) for a bare profile or a built bundle."""
    if "profile" in data and "audit" not in data:
        return data["profile"], data
    return data, None


def next_id(items, prefix):
    n = 0
    for it in items:
        m = re.fullmatch(prefix + r"(\d+)", str(it.get("id", "")))
        if m:
            n = max(n, int(m.group(1)))
    return f"{prefix}{n + 1}"


def today():
    return _dt.date.today().isoformat()


def recount(profile):
    """Recompute the derived counts: dimension summary counts and coverage.

    Changes values in place and keeps the key order of existing entries, so a
    profile whose counts are already right is left byte-identical.
    """
    by_dim = {}
    for c in profile.get("checks", []):
        by_dim.setdefault(c["dimension"], []).append(c)
    dims = {d["id"]: d for d in dimensions()}
    have = {s["dimension"]: s for s in profile.setdefault("dimension_summaries", [])}
    for d in dims:
        if d not in have:
            s = {"dimension": d, "headline": "TODO", "desk_visible": dims[d]["desk_visible"],
                 "confidence": "low", "counts": {}}
            profile["dimension_summaries"].append(s)
            have[d] = s
        cs = by_dim.get(d, [])
        counts = have[d].setdefault("counts", {})
        for k in STATUS_COUNTED:
            counts[k] = sum(1 for c in cs if c["status"] == k)
    order = [d["id"] for d in dimensions()]
    profile["dimension_summaries"].sort(key=lambda s: order.index(s["dimension"]) if s["dimension"] in order else 99)
    cov = profile.setdefault("coverage", {})
    cov.setdefault("pages_fetched", 0)
    cov["portals_found"] = len(profile.get("estate", []))
    cov["checks_run"] = sum(1 for c in profile.get("checks", []) if c["status"] not in ("not_run",))
    cov["checks_could_not_check"] = sum(1 for c in profile.get("checks", []) if c["status"] == "could_not_check")
    cov["external_sources_pulled"] = len({s["source"] for s in profile.get("external_scores", [])
                                         if s.get("provenance") != "not_retrieved"})
    audit_year = int(profile["audit"]["id"].split("-")[1][:4])
    for s in profile.get("external_scores", []):
        if isinstance(s.get("year"), int):
            s["stale"] = audit_year - s["year"] > 2
    return profile


def skeleton(iso3, name, country, main_url, date=None, short_name=None, region=None,
             languages=None, peers=None, agent="agent", m49=None):
    """A draft profile with every check of this kit version set to not_run."""
    date = date or today()
    aid = f"{iso3.upper()}-{date.replace('-', '')}"
    cs = checks_spec()
    nso = {"name": name, "short_name": short_name or name, "country": country, "iso3": iso3.upper()}
    if m49:
        nso["m49"] = m49
    nso.update({"region": region or "", "languages": languages or [], "main_url": main_url,
                "peer_iso3": [p.upper() for p in (peers or [])]})
    prof = {
        "profile_version": "0.1",
        "audit": {"id": aid, "started_at": f"{date}T00:00:00Z", "agent_version": agent,
                  "kit_version": KIT_VERSION, "mode": "findings_only", "review_status": "draft",
                  "headline": "TODO", "lede": "TODO", "notes": "", "network_limits": []},
        "nso": nso,
        "estate": [], "evidence": [],
        "checks": [{"id": i, "family": cs[i]["family"], "dimension": cs[i]["dimension"], "name": cs[i]["name"],
                    "status": "not_run", "result": "", "confidence": "low", "method": cs[i]["method"],
                    "evidence_ids": []} for i in checks_for_version(KIT_VERSION)],
        "findings": [], "dimension_summaries": [], "external_scores": [],
        "mission_questions": [], "unverified": [], "coverage": {"pages_fetched": 0},
    }
    return recount(prof)


class Profile:
    """Small helper to author a profile step by step. Every add_* returns the new id."""

    def __init__(self, data, path=None):
        self.data, self.bundle = split_input(data)
        self.path = path

    @classmethod
    def load(cls, path):
        return cls(load_json(path), path)

    @property
    def date(self):
        a = self.data["audit"]["id"].split("-")[1]
        return f"{a[:4]}-{a[4:6]}-{a[6:8]}"

    def add_evidence(self, type, title, url, retrieved_via, quote=None, measurement=None, note=None,
                     retrieved_at=None, cached_copy_date=None, http_status=None, gloss_en=None,
                     snapshot_path=None, sha256=None):
        if quote is None and measurement is None:
            raise ValueError("evidence needs an exact quote or a measurement")
        ev = self.data["evidence"]
        e = {"id": next_id(ev, "E"), "type": type, "title": title, "url": url,
             "retrieved_at": retrieved_at or self.date, "retrieved_via": retrieved_via}
        for k, v in (("cached_copy_date", cached_copy_date), ("http_status", http_status), ("quote", quote),
                     ("gloss_en", gloss_en), ("measurement", measurement), ("note", note),
                     ("snapshot_path", snapshot_path), ("sha256", sha256)):
            if v is not None:
                e[k] = v
        ev.append(e)
        return e["id"]

    def add_portal(self, role, label, url, status, https=None, platform=None, summary="", evidence_ids=(),
                   needs_js=None, login_required=None, third_party=None):
        es = self.data["estate"]
        p = {"id": next_id(es, "P"), "role": role, "label": label, "url": url}
        if platform:
            p["platform"] = platform
        p["status"] = status
        p["https"] = url.startswith("https://") if https is None else https
        for k, v in (("needs_js", needs_js), ("login_required", login_required), ("third_party", third_party)):
            if v is not None:
                p[k] = v
        p["summary"] = summary
        p["evidence_ids"] = list(evidence_ids)
        es.append(p)
        return p["id"]

    def set_check(self, cid, status, result, confidence, evidence_ids, portal_ids=None, needs_review=False,
                  measurements=None):
        c = next(c for c in self.data["checks"] if c["id"] == cid)
        c.update({"status": status, "result": result, "confidence": confidence, "evidence_ids": list(evidence_ids)})
        if portal_ids:
            c["portal_ids"] = list(portal_ids)
        if needs_review:
            c["needs_review"] = True
        if measurements:
            c["measurements"] = measurements
        return cid

    def add_finding(self, dimension, kind, title, observation, severity, confidence, verification,
                    check_ids, evidence_ids, action, effort, unlocks, component, offer_text, contrast=None):
        fs = self.data["findings"]
        f = {"id": next_id(fs, "F"), "dimension": dimension, "kind": kind, "title": title,
             "observation": observation, "severity": severity, "confidence": confidence,
             "verification": verification, "check_ids": list(check_ids), "evidence_ids": list(evidence_ids),
             "recommendation": {"action": action, "effort": effort, "unlocks": unlocks},
             "offer": {"component": component, "text": offer_text}, "review": {"status": "pending"}}
        if contrast:
            f["self_report_contrast"] = contrast
        fs.append(f)
        return f["id"]

    def add_score(self, source, indicator, value, unit, year, provenance, evidence_ids, note="", edition=None,
                  rank=None, history=None, peers=None):
        s = {"source": source, "indicator": indicator, "value": value, "unit": unit, "year": year}
        if edition:
            s["edition"] = edition
        if rank:
            s["rank"] = rank
        s.update({"provenance": provenance, "stale": False})
        if history:
            s["history"] = history
        if peers:
            s["peers"] = peers
        s.update({"note": note, "evidence_ids": list(evidence_ids)})
        self.data["external_scores"].append(s)
        return source

    def add_question(self, dimension, question, why, related_ids=()):
        qs = self.data["mission_questions"]
        q = {"id": next_id(qs, "Q"), "dimension": dimension, "question": question, "why": why,
             "related_ids": list(related_ids)}
        qs.append(q)
        return q["id"]

    def add_unverified(self, item, reason, next_step=""):
        self.data["unverified"].append({"item": item, "reason": reason, "next_step": next_step})

    def set_summary(self, dimension, headline, confidence="medium", level=None):
        recount(self.data)
        s = next(s for s in self.data["dimension_summaries"] if s["dimension"] == dimension)
        s["headline"] = headline
        s["confidence"] = confidence
        if level is not None:
            s["level"] = level

    def save(self, path=None):
        recount(self.data)
        path = path or self.path
        out = dict(self.bundle, profile=self.data) if self.bundle else self.data
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.replace(tmp, path)
        return path
