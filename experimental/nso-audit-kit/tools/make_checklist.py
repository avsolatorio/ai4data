#!/usr/bin/env python3
"""Write CHECKLIST.md from spec/checks.json, so the human-readable list never drifts from the spec.

    python3 tools/make_checklist.py            # writes CHECKLIST.md
    python3 tools/make_checklist.py --check    # exit 1 if CHECKLIST.md is out of date
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

KIT = Path(__file__).resolve().parent.parent


def _links():
    """Framework items and AI4Data materials per check, from spec/frameworks.json and spec/ai4data_resources.json."""
    fw, res = {}, {}
    try:
        frameworks = ak.load_json(KIT / "spec" / "frameworks.json")
        for f in frameworks["frameworks"]:
            for it in f["items"]:
                for cid in it.get("checks_1_3", it.get("checks_1_2", it.get("checks_1_1", []))):
                    fw.setdefault(cid, []).append(f"{f['id']} {it['id']}")
    except FileNotFoundError:
        pass
    try:
        r = ak.load_json(KIT / "spec" / "ai4data_resources.json")
        by_id = {x["id"]: x for x in r["resources"]}
        for cid, ids in r["by_check"].items():
            res[cid] = [f"[{by_id[i]['title']}]({by_id[i]['url']})" for i in ids if i in by_id]
    except FileNotFoundError:
        pass
    return fw, res


def render():
    spec = ak.spec("checks")
    dims = {d["id"]: d["name"] for d in ak.dimensions()}
    fw, res = _links()
    L = ["# Pre-mission audit checklist", "",
         f"Generated from `spec/checks.json` (spec {spec.get('spec_version', '?')}) by `tools/make_checklist.py`. Do not edit by hand.", "",
         "Method: M plain code, L language-model reading with a second pass, H staff judgement. "
         "Since: the kit version that added the check; a profile made with an older kit does not have it.", "",
         "Framework items and AI4Data materials come from `spec/frameworks.json` and `spec/ai4data_resources.json` "
         "(full view: `docs/CROSSWALK.md`).", "",
         "| Check | Since | Dimension | Method | Pass when | Points to |", "|---|---|---|---|---|---|"]
    for c in spec["checks"]:
        L.append(f"| {c['id']} {c['name']} | {c.get('since', '1.0')} | {c['dimension']} {dims.get(c['dimension'], '')} | {'+'.join(c['method'])} | "
                 f"{c['status_rules']['pass']} | {', '.join(str(x) for x in c['points_to_components'])} |")
    L.append("")
    for c in spec["checks"]:
        L += [f"## {c['id']} {c['name']}", "", f"**Dimension:** {c['dimension']} {dims.get(c['dimension'], '')}. "
              f"**Method:** {'+'.join(c['method'])}. **Severity if it fails:** {c['default_severity_if_fail']}. "
              f"**Since:** kit {c.get('since', '1.0')}.", "",
              c["question"], "", "**Where to look:** " + "; ".join(c["where_to_look"]), "", "**Steps:**", ""]
        L += [f"{i}. {s}" for i, s in enumerate(c["procedure"], 1)]
        L += ["", "**Status:**", ""] + [f"- {k}: {v}" for k, v in c["status_rules"].items()]
        L += ["", "**Record:** " + ", ".join(f"`{m}`" for m in c["measurement_keys"])]
        if c.get("protocol_file"):
            L += ["", f"Full protocol: `{c['protocol_file']}`."]
        if c.get("notes"):
            L += ["", "Note: " + c["notes"]]
        if fw.get(c["id"]):
            L += ["", "**Framework items:** " + ", ".join(fw[c["id"]])]
        if res.get(c["id"]):
            L += ["", "**AI4Data materials:** " + "; ".join(res[c["id"]])]
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    out, path = render(), KIT / "CHECKLIST.md"
    if "--check" in sys.argv:
        ok = path.exists() and path.read_text(encoding="utf-8") == out
        print("CHECKLIST.md is current" if ok else "CHECKLIST.md is out of date; run tools/make_checklist.py")
        sys.exit(0 if ok else 1)
    path.write_text(out, encoding="utf-8")
    print(f"wrote {path} ({len(out.splitlines())} lines)")
