#!/usr/bin/env python3
"""Build the audit report from one profile.json.

    python3 tools/build.py audits/ZAF-20261216/profile.json --out audits/ZAF-20261216/build

Writes, in the output folder:
  index.html   interactive page (needs JavaScript), for publishing as a private artifact
  static.html  the same content pre-rendered, no JavaScript: phone previews, email, print
  report.pdf   only with --pdf, made from static.html with LibreOffice when it is installed
  bundle.json  the data block embedded in index.html (profile + dimensions + offers + sha)
  manifest.json  sha256 of every output, the profile sha and the kit version
  packet.md    only with --view packet: the operational investment section as Markdown

Views (kit 1.3, spec/views.json): --view technical (data, metadata, standards, machine and AI
access, platforms; AI for Data - Data for AI support), --view investment (strategy, law,
skills, plan cycle, financing), --view packet (both, plus an operational investment section),
--view all (the three, each in its own subfolder of --out). The default, full, is unchanged.

The build is deterministic: the same profile and kit version give byte-identical files.
It runs the validator first and stops on errors unless --no-validate is given.
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402
import static_report  # noqa: E402
import views as vw  # noqa: E402


def make_bundle(profile, builder_label):
    return {"profile": profile, "dimensions": ak.dimensions(), "offers": ak.offers(),
            "builder": builder_label, "sha": ak.profile_sha(profile)}


def render_interactive(bundle):
    t = (ak.KIT / "template" / "report.html").read_text(encoding="utf-8")
    nso = bundle["profile"]["nso"]
    title = html.escape(f"{nso.get('short_name') or nso['name']} pre-mission audit", quote=False)
    js = json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/")
    return t.replace("{{TITLE}}", title, 1).replace("{{AUDIT_DATA}}", js, 1)


def to_pdf(static_path, out_dir):
    """Best effort. A browser's Print > Save as PDF on static.html gives the best result."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None, "LibreOffice not installed; open static.html in a browser and print to PDF."
    src = static_path
    if shutil.which("pandoc"):  # LibreOffice reads a .docx far better than this HTML
        src = out_dir / "report.docx"
        r = subprocess.run(["pandoc", str(static_path), "-o", str(src)], capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            src = static_path
    filt = "pdf" if src.suffix == ".docx" else "pdf:writer_web_pdf_Export"
    r = subprocess.run([soffice, "--headless", "--convert-to", filt, "--outdir", str(out_dir), str(src)],
                       capture_output=True, text=True, timeout=300)
    pdf = out_dir / (src.stem + ".pdf")
    if src.suffix == ".docx":
        src.unlink(missing_ok=True)
    if r.returncode != 0 or not pdf.exists():
        return None, f"LibreOffice failed: {r.stderr.strip()[:300]}"
    final = out_dir / "report.pdf"
    if pdf != final:
        pdf.replace(final)
    return final, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--out", help="output folder (default: build/ next to the profile)")
    ap.add_argument("--builder-label", default=ak.BUILDER_LABEL,
                    help="label stored in the page footer (the hand-run audits used 0.1)")
    ap.add_argument("--pdf", action="store_true", help="also make report.pdf with LibreOffice")
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--view", default="full", choices=["full", "technical", "investment", "packet", "all"])
    a = ap.parse_args(argv)
    if a.view == "all":
        base = Path(a.out) if a.out else Path(a.profile).parent / "build"
        rc = 0
        for i, v in enumerate(("technical", "investment", "packet")):
            args = [a.profile, "--out", str(base / v), "--view", v, "--builder-label", a.builder_label]
            args += ["--no-validate"] if (a.no_validate or i) else []
            args += ["--no-static"] if a.no_static else []
            args += ["--pdf"] if a.pdf else []
            rc = rc or main(args)
        return rc

    src = Path(a.profile)
    profile, bundle_in = ak.split_input(ak.load_json(src))
    if bundle_in:
        if bundle_in.get("dimensions") != ak.dimensions() or bundle_in.get("offers") != ak.offers():
            print("note: the input bundle's dimensions or offers differ from spec/; the spec versions are used.")
    if not a.no_validate:
        import validate
        errs, warns = validate.validate(ak.load_json(src))
        for w in warns:
            print("warning:", w)
        if errs:
            for e in errs:
                print("error:", e)
            print(f"{len(errs)} error(s); fix them or pass --no-validate.")
            return 1

    out = Path(a.out) if a.out else src.parent / "build"
    out.mkdir(parents=True, exist_ok=True)
    source_sha = ak.profile_sha(profile)
    packet = None
    if a.view != "full":
        spec = vw.views_spec()[a.view]
        if a.view == "packet":
            packet = vw.packet_data(profile, ak.offers())
        profile = vw.apply_view(profile, a.view)
    bundle = make_bundle(profile, a.builder_label)
    if a.view != "full":
        bundle["dimensions"] = [d for d in bundle["dimensions"] if d["id"] in spec["dimensions"]]
        bundle["view"] = {"id": a.view, "title": spec["title"], "source_profile_sha256": source_sha}

    def deco(page, interactive):
        if a.view == "full":
            return page
        short = profile["nso"].get("short_name") or profile["nso"]["name"]
        page = page.replace(f"<title>{html.escape(short, quote=False)} pre-mission audit</title>",
                            f"<title>{html.escape(short, quote=False)}: {spec['title']}</title>", 1)
        if interactive:
            page = page.replace(" pre-mission audit`;", f": {spec['title']}`;", 1)
        return vw.decorate(page, a.view, packet)
    files = {}
    (out / "index.html").write_text(deco(render_interactive(bundle), True), encoding="utf-8")
    files["index.html"] = out / "index.html"
    (out / "bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    files["bundle.json"] = out / "bundle.json"
    if not a.no_static:
        (out / "static.html").write_text(deco(static_report.render(bundle), False), encoding="utf-8")
        files["static.html"] = out / "static.html"
        if a.pdf:
            pdf, err = to_pdf(out / "static.html", out)
            if pdf:
                files["report.pdf"] = pdf
            else:
                print("note:", err)
    if packet is not None:
        (out / "packet.md").write_text(vw.packet_md(packet, profile), encoding="utf-8")
        files["packet.md"] = out / "packet.md"
    man = {"audit_id": profile["audit"]["id"], "kit_version": ak.KIT_VERSION, "builder": a.builder_label,
           "profile_sha256": bundle["sha"],
           "outputs": {k: ak.file_sha(v) for k, v in files.items() if k != "report.pdf"}}
    if "report.pdf" in files:
        man["outputs_not_deterministic"] = ["report.pdf"]
    if a.view != "full":
        man["view"] = bundle["view"]
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    p = profile
    print(f"built {p['audit']['id']}: {len(p['checks'])} checks "
          f"({sum(c['status'] == 'fail' for c in p['checks'])} fail), {len(p['findings'])} findings, "
          f"{len(p['evidence'])} evidence records -> {out}")
    for k, v in files.items():
        print(f"  {k:12} {v.stat().st_size:>8} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
