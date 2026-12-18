#!/usr/bin/env python3
"""Start a new audit: a draft profile with every check (41 in kit 1.2) set to not_run, plus a run log.

    python3 tools/new_audit.py --iso3 GHA --name "Ghana Statistical Service" --short GSS \
        --country Ghana --url https://statsghana.gov.gh --region "Sub-Saharan Africa" \
        --peers KEN,NGA,RWA,SEN --date 2027-01-10 --agent "claude-agent" [--suffix b] [--out results]

Creates results/<ISO3>/<ISO3-YYYYMMDD>/ with profile.json, run-log.md and snapshots/, and adds
a line to results/<ISO3>/runs.md. Every run of a country gets its own dated folder, so earlier
runs stay as they were. Use --suffix for a second run on the same day (GHA-20270110-b).
Refuses to overwrite an existing run. results/ is ignored by git: audits never go in the repository.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402

LOG = """# Run log: {aid}

Office: {name} ({iso3}) · main site {url}
Kit version {kit} · started {date} · operator or agent: {agent}

Write one line per stage as you go. This log is how a reviewer, or a second run,
sees what was tried. Keep URLs, never sign-in links, tokens or codes.

## Stage 1 Scope
-

## Stage 2 Checks
-

## Stage 3 External evidence
-

## Stage 4 Findings
-

## Stage 5 Build and QA
-

## Blocked routes and fallbacks used
| What | Route tried | Result | Fallback |
| --- | --- | --- | --- |
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso3", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--short")
    ap.add_argument("--country", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--region")
    ap.add_argument("--m49", help="UN M49 code, for SDG 17.18.3 (for example 710)")
    ap.add_argument("--languages", default="en")
    ap.add_argument("--peers", default="", help="comma-separated ISO3 codes, 4 to 6 regional or income peers")
    ap.add_argument("--date", help="audit date YYYY-MM-DD (default today)")
    ap.add_argument("--agent", default="agent", help="who runs it, for example the model or a staff name")
    ap.add_argument("--suffix", help="lower-case letters or digits for a second run on the same day, for example b")
    ap.add_argument("--out", default=str(ak.KIT / "results"), help="results folder (default KIT/results)")
    a = ap.parse_args(argv)
    if a.suffix is not None and not re.fullmatch(r"[0-9a-z]+", a.suffix):
        print("--suffix takes lower-case letters or digits only, for example b")
        return 2
    prof = ak.skeleton(a.iso3, a.name, a.country, a.url, date=a.date, short_name=a.short, region=a.region,
                       languages=[x.strip() for x in a.languages.split(",") if x.strip()],
                       peers=[x.strip() for x in a.peers.split(",") if x.strip()], agent=a.agent, m49=a.m49)
    if a.suffix:
        prof["audit"]["id"] += f"-{a.suffix}"
    aid = prof["audit"]["id"]
    iso3 = a.iso3.upper()
    folder = Path(a.out) / iso3 / aid
    if folder.exists():
        print(f"{folder} already exists; start another run with --suffix (for example b) or edit that audit.")
        return 1
    (folder / "snapshots").mkdir(parents=True)
    p = ak.Profile(prof, str(folder / "profile.json"))
    p.save()
    (folder / "run-log.md").write_text(LOG.format(aid=aid, name=a.name, iso3=a.iso3.upper(), url=a.url, kit=ak.KIT_VERSION,
                                                  date=prof["audit"]["started_at"][:10], agent=a.agent), encoding="utf-8")
    runs = Path(a.out) / iso3 / "runs.md"
    if not runs.exists():
        runs.write_text(f"# Runs for {a.name} ({iso3})\n\nOne line per run, oldest first. Compare two runs with "
                        f"`tools/compare.py`.\n\n| Run | Kit version | Started | Operator or agent |\n"
                        f"| --- | --- | --- | --- |\n", encoding="utf-8")
    with runs.open("a", encoding="utf-8") as fh:
        fh.write(f"| {aid} | {ak.KIT_VERSION} | {prof['audit']['started_at'][:10]} | {a.agent} |\n")
    print(f"created {folder}/profile.json ({len(prof['checks'])} checks not run), run-log.md and snapshots/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
