#!/usr/bin/env python3
"""Recompute the numbers that follow from the checks, so nobody types them by hand.

    python3 tools/derive.py results/GHA/GHA-20270110/profile.json            # write in place
    python3 tools/derive.py profile.json --check                         # report only

Fills: dimension_summaries[].counts (and adds a TODO summary for a missing dimension),
coverage.portals_found, checks_run, checks_could_not_check, external_sources_pulled,
and external_scores[].stale (score year more than two years before the audit year).
Headlines, confidence and pages_fetched stay as written.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--check", action="store_true", help="only report what would change")
    a = ap.parse_args(argv)
    p = ak.Profile.load(a.profile)
    before = copy.deepcopy(p.data)
    ak.recount(p.data)
    changed = json.dumps(before, sort_keys=True) != json.dumps(p.data, sort_keys=True)
    if a.check:
        print("derived values would change" if changed else "derived values are up to date")
        return 1 if changed else 0
    if changed:
        p.save()
        print("updated derived values")
    else:
        print("derived values are up to date; file not touched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
