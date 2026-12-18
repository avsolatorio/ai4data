#!/usr/bin/env python3
"""Q7 disaggregation (kit 1.2): count the breakdown matrix and apply the status rules.

    python3 tools/disagg.py matrix.json

matrix.json, one row per indicator in the order of spec/checks.json Q7 (six indicators):
    {"indicators": [{"name": "Unemployment rate", "year": 2025,
                     "sex": "machine", "age": "pdf_only", "region": "none",
                     "urls": {"sex": "https://...", "age": "https://..."}}, ...]}

Each cell is machine (web table, CSV or Excel, API or database query), pdf_only or none.
Prints the measurement with the status. Standard library only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DIMS = ("sex", "age", "region")
CELL = ("machine", "pdf_only", "none")


def grade(matrix):
    rows = matrix.get("indicators", [])
    for r in rows:
        for d in DIMS:
            if r.get(d) not in CELL:
                raise ValueError(f"{r.get('name')}: {d} must be one of {CELL}")
    count = {d: sum(1 for r in rows if r[d] == "machine") for d in DIMS}
    any_break = sum(1 for r in rows if any(r[d] != "none" for d in DIMS))
    m = {"indicators_checked": len(rows), "by_sex_machine": count["sex"], "by_age_machine": count["age"],
         "by_region_machine": count["region"],
         "pdf_only_cells": sum(1 for r in rows for d in DIMS if r[d] == "pdf_only"),
         "none_cells": sum(1 for r in rows for d in DIMS if r[d] == "none"),
         "indicators_with_any_breakdown": any_break}
    if count["sex"] >= 5 and count["region"] >= 5 and count["age"] >= 4:
        m["status"] = "pass"
    elif any_break <= 1:
        m["status"] = "fail"
    else:
        m["status"] = "partial"
    return m


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    print(json.dumps(grade(json.loads(Path(argv[0]).read_text(encoding="utf-8"))), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
