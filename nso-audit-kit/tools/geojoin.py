#!/usr/bin/env python3
"""M5 area codes and boundaries (kit 1.2): join test between a table and a boundary file.

    python3 tools/geojoin.py --table t.csv --table-col ADM1_CODE --boundary b.geojson --prop ADM1_PCODE [--names]
    python3 tools/geojoin.py --grade --codes-in-data yes|no --boundary-source office|mapping_agency|third_party|none \
            [--join-rate 0.97] [--names-only]

The join test reports the share of the table's distinct areas found in the boundary file. With
--names, both sides are compared after case, spacing and accents are folded (names only is
weaker evidence and caps the status at partial). The table can be CSV or a text file with one
code per line; the boundary file is GeoJSON (a shapefile has to be converted first, for example
with ogr2ogr where it is installed). Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

OFFICIAL = ("office", "mapping_agency")


def norm(v, names=False):
    s = str(v).strip()
    if names:
        s = unicodedata.normalize("NFD", s)
        s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
        s = re.sub(r"[\s\-_'.]+", " ", s).strip().casefold()
    return s


def join_rate(table_values, boundary_values, names=False):
    a = {norm(v, names) for v in table_values if str(v).strip()}
    b = {norm(v, names) for v in boundary_values if str(v).strip()}
    if not a:
        return {"table_areas": 0, "matched": 0, "join_match_rate": 0.0, "unmatched": []}
    hit = a & b
    return {"table_areas": len(a), "boundary_areas": len(b), "matched": len(hit),
            "join_match_rate": round(len(hit) / len(a), 3), "unmatched": sorted(a - b)[:20]}


def grade(codes_in_data, boundary_source, rate=None, names_only=False):
    if boundary_source == "none" and not codes_in_data:
        return "fail"
    if (codes_in_data and boundary_source in OFFICIAL and rate is not None and rate >= 0.95 and not names_only):
        return "pass"
    return "partial"


def _table(path, col):
    p = Path(path)
    if p.suffix.lower() in (".csv", ".tsv"):
        with p.open(encoding="utf-8-sig", newline="") as f:
            return [r[col] for r in csv.DictReader(f, delimiter="\t" if p.suffix.lower() == ".tsv" else ",")]
    return p.read_text(encoding="utf-8").splitlines()


def _boundary(path, prop):
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    return [f.get("properties", {}).get(prop, "") for f in g.get("features", [])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table")
    ap.add_argument("--table-col")
    ap.add_argument("--boundary")
    ap.add_argument("--prop")
    ap.add_argument("--names", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--codes-in-data")
    ap.add_argument("--boundary-source", choices=("office", "mapping_agency", "third_party", "none"))
    ap.add_argument("--join-rate", type=float)
    ap.add_argument("--names-only", action="store_true")
    a = ap.parse_args(argv)
    if a.grade:
        yes = str(a.codes_in_data).lower() in ("yes", "y", "true", "1")
        print(json.dumps({"area_codes_in_data": yes, "boundary_source": a.boundary_source,
                          "join_match_rate": a.join_rate, "status": grade(yes, a.boundary_source, a.join_rate, a.names_only)}))
        return 0
    if not (a.table and a.boundary and a.prop):
        ap.error("give --table, --boundary and --prop (and --table-col for CSV), or --grade")
    print(json.dumps(join_rate(_table(a.table, a.table_col), _boundary(a.boundary, a.prop), a.names), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
