#!/usr/bin/env python3
"""Pull the external scores that do not depend on judgement, with fallbacks, as evidence records.

    python3 tools/fetch_external.py spi --iso3 ZAF --peers EGY,KEN,MAR,NGA,GHA,BWA
    python3 tools/fetch_external.py spi --iso3 GHA --peers ZAF,KEN,NGA --merge results/GHA/GHA-20270110/profile.json
    python3 tools/fetch_external.py sdg --iso3 RWA --m49 646 --merge results/RWA/RWA-20270201/profile.json
    python3 tools/fetch_external.py spi --iso3 SGP --csv local/SPI_index.csv     # offline copy

spi   Statistical Performance Indicators: overall score, five pillars, history 2016 on, peers.
      Route 1 World Bank API (IQ.SPI.OVRL and IQ.SPI.PIL1..5). Route 2 the SPI GitHub CSV
      (worldbank/SPI, 03_output_data/SPI_index.csv). Each route is tried in order; the first
      that answers wins and the others are recorded as tried. Route 3 (the WDI copy in the
      NADA training catalog) is a connector, so the agent runs it by hand: see
      skills/nso-audit-external-evidence/SKILL.md.
sdg   SDG 17.18.3 (national statistical plan fully funded and under implementation) from the
      UN SDG API. Needs the country's M49 code.

ODIN, the IMF bulletin board and Oxford Insights have no machine route that worked from the
sandbox in Dec 2026; the skill says how to read them in a browser and how to record them.

Output: a JSON summary on stdout. With --merge it adds evidence records and an
external_scores entry (replacing any entry for the same source and indicator) to the profile.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auditkit as ak  # noqa: E402
from probe import ctx, UA  # noqa: E402

WB = "https://api.worldbank.org/v2/country/{codes}/indicator/{ind}?format=json&per_page=2000&date=2016:2035"
GH_CSV = "https://raw.githubusercontent.com/worldbank/SPI/master/03_output_data/SPI_index.csv"
SDG = "https://unstats.un.org/sdgs/UNSDGAPIV5/v1/sdg/Series/Data?seriesCode=SG_STT_NSDSFND&areaCode={m49}&pageSize=200"
PILLARS = {"PIL1": "Data use", "PIL2": "Data services", "PIL3": "Data products", "PIL4": "Data sources", "PIL5": "Data infrastructure"}


def get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json, text/csv, */*"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx()) as r:
        return r.read().decode("utf-8-sig", "replace")


def r1(x):
    return None if x in (None, "", "NA") else round(float(x), 1)


def spi_from_api(codes):
    out = {}
    for ind in ["IQ.SPI.OVRL"] + [f"IQ.SPI.{p}" for p in PILLARS]:
        d = json.loads(get(WB.format(codes=";".join(codes), ind=ind)))
        if not isinstance(d, list) or len(d) < 2 or not d[1]:
            raise RuntimeError(f"no data for {ind}")
        key = "SPI.INDEX" if ind == "IQ.SPI.OVRL" else "SPI.INDEX." + ind.split(".")[-1]
        for row in d[1]:
            if row.get("value") is not None:
                out.setdefault(row["countryiso3code"], {}).setdefault(int(row["date"]), {})[key] = r1(row["value"])
                out[row["countryiso3code"]]["_name"] = row["country"]["value"]
    return out


def spi_from_csv(text):
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        iso = row.get("iso3c")
        if not iso or not row.get("date"):
            continue
        vals = {k: r1(row.get(k)) for k in ["SPI.INDEX"] + [f"SPI.INDEX.{p}" for p in PILLARS]}
        if vals["SPI.INDEX"] is None:
            continue
        out.setdefault(iso, {})[int(float(row["date"]))] = vals
        out[iso]["_name"] = row.get("country") or iso
    return out


def spi(iso3, peers, csv_path=None):
    codes = [iso3] + peers
    tried = []
    data = None
    if csv_path:
        data = spi_from_csv(Path(csv_path).read_text(encoding="utf-8-sig"))
        route = {"route": f"local copy of SPI_index.csv ({csv_path})", "url": GH_CSV, "retrieved_via": "bulk_file", "provenance": "primary"}
    else:
        for name, fn, url, via in (("World Bank API", lambda: spi_from_api(codes), WB.format(codes=";".join(codes), ind="IQ.SPI.OVRL"), "api"),
                                   ("SPI GitHub CSV", lambda: spi_from_csv(get(GH_CSV, 90)), GH_CSV, "bulk_file")):
            try:
                data = fn()
                route = {"route": name, "url": url, "retrieved_via": via, "provenance": "primary"}
                break
            except Exception as e:
                tried.append({"route": name, "url": url, "result": f"{type(e).__name__}: {str(e)[:120]}"})
    if not data:
        return {"ok": False, "tried": tried}
    me = data.get(iso3)
    if not me:
        return {"ok": False, "tried": tried, "error": f"{iso3} not in SPI data"}
    years = sorted(y for y in me if y != "_name")
    latest = years[-1]
    peer_vals = []
    for p in peers:
        pv = data.get(p, {})
        if latest in pv and pv[latest]["SPI.INDEX"] is not None:
            peer_vals.append({"iso3": p, "name": pv["_name"], "value": pv[latest]["SPI.INDEX"]})
    peer_vals.sort(key=lambda x: -x["value"])
    return {"ok": True, "route": route, "tried": tried, "iso3": iso3, "name": me["_name"], "year": latest,
            "overall": me[latest]["SPI.INDEX"],
            "pillars": {PILLARS[k.split(".")[-1]]: v for k, v in me[latest].items() if k != "SPI.INDEX"},
            "history": [{"year": y, "value": me[y]["SPI.INDEX"]} for y in years],
            "peers": peer_vals, "peer_year": latest}


def sdg(m49):
    url = SDG.format(m49=m49)
    try:
        d = json.loads(get(url))
    except Exception as e:
        return {"ok": False, "tried": [{"route": "UN SDG API", "url": url, "result": f"{type(e).__name__}: {str(e)[:120]}"}]}
    rows = sorted(d.get("data", []), key=lambda r: r.get("timePeriodStart") or 0)
    if not rows:
        return {"ok": False, "tried": [{"route": "UN SDG API", "url": url, "result": "no rows"}]}
    last = rows[-1]
    return {"ok": True, "route": {"route": "UN SDG API", "url": url, "retrieved_via": "api", "provenance": "primary"},
            "year": int(last["timePeriodStart"]), "value": last.get("value"),
            "history": [{"year": int(r["timePeriodStart"]), "value": r.get("value")} for r in rows]}


def merge_spi(res, path):
    p = ak.Profile.load(path)
    ids = [p.add_evidence("measurement", "SPI route tried", t["url"], "manual", measurement={"result": t["result"]},
                          note=f"tools/fetch_external.py: {t['route']} failed") for t in res.get("tried", [])]
    if not res["ok"]:
        p.data["external_scores"] = [s for s in p.data["external_scores"] if not (s["source"] == "spi")]
        p.add_score("spi", "SPI overall score", None, "score 0-100", None, "not_retrieved", ids,
                    note="Machine routes failed; try the NADA training catalog copy (IQ.SPI.OVRL) next.")
        p.save()
        return ids
    rt = res["route"]
    ids.append(p.add_evidence("api_response" if rt["retrieved_via"] == "api" else "measurement",
                              f"SPI scores {res['history'][0]['year']}-{res['year']}, {res['name']} and peers",
                              rt["url"], rt["retrieved_via"],
                              measurement={res["iso3"]: {str(h["year"]): h["value"] for h in res["history"]},
                                           "pillars_" + str(res["year"]): res["pillars"],
                                           f"peers_{res['peer_year']}": {x["iso3"]: x["value"] for x in res["peers"]}},
                              note=f"tools/fetch_external.py via {rt['route']}"))
    p.data["external_scores"] = [s for s in p.data["external_scores"] if not (s["source"] == "spi" and s["indicator"] == "SPI overall score")]
    p.add_score("spi", "SPI overall score", res["overall"], "score 0-100", res["year"], rt["provenance"], ids,
                note=f"Read from the {rt['route']}. Pillars {res['year']}: " +
                     ", ".join(f"{k} {v}" for k, v in res["pillars"].items() if v is not None) + ".",
                history=res["history"], peers=[{"name": x["name"], "value": x["value"]} for x in res["peers"]])
    ak.recount(p.data)
    p.save()
    return ids


def merge_sdg(res, path):
    p = ak.Profile.load(path)
    if not res["ok"]:
        t = res["tried"][0]
        ids = [p.add_evidence("measurement", "UN SDG API, SG_STT_NSDSFND", t["url"], "manual", measurement={"result": t["result"]},
                              note="tools/fetch_external.py")]
        p.data["external_scores"] = [s for s in p.data["external_scores"] if s["source"] != "paris21"]
        p.add_score("paris21", "SDG 17.18.3 statistical plan funded", None, "yes/no", None, "not_retrieved", ids,
                    note="UN SDG API did not answer; try the PARIS21 NSDS status page.")
    else:
        rt = res["route"]
        ids = [p.add_evidence("api_response", "SDG 17.18.3, series SG_STT_NSDSFND", rt["url"], "api",
                              measurement={str(h["year"]): h["value"] for h in res["history"]}, note="tools/fetch_external.py")]
        p.data["external_scores"] = [s for s in p.data["external_scores"] if s["source"] != "paris21"]
        p.add_score("paris21", "SDG 17.18.3 statistical plan funded", res["value"], "yes/no", res["year"], "primary", ids,
                    note="UN SDG global database; PARIS21 is the custodian.")
    ak.recount(p.data)
    p.save()
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["spi", "sdg"])
    ap.add_argument("--iso3", required=True)
    ap.add_argument("--peers", default="", help="comma-separated ISO3 codes")
    ap.add_argument("--m49", help="UN M49 numeric code (sdg)")
    ap.add_argument("--csv", help="use a local copy of SPI_index.csv instead of the network")
    ap.add_argument("--merge", help="add evidence and the score to this profile")
    a = ap.parse_args(argv)
    if a.what == "spi":
        res = spi(a.iso3.upper(), [x.strip().upper() for x in a.peers.split(",") if x.strip()], a.csv)
        if a.merge:
            res["evidence_ids"] = merge_spi(res, a.merge)
    else:
        if not a.m49:
            ap.error("sdg needs --m49")
        res = sdg(a.m49)
        if a.merge:
            res["evidence_ids"] = merge_sdg(res, a.merge)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
