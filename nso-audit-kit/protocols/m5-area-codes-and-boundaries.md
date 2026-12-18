# M5 area codes and boundaries test

Goal: see whether subnational figures can be put on a map and joined to other data without
hand-matching names. An area name is ambiguous (spellings, accents, renamed or split areas); a
code is not, when the same code is in the data and in the boundary file.

## 1. Codes in the data

Take two subnational tables or API responses used in Q7. Record whether each area carries a
code and which system: official national codes (from the statistics act or the census
geography), ISO 3166-2, or P-codes (humanitarian common operational datasets). Names only is
also a result.

## 2. Boundary file

Look for the first subnational level, in this order: the office's GIS portal or geoportal (C1),
the census cartography or geography pages, the national mapping agency. Record source, format
(shapefile, GeoJSON, GeoPackage, KML, WFS or ArcGIS feature service), the date of the
boundaries, the licence, and the code field. Then note third-party copies (HDX common
operational datasets, geoBoundaries) as `third_party`: useful, but not the office's own.

## 3. Join test

```bash
python3 KIT/tools/geojoin.py --table table.csv --table-col CODE --boundary adm1.geojson --prop ADM1_PCODE
```

Use `--names` when the table has names only (case, spacing and accents folded) and say so. Keep
the two files in `snapshots/`.

## 4. Grade

```bash
python3 KIT/tools/geojoin.py --grade --codes-in-data yes --boundary-source office --join-rate 0.98
```

- pass: codes in the data, an official boundary file (office or mapping agency) with the same
  codes, and 95 percent or more of the areas join;
- fail: names only and no boundary file from any source, or no subnational data at all;
- partial: anything between, including boundaries only from a third party and joins by name.
