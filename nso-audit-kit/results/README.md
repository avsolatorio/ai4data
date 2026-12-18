# results

Your country audits go here. Everything in this folder except this README is ignored by git,
so audits stay on your machine and never go into the repository.

## Layout

One folder per country, one folder per run inside it:

```
results/
  GHA/
    runs.md                  one line per run: id, kit version, start date, operator or agent
    GHA-20270110/            first run, named ISO3-YYYYMMDD after its start date (UTC)
      profile.json
      run-log.md
      snapshots/
      build/                 index.html, static.html, bundle.json from tools/build.py
    GHA-20270110-b/          a second run on the same day (--suffix b)
    GHA-20270614/            a later run
```

`tools/new_audit.py` creates the run folder and adds its line to `runs.md`. It never writes
over an earlier run, so each run stays as it was when it finished.

## Versions

- Each profile records the kit version it was made with (`audit.kit_version`). Older profiles
  stay valid under newer kits and rebuild the same way; they simply lack checks added later.
- To see what changed for a country between two runs, compare them:

```
python3 tools/compare.py results/GHA/GHA-20270110/profile.json results/GHA/GHA-20270614/profile.json --markdown
```

- `tools/selftest.py` checks that every profile in `results/*/*/` still validates.

## Sharing

Audit pages and profiles are private until staff decide. To keep or share them, copy the run
folder somewhere access-controlled; do not commit it.
