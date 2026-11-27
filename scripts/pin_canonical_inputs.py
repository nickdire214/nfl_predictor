"""Pin the INPUTS of a canonical prediction write, not just the outputs.

WHY THIS EXISTS (added 2026-11-18, step 121). The 2026 week-11 canonical logs
were written at 15:40-15:41 from `resolved_props_2026_w11_2026-11-18.parquet`.
At 16:24 a diagnostic re-ran the resolve driver to verify an unrelated change to
a report annotation, which REWROTE that artifact. Its pre-rewrite bytes were
never hashed, so "the content is identical" became an assertion that can never be
checked. The outputs were immutable; their input was not.

A diagnostic re-run must never be able to silently alter an input to an immutable
log. This writes a manifest beside the logs recording, for every input the write
consumed, its size, mtime and sha256 AT WRITE TIME. Run it in the same step as
the runners -- see RUNBOOK section 3.

`--verify` re-hashes and reports drift against a manifest already on disk, which
is what makes a later rewrite detectable instead of arguable.

Usage:
    python scripts/pin_canonical_inputs.py --season 2026 --week 11 --pull-date 2026-11-18
    python scripts/pin_canonical_inputs.py --season 2026 --week 11 --verify
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
ODDS = ROOT / "data" / "raw" / "odds"
FEAT = ROOT / "data" / "features"


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _stat(path):
    if not path.exists():
        return {"present": False}
    st = path.stat()
    return {
        "present": True,
        "bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc)
                             .isoformat(timespec="seconds"),
        "sha256": _sha256(path),
    }


FROZEN, ROLLING = "frozen", "rolling"

# Two classes of input, because they have opposite expectations after a write
# (added 2026-11-18, step 122).
#
#   FROZEN  -- dated pull artifacts and the override CSVs. These should NEVER
#              change after a canonical write. Drift here is an ERROR: it means
#              the input to an immutable log moved underneath it.
#   ROLLING -- the three feature matrices. Tuesday's rebuild changes them BY
#              DESIGN, so drift here is EXPECTED and is informational only.
#
# Classifying them is what keeps --verify readable. Unclassified, it would
# report three drifted entries every week from the next Tuesday onward and bury
# the one signal worth having in permanent expected noise -- the same failure as
# a zero nobody reads because it always says the same thing. "Run it before the
# ingest" would work and will be forgotten by week 14; the classification
# survives being forgotten.
def input_class(name):
    """Frozen or rolling, from the filename alone. Deliberately derivable rather
    than only stored, so manifests written before step 122 (week 11) still
    classify correctly instead of falling back to 'everything is an error'."""
    return ROLLING if name.endswith("_matrix.parquet") else FROZEN


def input_paths(season, week, pull_date):
    """Everything a canonical write consumes. Missing entries are recorded as
    absent rather than skipped, so a manifest is never silently partial."""
    w = f"{week:02d}"
    paths = {
        # the prop lines the runners pass as lines=
        f"resolved_props_{season}_w{w}_{pull_date}.parquet":
            ODDS / f"resolved_props_{season}_w{w}_{pull_date}.parquet",
        f"consensus_props_{season}_w{w}_{pull_date}.parquet":
            ODDS / f"consensus_props_{season}_w{w}_{pull_date}.parquet",
        # the game lines behind line_overrides
        f"game_lines_{season}wk{week}_open.parquet":
            ODDS / f"game_lines_{season}wk{week}_open.parquet",
        f"_wk{week}_matched.parquet": ODDS / f"_wk{week}_matched.parquet",
        # starter resolution
        "starters_override.csv": PRED / "starters_override.csv",
        "roster_override.csv": PRED / "roster_override.csv",
        # the feature spines
        "qb_matrix.parquet": FEAT / "qb_matrix.parquet",
        "receiving_matrix.parquet": FEAT / "receiving_matrix.parquet",
        "rushing_matrix.parquet": FEAT / "rushing_matrix.parquet",
    }
    return paths


def output_paths(season, week):
    w = f"{week:02d}"
    return {f"{season}_w{w}_{stem}.parquet": PRED / f"{season}_w{w}_{stem}.parquet"
            for stem in ("qb_pass_yards", "receiving_yards", "rushing_yards")}


def manifest_path(season, week):
    return PRED / f"{season}_w{week:02d}_input_manifest.json"


def pin(season, week, pull_date, force=False):
    mp = manifest_path(season, week)
    if mp.exists() and not force:
        print(f"REFUSED: {mp.name} already exists. Manifests are immutable like the")
        print("  logs they describe -- a second pin would overwrite the record of")
        print("  what the write actually consumed. Use --verify to compare, or")
        print("  --force only with a DECISIONS entry.")
        return None
    man = {
        "season": season, "week": week, "pull_date": pull_date,
        "pinned_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_version": 2,
        "inputs": {k: dict(_stat(v), **{"class": input_class(k)})
                   for k, v in input_paths(season, week, pull_date).items()},
        "outputs": {k: dict(_stat(v), **{"class": FROZEN})
                    for k, v in output_paths(season, week).items()},
    }
    mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    ni = sum(1 for v in man["inputs"].values() if v["present"])
    no = sum(1 for v in man["outputs"].values() if v["present"])
    absent = [k for k, v in man["inputs"].items() if not v["present"]]
    nfro = sum(1 for k, v in man["inputs"].items()
               if v["present"] and v["class"] == FROZEN)
    print(f"pinned {season} week {week}: {ni} input(s) "
          f"({nfro} frozen, {ni - nfro} rolling), {no} output(s) -> {mp.name}")
    if absent:
        print(f"  recorded as ABSENT: {absent}")
    for k, v in man["inputs"].items():
        if v["present"]:
            print(f"    in  [{v['class'][:4]}] {k:46s} {v['bytes']:>9d}  "
                  f"{v['sha256'][:16]}  {v['mtime_utc']}")
    for k, v in man["outputs"].items():
        if v["present"]:
            print(f"    out {k:52s} {v['bytes']:>9d}  {v['sha256'][:16]}  {v['mtime_utc']}")
    return man


def verify(season, week):
    mp = manifest_path(season, week)
    if not mp.exists():
        print(f"No manifest for {season} week {week} ({mp.name}).")
        print("  Weeks written before step 121 have no pinned inputs -- that gap is")
        print("  expected and is recorded in DECISIONS.")
        return 1
    man = json.loads(mp.read_text(encoding="utf-8"))
    pull = man["pull_date"]
    ver = man.get("manifest_version", 1)
    frozen_drift, rolling_drift, rewritten = [], [], []
    print(f"verifying {season} week {week} against {mp.name} "
          f"(pinned {man['pinned_at_utc']}, manifest v{ver})")
    if ver < 2:
        print("  manifest predates step 122 and carries no class tags; classifying "
              "by name instead")
    for kind, paths in (("input", input_paths(season, week, pull)),
                        ("output", output_paths(season, week))):
        for k, path in paths.items():
            was = man[f"{kind}s"].get(k)
            if was is None:
                continue
            cls = was.get("class") or (FROZEN if kind == "output" else input_class(k))
            now = _stat(path)
            if not was["present"] and not now["present"]:
                continue
            bucket = frozen_drift if cls == FROZEN else rolling_drift
            if was["present"] != now["present"]:
                bucket.append((kind, cls, k, f"PRESENCE CHANGED "
                                            f"{was['present']} -> {now['present']}"))
                continue
            if was["sha256"] != now["sha256"]:
                bucket.append((kind, cls, k,
                               f"CONTENT CHANGED  pinned {was['sha256'][:16]} "
                               f"{was['bytes']}B @ {was['mtime_utc']}  ->  now "
                               f"{now['sha256'][:16]} {now['bytes']}B @ "
                               f"{now['mtime_utc']}"))
            elif was["mtime_utc"] != now["mtime_utc"]:
                rewritten.append((kind, cls, k,
                                  f"rewritten, SAME CONTENT "
                                  f"({was['mtime_utc']} -> {now['mtime_utc']})"))

    if frozen_drift:
        print("\n  FROZEN DRIFT -- this is an ERROR. An input to an immutable log moved.")
        for kind, cls, k, msg in frozen_drift:
            print(f"    {kind:6s} {k:46s} {msg}")
    if rolling_drift:
        print("\n  rolling drift -- INFORMATIONAL. Tuesday's rebuild changes these "
              "by design.")
        for kind, cls, k, msg in rolling_drift:
            print(f"    {kind:6s} {k:46s} {msg}")
    if rewritten:
        print("\n  rewritten but content-identical:")
        for kind, cls, k, msg in rewritten:
            print(f"    {kind:6s} [{cls[:4]}] {k:46s} {msg}")

    print(f"\n  frozen drift      : {len(frozen_drift)}   <- the only count that "
          f"sets the exit code")
    print(f"  rolling drift     : {len(rolling_drift)}   (expected after any rebuild)")
    print(f"  rewritten, same   : {len(rewritten)}")
    return 1 if frozen_drift else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--pull-date", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(verify(a.season, a.week))
    if not a.pull_date:
        ap.error("--pull-date is required when pinning")
    raise SystemExit(0 if pin(a.season, a.week, a.pull_date, a.force) else 1)


if __name__ == "__main__":
    main()
