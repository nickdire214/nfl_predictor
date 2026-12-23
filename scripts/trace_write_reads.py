"""Gate: every file the canonical write path reads is pinned by the manifest.

    venv\\Scripts\\python.exe scripts\\trace_write_reads.py [--season S --week N --pull-date D]

Runs the three runners for an already-pinned week -- by default the latest week
with a manifest, at that manifest's pull date -- under a unique throwaway label
(the labelled logs are deleted afterwards; it can never write a canonical log),
with every file-reading entry point wrapped: builtins.open (read modes),
pandas.read_parquet / read_csv / read_json, numpy.load, joblib.load,
pickle.load. It then ASSERTS:

  (1) every repo file the write path read is in pin_canonical_inputs.
      input_paths(), or on READ_NOT_INPUT (exact paths, each with the reason it
      is read but is not a prediction input -- today only .env) -- any other
      read FAILS, naming the file and the runner that read it; and
  (2) no file on DECLARED_NOT_READ was read. Those entries are asserted
      NEGATIVES, each with the reason it is not pinned. If one starts being
      read, its reason has become false and the check fails rather than
      letting the entry quietly become an allowance.

Exit 0 pass, 1 fail, 2 refused.

WHY (DECISIONS 2026-12-19, rows 148-149). The manifest claimed for a month to
cover "every input the write consumed" while the runners read nine files it never
pinned. The completeness of input_paths() is only as good as the last trace, so
this is the trace, made a gate.

WHEN TO RUN -- ON A TRIGGER, NOT A SCHEDULE: whenever any runner
(src/models/predict*.py), feature module (src/features/*.py) or
src/ingestion/odds.py changes. odds.py was added 2026-12-23: the write driver
imports it, and that import is exactly how .env entered the trace, so a module
the driver imports is on the write path even though it is not a runner -- the
original trigger set was wrong, not the run. Deliberately NOT named test_*.py:
it re-runs three full prediction passes, which the weekly suite has no reason
to repeat.

WHAT IT CANNOT SEE: reads that bypass the wrapped entry points (e.g. pyarrow
called directly, or C extensions opening files themselves). A grep of the
runners and feature modules on 2026-12-19 found none; a new one would need the
wrapper list extended.
"""
import argparse
import builtins
import contextlib
import importlib.util
import io
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Read on the write path but NOT a prediction input, so deliberately unpinned.
# Exact paths only, each with its reason. Found by this gate's first run
# (2026-12-19): the builtins.open wrapper caught a read the earlier scratchpad
# trace, which wrapped only pandas/numpy/joblib/pickle, could not see.
READ_NOT_INPUT = {
    ".env": "python-dotenv loads it when src.ingestion.odds is imported; the only "
            "variable any code reads is ODDS_API_KEY, used only by the fetch "
            "functions, never by a runner -- and a manifest must not hash a secret",
}

# Asserted negatives: NOT pinned because NOT read at write time. Reading one
# fails the check -- the reason below would then be false.
DECLARED_NOT_READ = {
    "data/raw/injuries.parquet":
        "enters only at matrix build (src/features/*), never at prediction time",
    "models/qb_passing_yards_ridge.pkl":
        "write-only: train.py writes it, nothing loads it (run_week refits inline)",
}


def _load_pin():
    spec = importlib.util.spec_from_file_location(
        "pin_canonical_inputs", ROOT / "scripts" / "pin_canonical_inputs.py")
    pin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pin)
    return pin


def _rel(p):
    try:
        return Path(str(p)).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError, TypeError):
        return None


def trace(season, week, pull_date, label, runner_wrap=None):
    """Run the canonical write path under `label`; return {runner: {relpath}}."""
    import joblib
    import numpy as np
    import pandas as pd

    reads = defaultdict(set)
    current = ["driver"]
    patched = []

    def record(src):
        if hasattr(src, "name") and not isinstance(src, (str, Path)):
            src = src.name
        if isinstance(src, (str, Path)):
            r = _rel(src)
            if r is not None and not r.startswith((".git/", "venv/")) \
                    and not r.endswith(".py"):
                reads[current[0]].add(r)

    def wrap(mod, name, first_kw=("path", "filepath_or_buffer", "file", "path_or_buf")):
        real = getattr(mod, name)

        def w(*a, **k):
            src = a[0] if a else next((k[x] for x in first_kw if x in k), None)
            record(src)
            return real(*a, **k)
        setattr(mod, name, w)
        patched.append((mod, name, real))

    real_open = builtins.open

    def open_w(file, mode="r", *a, **k):
        if not any(c in mode for c in "wax+"):
            record(file)
        return real_open(file, mode, *a, **k)

    builtins.open = open_w
    patched.append((builtins, "open", real_open))
    for mod, name in ((pd, "read_parquet"), (pd, "read_csv"), (pd, "read_json"),
                      (np, "load"), (joblib, "load"), (pickle, "load")):
        wrap(mod, name)

    P = ROOT / "data" / "predictions"
    stems = ("qb_pass_yards", "receiving_yards", "rushing_yards")
    outs = [P / f"{season}_w{week:02d}_{s}_{label}.parquet" for s in stems]
    try:
        from src.ingestion.odds import consensus_game_lines, lines_to_overrides
        from src.models.predict import run_week
        from src.models.predict_receiving import run_week_receiving
        from src.models.predict_rushing import run_week_rushing

        O = ROOT / "data" / "raw" / "odds"
        with contextlib.redirect_stdout(io.StringIO()):
            glines = pd.read_parquet(O / f"game_lines_{season}wk{week}_open.parquet")
            matched = pd.read_parquet(O / f"_wk{week}_matched.parquet")
            ovr = lines_to_overrides(consensus_game_lines(glines), matched, season, week)
            res = pd.read_parquet(O / f"resolved_props_{season}_w{week:02d}_{pull_date}.parquet")
        ok = res[res.method.isin(["exact", "fuzzy"])]
        lines = {
            "QB": {r.resolved_team: r.line
                   for _, r in ok[ok.market == "player_pass_yds"].iterrows()},
            "RECEIVING": {r.gsis_id: r.line
                          for _, r in ok[ok.market == "player_reception_yds"].iterrows()},
            "RUSHING": {r.gsis_id: r.line
                        for _, r in ok[ok.market == "player_rush_yds"].iterrows()},
        }
        runners = {"QB": run_week, "RECEIVING": run_week_receiving,
                   "RUSHING": run_week_rushing}
        if runner_wrap:
            runners = {k: runner_wrap(k, f) for k, f in runners.items()}
        for name, fn in runners.items():
            current[0] = name
            with contextlib.redirect_stdout(io.StringIO()):
                fn(season, week, lines=lines[name], line_overrides=ovr, label=label)
        current[0] = "driver"
    finally:
        for mod, name, real in reversed(patched):
            setattr(mod, name, real)
        for f in outs:
            if f.exists():
                f.unlink()
    return reads, outs


def check(reads, pinned_rel):
    """Return (failures, rows) for a trace against the pinned relative paths."""
    failures, rows = [], []
    by_file = defaultdict(set)
    for who, files in reads.items():
        for f in files:
            by_file[f].add(who)
    for f, who in sorted(by_file.items()):
        if f in DECLARED_NOT_READ:
            status = "DECLARED NOT READ -- BUT READ"
            failures.append(f"{f} is on DECLARED_NOT_READ ('{DECLARED_NOT_READ[f]}') "
                            f"but was read by {sorted(who)}: pin it, or correct the reason")
        elif f in pinned_rel:
            status = "pinned"
        elif f in READ_NOT_INPUT:
            status = "read, declared not an input"
        else:
            status = "NOT PINNED"
            failures.append(f"{f} read by {sorted(who)} is not in input_paths()")
        rows.append((f, status, sorted(who)))
    return failures, rows


def latest_pinned_week(pin, season):
    weeks = sorted(int(m.name.split("_w")[1][:2])
                   for m in pin.PRED.glob(f"{season}_w*_input_manifest.json"))
    if not weeks:
        return None, None
    w = weeks[-1]
    man = json.loads(pin.manifest_path(season, w).read_text(encoding="utf-8"))
    return w, man["pull_date"]


INJECTED = ("data/raw/injuries.parquet", "models/qb_passing_yards_ridge.pkl",
            "data/_feature_backups/.gitkeep")


def self_test(pin, season, week, pull):
    """Prove the gate FAILS: one real traced write with three extra reads
    injected into the QB runner -- both declared negatives (read through two
    different wrapped entry points) and one unpinned, undeclared file. The check
    must report exactly those three and nothing else."""
    import pandas as pd

    def runner_wrap(name, fn):
        if name != "QB":
            return fn

        def w(*a, **k):
            pd.read_parquet(ROOT / INJECTED[0], columns=["season"])
            with open(ROOT / INJECTED[1], "rb") as f:
                f.read(1)
            with open(ROOT / INJECTED[2], "r") as f:
                f.read()
            return fn(*a, **k)
        return w

    pinned_rel = {_rel(p) for p in pin.input_paths(season, week, pull).values()}
    reads, outs = trace(season, week, pull, f"tracegate_selftest{int(time.time())}",
                        runner_wrap=runner_wrap)
    failures, _ = check(reads, pinned_rel)
    flagged = sorted(f.split(" ")[0] for f in failures)
    ok = flagged == sorted(INJECTED)
    print("SELF-TEST: injected reads " + ", ".join(INJECTED))
    for f in failures:
        print(f"  reported: {f}")
    print(f"  throwaway logs removed: {not any(o.exists() for o in outs)}")
    print(f"SELF-TEST {'PASS' if ok else 'FAIL'}: the check reported "
          f"{'exactly the three injected reads' if ok else flagged}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--week", type=int)
    ap.add_argument("--pull-date")
    ap.add_argument("--self-test", action="store_true",
                    help="inject three bad reads and confirm the gate fails on exactly them")
    args = ap.parse_args(argv)
    pin = _load_pin()
    week, pull = args.week, args.pull_date
    if week is None:
        week, pull = latest_pinned_week(pin, args.season)
        if week is None:
            print(f"REFUSED: no pinned week for {args.season}; pass --week and --pull-date.")
            return 2
    if pull is None:
        print("REFUSED: --pull-date is required with --week.")
        return 2
    if args.self_test:
        return self_test(pin, args.season, week, pull)
    label = f"tracegate{int(time.time())}"
    pinned_rel = {_rel(p) for p in pin.input_paths(args.season, week, pull).values()}
    print(f"tracing the canonical write path for {args.season} week {week} "
          f"(pull {pull}) under throwaway label {label}")
    reads, outs = trace(args.season, week, pull, label)
    failures, rows = check(reads, pinned_rel)
    print(f"\n  {'file':<60s} {'status':<30s} read by")
    for f, status, who in rows:
        print(f"  {f:<60s} {status:<30s} {', '.join(who)}")
    print(f"\n  declared NOT read ({len(DECLARED_NOT_READ)}), confirmed not read: "
          f"{sorted(set(DECLARED_NOT_READ) - {r[0] for r in rows})}")
    print(f"  throwaway logs removed: {not any(o.exists() for o in outs)}")
    if failures:
        print("\nWRITE-PATH INPUT CHECK FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    npin = sum(1 for r in rows if r[1] == "pinned")
    print(f"\nOK: {len(rows)} files read -- {npin} pinned by input_paths(), "
          f"{len(rows) - npin} declared read-but-not-an-input -- and none of the "
          f"declared-not-read files was read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
