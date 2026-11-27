"""Fail if any models/ artifact was rebuilt without a DECISIONS row (step 109).

The RUNBOOK rule is "rebuild artifacts only on a deliberate decision (and log
it)". That rule was skipped on 2026-09-07: four artifacts were rebuilt during the
pre-season reingestion with no DECISIONS row, which left the 2025 Ridge-q50
reference values describing a pipeline that no longer existed (step 108).

The ledger below is the machine-readable half of the record. When you rebuild an
artifact AND log it in DECISIONS.md, bump its date here in the same commit. If a
file is newer than its ledger date, this exits 1 -- either the rebuild was never
logged, or the ledger was not updated.

Run with the venv's python:
    venv\\Scripts\\python.exe scripts\\check_artifact_staleness.py
"""

import sys
from datetime import date
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# WRITE-ONLY ARTIFACTS (annotated 2026-11-26, step 133). One entry below is
# checked but LOADED BY NOTHING, so "all 6 artifacts ok" is five live checks and
# one vacuous one. The entry stays -- its mtime is still the record of when
# train.py last ran -- but the line must not be read as a guarantee about
# something the model consumes. Same shape as staleness_rows covering two of
# three markets while reading as a whole-board check.
WRITE_ONLY = {
    # written by src/models/train.py:101; read by nothing but this ledger.
    # src/models/predict.py refits the QB point model INLINE on every run and
    # loads only qb_residual_pool.npy, so this .pkl is never consumed.
    "qb_passing_yards_ridge.pkl",
}

# artifact -> date of the DECISIONS row documenting its most recent rebuild
ARTIFACT_LAST_LOGGED_REBUILD = {
    "qb_passing_yards_ridge.pkl":    date(2026, 9, 22),   # row 51  [WRITE-ONLY]
    "qb_residual_pool.npy":          date(2026, 9, 22),   # row 51  (loaded: intervals/prob_over)
    "receiving_yards_ridge.pkl":     date(2026, 9, 7),    # row 59 (step 109, retroactive)
    "receiving_sigma_table.parquet": date(2026, 9, 7),    # row 59 (step 109, retroactive)
    "receiving_z_pool.npy":          date(2026, 9, 7),    # row 59 (step 109, retroactive)
    "rushing_quantile_models.pkl":   date(2026, 9, 7),    # rows 58-59 (steps 108-109)
}


def main(models_dir=MODELS_DIR, ledger=ARTIFACT_LAST_LOGGED_REBUILD):
    on_disk = {p.name for p in models_dir.iterdir() if p.is_file() and p.name != ".gitkeep"}
    stale, unlisted = [], sorted(on_disk - set(ledger))
    print(f"{'artifact':34s}{'mtime':>12s}{'logged':>12s}   verdict")
    for name in sorted(ledger):
        p = models_dir / name
        if not p.exists():
            print(f"{name:34s}{'MISSING':>12s}{str(ledger[name]):>12s}   MISSING")
            stale.append(name)
            continue
        mt = date.fromtimestamp(p.stat().st_mtime)
        bad = mt > ledger[name]
        tag = "  [write-only]" if name in WRITE_ONLY else ""
        print(f"{name:34s}{str(mt):>12s}{str(ledger[name]):>12s}   "
              f"{'UNDOCUMENTED REBUILD' if bad else 'ok'}{tag}")
        if bad:
            stale.append(name)
    for name in unlisted:
        print(f"{name:34s}{'':>12s}{'NOT IN LEDGER':>12s}   UNLISTED ARTIFACT")
    if stale or unlisted:
        print(f"\nFAIL: {len(stale)} undocumented/missing, {len(unlisted)} unlisted. "
              f"Log the rebuild in DECISIONS.md and bump the ledger.")
        return 1
    print(f"\nOK: all {len(ledger)} artifacts match their logged rebuild date.")
    wo = sorted(WRITE_ONLY & set(ledger))
    if wo:
        print(f"     NOTE: {len(ledger) - len(wo)} of {len(ledger)} are LIVE checks. "
              f"{', '.join(wo)} {'is' if len(wo) == 1 else 'are'} WRITE-ONLY:")
        print("     checked, but loaded by nothing, so that line records when its "
              "builder last ran")
        print("     and is NOT a guarantee about anything the model consumes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
