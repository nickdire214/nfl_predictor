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

# artifact -> date of the DECISIONS row documenting its most recent rebuild
ARTIFACT_LAST_LOGGED_REBUILD = {
    "qb_passing_yards_ridge.pkl":    date(2026, 9, 22),   # row 51
    "qb_residual_pool.npy":          date(2026, 9, 22),   # row 51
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
        print(f"{name:34s}{str(mt):>12s}{str(ledger[name]):>12s}   "
              f"{'UNDOCUMENTED REBUILD' if bad else 'ok'}")
        if bad:
            stale.append(name)
    for name in unlisted:
        print(f"{name:34s}{'':>12s}{'NOT IN LEDGER':>12s}   UNLISTED ARTIFACT")
    if stale or unlisted:
        print(f"\nFAIL: {len(stale)} undocumented/missing, {len(unlisted)} unlisted. "
              f"Log the rebuild in DECISIONS.md and bump the ledger.")
        return 1
    print(f"\nOK: all {len(ledger)} artifacts match their logged rebuild date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
