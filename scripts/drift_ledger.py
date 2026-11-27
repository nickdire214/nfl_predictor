"""Quantify matrix drift from a refresh, and keep a cumulative ledger. READ-ONLY.

Added 2026-11-04 (step 113) to replace "confirm it was additive" with a
mechanical measurement. diff_snapshot.py answers "did anything drift"; this
answers "how much, in what, and what does it do to the rolling features that
are actually model inputs".

Two modes:

  --date YYYY-MM-DD      measure one refresh: the named snapshot (pre-refresh)
                         against the live matrices (post-refresh). This is the
                         Tuesday call, run straight after diff_snapshot.py.

  --ledger               reconstruct the whole series. Consecutive full
                         snapshots bracket exactly one grading-run rebuild --
                         snapshot[i] is the pre-refresh state of run i and
                         snapshot[i+1] is taken before run i+1's ingest, by
                         which point the only matrix change is run i's own
                         rebuild. So diffing adjacent snapshots recovers each
                         run's drift without trusting any narrative.

For every drifted raw column it reports rows affected, mean and max absolute
change, whether the column is a FEATURE_COLS parent (i.e. whether its
_l3/_l8/_std derivatives are model inputs), and the implied forward effect on
an 8-game window, which is the per-row change divided by the window length.

Run with the venv's python:
    venv\\Scripts\\python.exe scripts\\drift_ledger.py --date YYYY-MM-DD
    venv\\Scripts\\python.exe scripts\\drift_ledger.py --ledger
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train import FEATURE_COLS as QB_FEATURES
from src.models.train_receiving import FEATURE_COLS as RECV_FEATURES
from src.models.train_rushing import FEATURE_COLS as RUSH_FEATURES

BACKUPS = PROJECT_ROOT / "data" / "_feature_backups"
FEATURES = PROJECT_ROOT / "data" / "features"
ATOL = 1e-9
WINDOW = 8          # the _l8 window length, for the forward-effect estimate

MATRICES = {
    "qb_matrix": (["season", "week", "team"], QB_FEATURES,
                  ["passing_yards", "attempts", "completions"]),
    "receiving_matrix": (["season", "week", "team", "gsis_id"], RECV_FEATURES,
                         ["receiving_yards", "targets", "target_share"]),
    "rushing_matrix": (["season", "week", "team", "gsis_id"], RUSH_FEATURES,
                       ["rushing_yards", "carries", "carry_share"]),
}


def _is_feature_parent(col, features):
    """True if col's rolling derivatives are model inputs."""
    return any(f.startswith(col + s) for s in ("_l3", "_l8", "_std") for f in features)


def drift_for(old_df, new_df, key, features):
    """Every column that drifted on shared rows, with magnitudes."""
    m = old_df.merge(new_df, on=key, suffixes=("_o", "_n"))
    out = []
    for c in old_df.columns:
        if c in key or f"{c}_o" not in m.columns:
            continue
        a, b = m[f"{c}_o"], m[f"{c}_n"]
        try:
            bad = ~np.isclose(a, b, rtol=0, atol=ATOL, equal_nan=True)
            delta = (b - a)[bad].abs()
        except TypeError:                      # non-numeric: exact compare
            bad = (a != b) & ~(a.isna() & b.isna())
            delta = pd.Series(dtype=float)
        n = int(bad.sum())
        if not n:
            continue
        out.append({
            "column": c, "rows": n,
            "mean_abs_change": float(delta.mean()) if len(delta) else np.nan,
            "max_abs_change": float(delta.max()) if len(delta) else np.nan,
            "feature_parent": _is_feature_parent(c, features),
            "l8_effect": (float(delta.mean()) / WINDOW) if len(delta) else np.nan,
        })
    return pd.DataFrame(out), len(m)


def measure(old_dir, new_dir, label, verbose=True):
    """One refresh. Returns a per-matrix summary row list."""
    summary = []
    if verbose:
        print(f"\n{'=' * 100}\nDRIFT MEASUREMENT — {label}\n{'=' * 100}")
    for name, (key, features, graded) in MATRICES.items():
        op, npth = old_dir / f"{name}.parquet", new_dir / f"{name}.parquet"
        if not op.exists() or not npth.exists():
            continue
        o, n = pd.read_parquet(op), pd.read_parquet(npth)
        d, shared = drift_for(o, n, key, features)
        # graded/actual columns must be clean for grading to be safe
        gm = o[key + graded].merge(n[key + graded], on=key, suffixes=("_o", "_n"))
        gbad = sum(int((~np.isclose(gm[f"{c}_o"], gm[f"{c}_n"], rtol=0, atol=ATOL,
                                    equal_nan=True)).sum()) for c in graded)
        # rolling columns must be clean: drift must not reach past weeks
        roll = [c for c in o.columns if c.endswith(("_l3", "_l8", "_std"))]
        rbad = 0
        for c in roll:
            try:
                rbad += int((~np.isclose(o.merge(n, on=key, suffixes=("_o", "_n"))[f"{c}_o"],
                                         o.merge(n, on=key, suffixes=("_o", "_n"))[f"{c}_n"],
                                         rtol=0, atol=ATOL, equal_nan=True)).sum())
            except (TypeError, KeyError):
                pass
        summary.append({"matrix": name, "rows_before": len(o), "rows_after": len(n),
                        "added": len(n) - len(o), "shared": shared,
                        "drifted_cols": len(d), "drifted_rows": int(d.rows.sum()) if len(d) else 0,
                        "graded_col_drift": gbad, "rolling_col_drift": rbad,
                        "feature_parents": int(d.feature_parent.sum()) if len(d) else 0})
        if verbose:
            print(f"\n  {name}: {len(o):,} -> {len(n):,} (+{len(n)-len(o):,}), "
                  f"shared {shared:,}")
            if len(d):
                print(d.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
            else:
                print("    no drift")
            print(f"    graded/actual columns drifted : {gbad}  "
                  f"({'SAFE to grade' if gbad == 0 else 'NOT SAFE — stop'})")
            print(f"    rolling (_l3/_l8/_std) drifted: {rbad} across {len(roll)} columns  "
                  f"({'drift does not reach past weeks' if rbad == 0 else 'PAST WEEKS AFFECTED'})")
    return summary


def ledger():
    """Reconstruct the whole series from adjacent full snapshots."""
    snaps = sorted(p for p in BACKUPS.iterdir()
                   if p.is_dir() and (p / "features" / "qb_matrix.parquet").exists())
    print(f"{'=' * 100}\nCUMULATIVE DRIFT LEDGER — {len(snaps)} full snapshots\n{'=' * 100}")
    print("Each row is one rebuild, bracketed by the snapshot before it and the\n"
          "snapshot taken before the next run's ingest.\n")
    print(f"  {'rebuild bracketed by':30s}{'matrix':18s}{'added':>7s}"
          f"{'drift cols':>11s}{'drift rows':>11s}{'graded':>8s}{'rolling':>8s}")
    rows = []
    for a, b in zip(snaps, snaps[1:]):
        s = measure(a / "features", b / "features", f"{a.name} -> {b.name}", verbose=False)
        for r in s:
            r["bracket"] = f"{a.name} -> {b.name}"
            rows.append(r)
            print(f"  {r['bracket']:30s}{r['matrix']:18s}{r['added']:>7d}"
                  f"{r['drifted_cols']:>11d}{r['drifted_rows']:>11d}"
                  f"{r['graded_col_drift']:>8d}{r['rolling_col_drift']:>8d}")
    # the live state as the final bracket
    s = measure(snaps[-1] / "features", FEATURES, f"{snaps[-1].name} -> LIVE", verbose=False)
    for r in s:
        r["bracket"] = f"{snaps[-1].name} -> LIVE"
        rows.append(r)
        print(f"  {r['bracket']:30s}{r['matrix']:18s}{r['added']:>7d}"
              f"{r['drifted_cols']:>11d}{r['drifted_rows']:>11d}"
              f"{r['graded_col_drift']:>8d}{r['rolling_col_drift']:>8d}")
    t = pd.DataFrame(rows)
    # NB: aggregate names are deliberately suffixed. Bare names like "rolling"
    # (or "lt") collide with DataFrame/Series METHODS, so r.<name> silently
    # returns a bound method instead of the value. That bit this project twice
    # -- step 111 (r.lt) and step 113 (r.rolling) -- so the columns are named
    # to make the collision impossible rather than relying on bracket access.
    byb = t.groupby("bracket", sort=False).agg(
        n_drift_cols=("drifted_cols", "sum"), n_drift_rows=("drifted_rows", "sum"),
        n_graded_drift=("graded_col_drift", "sum"),
        n_rolling_drift=("rolling_col_drift", "sum"))
    print(f"\n  BY REBUILD — was it purely additive?")
    print(f"  {'bracket':30s}{'drift cols':>11s}{'drift rows':>11s}"
          f"{'graded':>8s}{'rolling':>8s}   verdict")
    for b, r in byb.iterrows():
        v = "purely additive" if r["n_drift_cols"] == 0 else "DRIFT"
        print(f"  {b:30s}{int(r['n_drift_cols']):>11d}{int(r['n_drift_rows']):>11d}"
              f"{int(r['n_graded_drift']):>8d}{int(r['n_rolling_drift']):>8d}   {v}")
    print(f"\n  rebuilds with drift: "
          f"{int((byb['n_drift_cols'] > 0).sum())} of {len(byb)}")
    print(f"  rebuilds touching a GRADED column : "
          f"{int((byb['n_graded_drift'] > 0).sum())}")
    print(f"  rebuilds touching a ROLLING column: "
          f"{int((byb['n_rolling_drift'] > 0).sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", help="snapshot date to measure against the live matrices")
    ap.add_argument("--ledger", action="store_true", help="reconstruct the whole series")
    a = ap.parse_args()
    if a.ledger:
        ledger()
        return 0
    if not a.date:
        ap.error("pass --date YYYY-MM-DD or --ledger")
    d = BACKUPS / a.date / "features"
    if not d.exists():
        ap.error(f"no snapshot at {d}")
    measure(d, FEATURES, f"snapshot {a.date} -> LIVE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
