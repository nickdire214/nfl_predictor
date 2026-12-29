"""Weekly QB bias beside the calibrator offset -- a REPORTING COMMITMENT, not a
test of anything.

    venv\\Scripts\\python.exe scripts\\qb_bias_offset.py [--season 2026]

DECISIONS.md, 2026-12-29: every week, report the QB market's signed bias
(mean of prediction - actual over GRADED rows) beside the calibrator offset the
canonical log recorded, so that if anything is there it ACCUMULATES IN THE
RECORD rather than being noticed retrospectively. There is NO BAR, NO GATE and
NO CLAIM: this script prints a table and never exits nonzero on its contents.

Sign conventions: error = prediction - actual, so a POSITIVE bias is
over-prediction. The calibrator applies calibrate(p) = p - offset, so a
POSITIVE offset LOWERS predictions. Read-only.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--season", type=int, default=2026)
    args = ap.parse_args(argv)
    rows = []
    for g in sorted(PRED.glob(f"{args.season}_w*_qb_pass_yards_grades.parquet")):
        week = int(g.name.split("_w")[1][:2])
        log = PRED / f"{args.season}_w{week:02d}_qb_pass_yards.parquet"
        if not log.exists():
            continue
        gr = pd.read_parquet(g)
        gr = gr[gr.status == "GRADED"]
        offs = pd.read_parquet(log, columns=["calibrator_offset"]).calibrator_offset.dropna().unique()
        rows.append({"week": week, "log_rows": len(pd.read_parquet(log, columns=["team"])),
                     "graded": len(gr), "bias": gr.error.mean(), "mae": gr.abs_error.mean(),
                     "offset": offs[0] if len(offs) == 1 else float("nan"),
                     "n_offsets": len(offs)})
    if not rows:
        print("no graded QB weeks found")
        return 0
    t = pd.DataFrame(rows)
    print(f"QB bias beside calibrator offset, {args.season} -- reported, not tested.\n")
    print(f"  {'week':>4s} {'log rows':>8s} {'graded':>6s} {'bias':>8s} {'MAE':>7s} {'offset':>8s}")
    for r in t.itertuples():
        flag = "" if r.n_offsets == 1 else f"  ({r.n_offsets} offsets in log)"
        print(f"  {r.week:>4d} {r.log_rows:>8d} {r.graded:>6d} {r.bias:>+8.2f} {r.mae:>7.2f} "
              f"{r.offset:>+8.4f}{flag}")
    print("\n  bias = mean(prediction - actual), positive = over-prediction;"
          " offset: calibrate(p) = p - offset.")
    print("  Row counts differ by week: byes, unpriced or SKIPped teams (row 53), and"
          " row-142 kickoff exclusions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
