"""Record the nflverse QB designation at PULL TIME, beside the rule-named starter.

Added 2026-11-11 (step 116). Part of the Wednesday sequence from week 10 on.

WHY THIS EXISTS. `schedules.parquet` carries `home_qb_name` / `away_qb_name`, and
nflverse **back-fills** those columns with the actual starter after a game is
played. So reading them after kickoff measures nothing: in 2026 week 9 the
designation scored 30 of 30 against actuals, which is very close to a tautology.
The only non-circular version of the measurement is to write the designation down
BEFORE the game. Through week 9 we have exactly n=3 genuinely pre-game
observations (2026 wk09 SEA / CLE / PHI), and those three only exist because they
surfaced incidentally from a bug. Capturing this costs one local file read per
week, and it is the only way the question "should the designation be a rule input"
can ever be answered with evidence.

THIS IS NOT A RULE INPUT. Nothing here feeds `resolve_starters`, the row-53
override rule, or any model. Row 53 is untouched. These files are a recorded
observation, graded later by --series once the week has been played.

THE GUARD. Writing a capture for a week that is already in `player_stats.parquet`
is refused (exit 1). A back-filled row in this ledger would silently poison the
exact series the ledger exists to create, and a poisoned row is worse than a
missing one because it reads as evidence. `--allow-postgame` exists only so the
refusal can be tested; it stamps `capture_is_pregame=False` on every row so such a
file can never be mistaken for evidence, and --series drops those rows.

Usage:
    python scripts/capture_designations.py --season 2026 --week 10
    python scripts/capture_designations.py --series
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.predict import resolve_starters  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
PRED_DIR = ROOT / "data" / "predictions"
PREFIX = "designations"


def _week_is_played(season, week):
    """True if the week's actuals have already landed in the raw layer."""
    ps = pd.read_parquet(RAW_DIR / "player_stats.parquet", columns=["season", "week"])
    return bool(len(ps[(ps["season"] == season) & (ps["week"] == week)]))


def capture(season, week, allow_postgame=False, pull_date=None):
    pull_date = pull_date or date.today().isoformat()
    played = _week_is_played(season, week)

    if played and not allow_postgame:
        print(f"REFUSED: 2026 week {week} is already present in player_stats.parquet.")
        print("  The designation columns are back-filled with the actual starter after")
        print("  kickoff, so a capture taken now is circular and is NOT evidence.")
        print("  Capture at pull time (Wednesday), before the games are played.")
        print("  --allow-postgame will write it anyway, stamped capture_is_pregame=False.")
        return None

    sched = pd.read_parquet(RAW_DIR / "schedules.parquet")
    wk = sched[(sched["season"] == season) & (sched["week"] == week)]
    if wk.empty:
        print(f"REFUSED: no schedule rows for {season} week {week}.")
        return None

    sides = []
    for side, opp in (("home", "away"), ("away", "home")):
        sides.append(wk[[f"{side}_team", f"{opp}_team", f"{side}_qb_id",
                         f"{side}_qb_name", "gameday"]].rename(columns={
            f"{side}_team": "team",
            f"{opp}_team": "opponent",
            f"{side}_qb_id": "designated_qb_id",
            f"{side}_qb_name": "designated_qb_name",
        }).assign(side=side))
    desig = pd.concat(sides, ignore_index=True)

    _, summary = resolve_starters(season, week)
    out = desig.merge(
        summary.rename(columns={
            "qb_id": "rule_qb_id",
            "qb_name": "rule_qb_name",
            "source": "rule_source",
            "as_of": "rule_as_of",
            "window_starts": "rule_window_starts",
        }),
        on="team", how="left",
    )

    out["agrees"] = out["designated_qb_id"] == out["rule_qb_id"]
    out["season"] = season
    out["week"] = week
    out["pull_date"] = pull_date
    out["capture_is_pregame"] = not played

    cols = ["season", "week", "pull_date", "capture_is_pregame", "team", "opponent",
            "side", "gameday", "designated_qb_id", "designated_qb_name",
            "rule_qb_id", "rule_qb_name", "rule_source", "rule_as_of",
            "rule_window_starts", "agrees"]
    out = out[cols].sort_values("team").reset_index(drop=True)

    path = PRED_DIR / f"{PREFIX}_{season}_w{week:02d}_{pull_date}.csv"
    if path.exists():
        print(f"REFUSED: {path.name} already exists. These files are immutable.")
        return None
    out.to_csv(path, index=False)

    n = len(out)
    agree = int(out["agrees"].sum())
    print(f"Captured {season} week {week} at pull_date {pull_date}  "
          f"(pregame={not played})")
    print(f"  teams: {n}   designation == rule-named: {agree}/{n} = {agree/n:.3f}")
    miss = out[~out["agrees"]]
    if len(miss):
        print(f"  the {len(miss)} DISAGREEMENT(S) -- these are the rows that carry "
              f"all the information:")
        print(miss[["team", "designated_qb_name", "rule_qb_name", "rule_source",
                    "rule_as_of"]].to_string(index=False))
    else:
        print("  no disagreements this week (the week contributes no evidence either way)")
    nulls = int(out["designated_qb_name"].isna().sum())
    if nulls:
        print(f"  NOTE: {nulls} team(s) have a NULL designation at pull time.")
    print(f"  saved to: {path}")
    return out


def series():
    """Grade every genuinely pre-game capture against the actual leading passer."""
    files = sorted(PRED_DIR.glob(f"{PREFIX}_*.csv"))
    if not files:
        print("No designation captures on disk yet. Nothing to grade.")
        print("The series starts with 2026 week 10 (RUNBOOK section 3).")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"capture files: {len(files)}   rows: {len(df)}")

    dropped = int((~df["capture_is_pregame"]).sum())
    if dropped:
        print(f"  dropping {dropped} post-game row(s) -- circular, not evidence")
    df = df[df["capture_is_pregame"]]
    if df.empty:
        print("  no pre-game rows remain.")
        return

    qbm = pd.read_parquet(ROOT / "data" / "features" / "qb_matrix.parquet")
    actual = qbm[["season", "week", "team", "qb_id", "player_display_name"]].rename(
        columns={"qb_id": "actual_qb_id", "player_display_name": "actual_qb_name"})
    g = df.merge(actual, on=["season", "week", "team"], how="left")

    ungraded = int(g["actual_qb_id"].isna().sum())
    if ungraded:
        print(f"  {ungraded} row(s) not yet played -- held, not graded")
    g = g[g["actual_qb_id"].notna()]
    if g.empty:
        print("  nothing played yet among the pre-game captures.")
        return

    g["desig_ok"] = g["designated_qb_id"] == g["actual_qb_id"]
    g["rule_ok"] = g["rule_qb_id"] == g["actual_qb_id"]

    print(f"\n  GRADED pre-game captures: {len(g)} team-weeks across "
          f"{g['week'].nunique()} week(s)")
    print(f"  {'wk':>4s}{'n':>5s}{'rule ok':>10s}{'desig ok':>11s}{'disagreements':>15s}")
    for (s, w), grp in g.groupby(["season", "week"]):
        print(f"  {int(w):>4d}{len(grp):>5d}{grp['rule_ok'].mean():>10.3f}"
              f"{grp['desig_ok'].mean():>11.3f}{int((~grp['agrees']).sum()):>15d}")
    print(f"  {'ALL':>4s}{len(g):>5d}{g['rule_ok'].mean():>10.3f}{g['desig_ok'].mean():>11.3f}"
          f"{int((~g['agrees']).sum()):>15d}")

    d = g[~g["agrees"]]
    print(f"\n  THE ONLY ROWS THAT DISCRIMINATE -- designation disagreed with the rule "
          f"(n = {len(d)}):")
    if len(d):
        print(d[["season", "week", "team", "designated_qb_name", "rule_qb_name",
                 "actual_qb_name", "desig_ok", "rule_ok"]].to_string(index=False))
        print(f"\n    designation right, rule wrong : {int((d.desig_ok & ~d.rule_ok).sum())}")
        print(f"    rule right, designation wrong : {int((~d.desig_ok & d.rule_ok).sum())}")
        print(f"    both wrong                    : {int((~d.desig_ok & ~d.rule_ok).sum())}")
        print(f"    both right (id mismatch only) : {int((d.desig_ok & d.rule_ok).sum())}")
    else:
        print("    none yet -- no week has produced a disagreement, so there is")
        print("    still no evidence either way. n=0 is the honest answer.")
    print("\n  This is a RECORDED OBSERVATION. Nothing here is a rule input, and row 53")
    print("  is unchanged. Do not act on it until the disagreement count is meaningful.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--pull-date", default=None,
                    help="ISO date for the filename; defaults to today")
    ap.add_argument("--allow-postgame", action="store_true",
                    help="write a circular capture anyway, stamped as not pre-game")
    ap.add_argument("--series", action="store_true",
                    help="grade every pre-game capture against the actual leading passer")
    a = ap.parse_args()

    if a.series:
        series()
        return
    if a.season is None or a.week is None:
        ap.error("--season and --week are required unless --series is given")
    if capture(a.season, a.week, a.allow_postgame, a.pull_date) is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
