"""Three-way error decomposition for every QB row on the vintage axis.

    venv\\Scripts\\python.exe scripts\\vintage_decomposition.py

DECISIONS row 147 committed to reporting, for every axis row, the error split
into a volume part and an efficiency part, with the vintage dimensions restated
beside it (rows 131 and 143 fix the shape). From 2026-12-29 the split is
THREE-WAY (the correcting row of that date, under row 95): row 147's two-way
"volume" part was in fact (prediction - naive) + (window attempts - actual
attempts) x Y/A, so it attributed the model's own departure from recent form to
volume. Read-only.

For each row on AXIS:
  * the features the canonical write actually used are REBUILT with
    build_prediction_features (the row's team forced to the override starter,
    as resolve_starters did), against the raw layer of the snapshot whose
    features/qb_matrix.parquet sha256 equals the one that week's manifest
    pinned -- the raw layer itself was not pinned through week 15 (row 148), so
    the tie is through the matrix hash and is stated as such;
  * the prediction comes from the immutable canonical log; actual attempts and
    yards from player_stats.

  error           = prediction - actual yards
  naive           = window attempts x own recent Y/A   (attempts_X x Y/A_X)
  model vs naive  = prediction - naive        (the model's own departure from
                                               recent form: opponent, script,
                                               calibration -- NOT volume)
  volume          = (window attempts - actual attempts) x own recent Y/A
  efficiency      = (actual attempts x own recent Y/A) - actual yards
The three terms sum to the error exactly. "Own recent Y/A" is passing_yards_X /
attempts_X for X in l3, l8, std (std is the SEASON-TO-DATE MEAN in this
codebase, not a dispersion); each is shown. Shares are term / error, so a share
above 100 percent or below 0 means the terms pull in opposite directions. When
|error| is under SHARE_MIN_ABS_ERROR (25 yd) the shares are SUPPRESSED and only
yards print: a share of a near-zero error is arithmetic, not information
(Jones, +7.16, read +458% / +47% / -405%), and it invites exactly the misreading
the three-way split exists to prevent. The terms still sum to the error.
This is a descriptive split anchored on the model's OUTPUT, not a
decomposition of its internals: the model is not literally attempts x Y/A.
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.features.engineer as eng  # noqa: E402

PRED = ROOT / "data" / "predictions"
BACKUPS = ROOT / "data" / "_feature_backups"
QB_WINDOW = 8
SHARE_MIN_ABS_ERROR = 25.0   # yards; below this, print term yards without shares

# The axis: every clause-1 override row pre-registered as a vintage observation.
# (season, week, team, qb display name, pre-registering DECISIONS row)
AXIS = [
    (2026, 12, "IND", "Anthony Richardson", "rows 100/104"),
    (2026, 13, "CLE", "Shedeur Sanders", "row 113"),
    (2026, 13, "NO", "Spencer Rattler", "row 113"),
    (2026, 14, "WAS", "Jayden Daniels", "row 131"),
    (2026, 15, "MIA", "Malik Willis", "row 143"),
    (2026, 15, "JAX", "Quinn Ewers", "row 143"),
    (2026, 16, "JAX", "Trevor Lawrence", "row 154"),
    (2026, 16, "PHI", "Tanner McKee", "row 154"),
    (2026, 16, "ATL", "Daniel Jones", "row 154"),
]


def snapshot_for(season, week):
    man = json.loads((PRED / f"{season}_w{week:02d}_input_manifest.json")
                     .read_text(encoding="utf-8"))
    want = man["inputs"]["qb_matrix.parquet"]["sha256"]
    for d in sorted(BACKUPS.iterdir()):
        f = d / "features" / "qb_matrix.parquet"
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == want:
            return d
    return None


def vintage(qbm, qb_id, team, season, week):
    before = (qbm.season < season) | ((qbm.season == season) & (qbm.week < week))
    prior = qbm[(qbm.qb_id == qb_id) & before].sort_values(["season", "week"])
    w = prior.tail(QB_WINDOW)
    ses = sorted({int(s) for s in w.season})
    last = w.iloc[-1]
    ls, lw = int(last.season), int(last.week)
    after = (qbm.season > ls) | ((qbm.season == ls) & (qbm.week > lw))
    return {"n_prior": len(prior), "window_n": len(w),
            "own_share": float((w.team == team).mean()),
            "span": str(ses[0]) if len(ses) == 1 else f"{ses[0]}-{ses[-1]}",
            "last_start": f"{ls} wk{lw:02d}",
            "team_games_since": int(len(qbm[(qbm.team == team) & after & before]))}


def main():
    players = pd.read_parquet(ROOT / "data/raw/players.parquet")
    ps = pd.read_parquet(ROOT / "data/raw/player_stats.parquet")
    out, real_raw = [], eng.RAW_DATA_DIR
    for season, week, team, name, src in AXIS:
        snap = snapshot_for(season, week)
        if snap is None:
            print(f"  {name}: NO SNAPSHOT matches the week-{week} pinned qb_matrix -- skipped")
            continue
        qb_id = players[players.display_name == name].gsis_id.iloc[0]
        try:
            eng.RAW_DATA_DIR = snap / "raw"
            with contextlib.redirect_stdout(io.StringIO()):
                f = eng.build_prediction_features(season, week, starters={team: qb_id})
        finally:
            eng.RAW_DATA_DIR = real_raw
        r = f[f.team == team].iloc[0]
        assert r.qb_id == qb_id, (name, r.qb_id)
        qbm = pd.read_parquet(snap / "features" / "qb_matrix.parquet")
        v = vintage(qbm, qb_id, team, season, week)
        log = pd.read_parquet(PRED / f"{season}_w{week:02d}_qb_pass_yards.parquet")
        pred = float(log[log.team == team].pred_passing_yards.iloc[0])
        g = ps[(ps.season == season) & (ps.week == week) & (ps.player_id == qb_id)]
        att, yds = float(g.attempts.sum()), float(g.passing_yards.sum())
        grades = pd.read_parquet(PRED / f"{season}_w{week:02d}_qb_pass_yards_grades.parquet")
        gr = grades[grades.status == "GRADED"]
        ov = pd.read_csv(PRED / "starters_override.csv")
        ov_teams = set(ov[(ov.season == season) & (ov.week == week)].team)
        row = {"week": week, "team": team, "qb": name, "src": src, **v,
               "pred": pred, "actual": yds, "error": pred - yds, "att_actual": att,
               "board_mae": gr.abs_error.mean(),
               "nonoverride_mae": gr[~gr.team.isin(ov_teams)].abs_error.mean(),
               "snapshot": snap.name}
        for x in ("l3", "l8", "std"):
            a, y = float(r[f"attempts_{x}"]), float(r[f"passing_yards_{x}"])
            ya = y / a
            exp_at_actual = att * ya
            row[f"att_{x}"], row[f"ya_{x}"] = a, ya
            row[f"naive_{x}"] = a * ya
            row[f"mod_{x}"] = pred - a * ya
            row[f"vol_{x}"] = (a - att) * ya
            row[f"eff_{x}"] = exp_at_actual - yds
        out.append(row)

    print("THE VINTAGE AXIS, ordered by team_games_since\n")
    for row in sorted(out, key=lambda r: r["team_games_since"]):
        print(f"{row['qb']} ({row['team']}, 2026 wk{row['week']}, {row['src']}; "
              f"raw from snapshot {row['snapshot']})")
        print(f"  staleness   team_games_since {row['team_games_since']}   last start "
              f"{row['last_start']}")
        print(f"  window      n {row['window_n']}   own_share {row['own_share']:.3f}   "
              f"span {row['span']}   n_prior {row['n_prior']}")
        print(f"  result      pred {row['pred']:.2f}   actual {row['actual']:.0f} on "
              f"{row['att_actual']:.0f} att   signed {row['error']:+.2f}   abs "
              f"{abs(row['error']):.2f}   (board MAE {row['board_mae']:.2f}, "
              f"non-override MAE {row['nonoverride_mae']:.2f})")
        print(f"  going in    attempts l3 {row['att_l3']:.2f}  l8 {row['att_l8']:.2f}  "
              f"std {row['att_std']:.2f}   Y/A l3 {row['ya_l3']:.2f}  l8 {row['ya_l8']:.2f}  "
              f"std {row['ya_std']:.2f}   actual Y/A "
              f"{row['actual'] / row['att_actual'] if row['att_actual'] else float('nan'):.2f}")
        e = row["error"]
        show_shares = abs(e) >= SHARE_MIN_ABS_ERROR
        if not show_shares:
            print(f"  (|error| {abs(e):.2f} < {SHARE_MIN_ABS_ERROR:.0f} yd: shares suppressed, "
                  f"yards only -- a share of a near-zero error is not meaningful)")
        for x in ("l3", "l8", "std"):
            m, v, f_ = row[f"mod_{x}"], row[f"vol_{x}"], row[f"eff_{x}"]

            def term(val):
                return f"{val:+8.2f}" + (f" ({val / e:+6.0%})" if show_shares else "")
            print(f"  split ({x:<3s})  naive {row[f'naive_{x}']:7.1f}   model-vs-naive "
                  f"{term(m)}   volume {term(v)}   efficiency {term(f_)}")
        print()


if __name__ == "__main__":
    main()
