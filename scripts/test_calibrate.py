"""Hard-assertion tests for RollingCalibrator.

Read-only verification script. Exits nonzero if any assertion fails.
Run with the venv's python:
    venv\\Scripts\\python.exe scripts\\test_calibrate.py

THE 2025 WALK-FORWARD REPLAY RUNS IN THREE TIERS (adopted 2026-12-02, see
DECISIONS.md). Before that date a single assertion pinned the replay against the
LIVE qb_matrix, which meant it asserted nflverse's current opinion about
2021-2025 as much as it asserted our code -- an upstream passing_epa
back-revision failed it on 2026-12-02 with no code change at all.

  TIER 1  frozen fixture, EXACT at 2 dp. Tests the code. The fixture is a
          committed cut of qb_matrix; an upstream revision cannot move it, so a
          failure here is ours. preprocess_qb_matrix still runs LIVE on the
          fixture, so a change to preprocessing or the model still fails this.
  TIER 2  live matrix, BANDED, plus row-count floors. Tests that production data
          still yields a sane model. Ignores revision-sized moves, fails a
          structural data break.
  TIER 3  reported, never asserted. The exact live figures and the fixture
          delta, which is the measurement of how stale the fixture has become.

What tier 1 gives up, stated plainly: the old live assertion also caught a
feature-pipeline change in engineer.py that moved the replay. It caught it only
as a 2-decimal scalar with no localisation, and the suite's actual leakage guard
is relational -- test_rolling_features.py, test_prediction_features.py and the
rushing/receiving equivalents recompute both sides from whatever data is present
(manual_l3 against the column, NaN on first game, NaN across the season
boundary, features unchanged when a week's own stats are removed). Those are
invariant under an upstream revision and they still read the LIVE matrix. Tier
1's residual loss is therefore engineer.py's feature-building stage, detected
only via a rounded scalar; tier 2's band and floors are what replace it.
"""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FIXTURES_DIR = PROJECT_ROOT / "data" / "test_fixtures"

sys.path.insert(0, str(PROJECT_ROOT))
from src.models.calibrate import RollingCalibrator
from src.models.train import FEATURE_COLS, STAT_COLS, TARGET, preprocess_qb_matrix

# --- tier 1: the frozen fixture and its exact pin ---------------------------
#
# Cut date is in the filename and printed by the run. A RE-CUT NEEDS ITS OWN
# DECISIONS ROW, the same discipline as a re-pin, because each cut is a new
# binary blob in history and each one resets the staleness tier 3 measures.
FIXTURE_CUT_DATE = "2026-12-02"
FIXTURE = FIXTURES_DIR / f"qb_matrix_frozen_{FIXTURE_CUT_DATE}.parquet"

# Pinned 2026-12-02 against the fixture above, cut from that day's live matrix
# so that fixture and live agreed on day one.
#
# History of this value, kept because the reason for each move is the point:
#
#   2026-09-22  57.73 -> 55.75, for the step-95 leading-passer correction. The
#   matrix previously labelled a team-game with schedules' designated starter,
#   which on 127 of 2,912 played team-games was not the man who actually threw
#   the ball -- so the model was trained partly on a backup's four-attempt cameo
#   labelled as that team's start. Deriving the starter from the leading passer
#   corrected those labels and added 50 previously-dropped team-games: MAE
#   57.73 -> 55.75 (better by ~2 yards), bias 3.72 -> 3.67. An ADOPTED change.
#
#   2026-12-02  55.75 -> 55.76, for an upstream nflverse passing_epa
#   back-revision; bias unchanged at 3.67. NOT re-pinned because the move is
#   small -- 0.01 is not the argument. The argument is that the inputs
#   demonstrably changed and the code demonstrably did not:
#
#     CAUSE, in the raw ingest. data/raw/player_stats.parquet against its
#     pre-ingest copy in data/_feature_backups/2026-12-02/raw/, on the 106,187
#     shared rows: passing_yards, attempts and completions moved on ZERO rows,
#     while passing_epa moved on 3,471 of the 3,472 rows from 2021-2025 with
#     attempts > 0 -- effectively every historical passer game -- and on 0 of
#     the 382 such rows from 2026. A revision that rewrites every completed
#     prior season and leaves the current one alone is a back-revision, not new
#     data. The one unrevised historical passer row took no sacks, and revised
#     rows average 1.97 sacks against 0.00 for that row, so the revision is in
#     how sack plays charge EPA. Direction is near-symmetric (1,717 up, 1,811
#     down, mean -0.0427, median -0.0330), which is a recomputation rather than
#     a correction to particular games. We do not edit raw ingest.
#
#     PROPAGATION, into the matrix. Of the 36 FEATURE_COLS plus the target, six
#     moved on the shared 3,174-row qb_matrix spine, all of them EPA/CPOE
#     rolling derivatives: passing_epa_l8 (3,000 rows), _l3 (2,855), _std
#     (2,524), and passing_cpoe_l3/_l8/_std (2 rows each). TARGET passing_yards
#     moved on zero rows, so no actual passing yard changed.
#
#     CAUSATION, by replay. Train/test counts identical across all matrices
#     (2,172 / 558), so not a sample change:
#         2026-11-24 snapshot        MAE 55.7515 -> 55.75   passed the old pin
#         2026-12-02 pre-ingest snap MAE 55.7515 -> 55.75   passed the old pin
#         live, post week-12 ingest  MAE 55.7596 -> 55.76   failed the old pin
#     The whole effect is +0.0081 yards, which straddles the rounding boundary
#     at 55.755 -- that is why a revision this small was visible at all.
#     Isolating it: the live matrix with passing_epa_l3/_l8/_std alone held at
#     pre-ingest values returns MAE 55.7515, matching the snapshot to four
#     decimals. The EPA revision is the entire cause; holding CPOE as well
#     changes nothing further.
#
#     CODE, unchanged. src/models/train.py and src/models/calibrate.py date from
#     2026-06-11; src/features/engineer.py from 2026-09-22 18:07, which is the
#     step-95 change this test was last re-pinned for 14 minutes later.
EXPECTED_MAE, EXPECTED_BIAS = 55.76, 3.67

# THE FIXTURE'S OWN BYTES, pinned here at the POINT OF USE and asserted before
# the parquet is read (added 2026-12-02).
#
# Tier 1 is the thing whose value rests on these exact bytes, so it verifies
# them itself on every run rather than inheriting the guarantee from a weekly
# cadence. Without this, a silently regenerated or truncated fixture would let
# tier 1 print PASS while asserting an exact value against a baseline nobody
# checked.
#
# DELIBERATELY REDUNDANT with the frozen entry for this file in
# pin_canonical_inputs.py, because the two checks have different cadences and
# catch different failures:
#   this one      -- every run of the test, on whatever bytes tier 1 is about
#                    to assert against. Catches a change BETWEEN pins, which is
#                    exactly the window a weekly check cannot see.
#   the manifest  -- the archive-level record, per pinned week, run at the
#                    Tuesday pre-flight. Catches a change that happened while
#                    nobody ran the test, and ties the bytes to the logs
#                    written beside them.
# Neither subsumes the other. A fixture pinned only in the manifest is
# unprotected until the next pin; a fixture pinned only here is unprotected
# against an edit to this constant and the file together -- which is precisely
# what a re-cut does, and why the manifest keeps an independent copy.
#
# It also makes the re-cut discipline MECHANICAL rather than honour-system: a
# re-cut cannot happen without editing this constant, in the same file that
# carries the rule that a re-cut needs its own DECISIONS row.
#
# A RE-CUT IS THREE COORDINATED EDITS, all named here because this constant is
# where a re-cut starts: (1) its DECISIONS.md row; (2) this FIXTURE_SHA256;
# (3) a negation line for the new filename in .gitignore, which ignores
# data/** and re-includes the fixture BY NAME. Forget (3) and everything still
# passes locally -- the file exists and its hash matches -- but the fixture
# never ships, and every fresh clone fails tier 1. Only the clone criteria
# (DECISIONS.md 2026-12-11) catch that.
FIXTURE_SHA256 = "7aa73fe7d608cdc6c0ab5297c394a00e0ce56e4776cc512d9af6f82fddf5b9c2"

# --- tier 2: the band and the floors, both pre-registered -------------------
#
# BAND_YARDS is a BAND, NOT A CALIBRATED THRESHOLD. It is set from n=2 and
# concludes nothing about the distribution of either kind of move: the
# step-95 ADOPTED change moved MAE 1.98 yards, the 2026-12-02 UPSTREAM revision
# moved it 0.0081, and 1.0 sits between them with headroom at both ends. The
# headroom looks real because the 2026-12-02 drift was the largest of the
# season at 23,785 rows, so it is plausibly near the upper end of
# revision-sized moves rather than a small example of one. Widening or
# narrowing this needs a DECISIONS row; it is not to be relaxed in response to
# a failure.
BAND_YARDS = 1.0

# Row-count floors are FLOORS, NOT EQUALITIES. Historical spine additions are
# legitimate and routine -- the 2026-12-02 ingest added 16 historical receiving
# rows in 2023 and 2024 -- so an exact assertion would fire on a benign append.
# The dangerous direction is LOSS. An increase is reported by tier 3, never
# failed. Margin is pre-registered at 2% below the 2026-12-02 counts of
# 2,172 / 558: that is 43 train rows of slack, far above the scale of a benign
# append, and far below a dropped season (~570 train rows, 26% of train).
FLOOR_MARGIN = 0.02
TRAIN_ROWS_AT_PIN, TEST_ROWS_AT_PIN = 2172, 558
TRAIN_FLOOR = int(TRAIN_ROWS_AT_PIN * (1 - FLOOR_MARGIN))   # 2128
TEST_FLOOR = int(TEST_ROWS_AT_PIN * (1 - FLOOR_MARGIN))     # 546

# Columns the replay needs present. is_dome and is_playoff are deliberately
# absent from the fixture: preprocess_qb_matrix derives them from roof and
# game_type, which the fixture does carry. Checked by name so that a
# preprocessing change needing a new column fails with a named column rather
# than a bare KeyError.
DERIVED_COLS = {"is_dome", "is_playoff"}
REQUIRED_COLS = sorted(
    (set(FEATURE_COLS) - DERIVED_COLS)
    | {TARGET, "season", "week", "roof", "game_type"}
    | {f"{s}_std" for s in STAT_COLS}
    | {f"{s}_l8" for s in STAT_COLS}
)


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fixture_hash_failures(path):
    """The point-of-use integrity check. Returns a list of strings."""
    got = sha256_of(path)
    if got == FIXTURE_SHA256:
        return []
    return [f"fixture sha256 is {got}, pinned {FIXTURE_SHA256} "
            f"({path.stat().st_size} bytes on disk)"]


def missing_columns(df):
    """Named-column check, so a preprocessing change fails legibly."""
    return [c for c in REQUIRED_COLS if c not in df.columns]


def replay(df):
    """The 2025 walk-forward replay. Pure: takes a matrix, returns the result.

    Identical computation whichever matrix it is handed, which is what lets
    tier 1 and tier 2 be the same code against different data.
    """
    df_processed = preprocess_qb_matrix(df)

    train = df_processed[df_processed["season"] < 2025]
    test = (df_processed[df_processed["season"] == 2025]
            .sort_values("week").reset_index(drop=True))

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    pipeline.fit(train[FEATURE_COLS], train[TARGET])

    test = test.copy()
    test["raw_pred"] = pipeline.predict(test[FEATURE_COLS])
    test["y_test"] = test[TARGET].values

    calibrator = RollingCalibrator(n0=150)
    calibrated = np.zeros(len(test))
    for week in sorted(test["week"].unique()):
        week_mask = (test["week"] == week).values
        week_raw_pred = test.loc[week_mask, "raw_pred"].values
        week_actual = test.loc[week_mask, "y_test"].values

        calibrated[week_mask] = calibrator.calibrate(week_raw_pred)
        calibrator.update(week_raw_pred, week_actual)

    y = test["y_test"].values
    return {
        "train": len(train),
        "test": len(test),
        "mae": float(np.mean(np.abs(calibrated - y))),
        "bias": float(np.mean(calibrated - y)),
        "calibrator": calibrator,
    }


def tier1_failures(result):
    """EXACT, at 2 dp, against the frozen fixture. Returns a list of strings."""
    out = []
    if round(result["mae"], 2) != EXPECTED_MAE:
        out.append(f"fixture MAE ({result['mae']:.2f}) != expected "
                   f"({EXPECTED_MAE})")
    if round(result["bias"], 2) != EXPECTED_BIAS:
        out.append(f"fixture bias ({result['bias']:.2f}) != expected "
                   f"({EXPECTED_BIAS})")
    return out


def tier2_band_failures(result):
    """BANDED, against the live matrix. Revision-sized moves pass."""
    out = []
    d_mae = abs(result["mae"] - EXPECTED_MAE)
    d_bias = abs(result["bias"] - EXPECTED_BIAS)
    if d_mae > BAND_YARDS:
        out.append(f"live MAE ({result['mae']:.4f}) is {d_mae:.4f} from the "
                   f"pinned {EXPECTED_MAE}, outside the +/-{BAND_YARDS} band")
    if d_bias > BAND_YARDS:
        out.append(f"live bias ({result['bias']:.4f}) is {d_bias:.4f} from the "
                   f"pinned {EXPECTED_BIAS}, outside the +/-{BAND_YARDS} band")
    return out


def tier2_floor_failures(result):
    """FLOORS, not equalities. Growth never fails; loss does."""
    out = []
    if result["train"] < TRAIN_FLOOR:
        out.append(f"train rows ({result['train']}) below the floor "
                   f"({TRAIN_FLOOR} = {TRAIN_ROWS_AT_PIN} less "
                   f"{FLOOR_MARGIN:.0%})")
    if result["test"] < TEST_FLOOR:
        out.append(f"test rows ({result['test']}) below the floor "
                   f"({TEST_FLOOR} = {TEST_ROWS_AT_PIN} less "
                   f"{FLOOR_MARGIN:.0%})")
    return out


def main():
    # --- (a) offset is 0.0 with no data ---
    section("(a) offset is 0.0 with no data")
    calibrator = RollingCalibrator(n0=150)
    assert calibrator.offset == 0.0, f"expected 0.0, got {calibrator.offset}"
    print("PASS: offset == 0.0 with no data")

    # --- (b) offset matches hand-computed shrunk value ---
    section("(b) offset matches hand-computed shrunk value")
    calibrator = RollingCalibrator(n0=150)
    errors = [10, 20, 30]
    calibrator.update(predicted=[110, 120, 130], actual=[100, 100, 100])

    mean_error = np.mean(errors)
    n = len(errors)
    expected_offset = mean_error * n / (n + 150)

    assert math.isclose(calibrator.offset, expected_offset), (
        f"offset ({calibrator.offset}) != hand-computed expected "
        f"({expected_offset})"
    )
    print(f"PASS: offset ({calibrator.offset:.6f}) == hand-computed expected "
          f"({expected_offset:.6f})")

    # --- (c1) TIER 1: frozen fixture, exact ---
    section(f"(c1) TIER 1 -- frozen fixture, EXACT at 2 dp "
            f"[cut {FIXTURE_CUT_DATE}]")
    assert FIXTURE.exists(), (
        f"frozen fixture missing: {FIXTURE}\n"
        f"       It is committed test data. Do not regenerate it to make this "
        f"pass -- a re-cut needs a DECISIONS row."
    )
    hash_failures = fixture_hash_failures(FIXTURE)
    assert not hash_failures, (
        "FROZEN FIXTURE BYTES HAVE CHANGED -- tier 1 asserts an exact "
        "value against this file, so the assertion below would be "
        "meaningless:\n       " + "\n       ".join(hash_failures)
        + "\n       Do NOT update FIXTURE_SHA256 to make this pass. If "
          "the fixture was re-cut deliberately, that needs its own "
          "DECISIONS row and a re-pin of EXPECTED_MAE beside it."
    )
    print(f"PASS: fixture sha256 matches the pinned "
          f"{FIXTURE_SHA256[:16]}... (checked BEFORE the replay)")
    fixture_df = pd.read_parquet(FIXTURE)
    miss = missing_columns(fixture_df)
    assert not miss, (
        f"frozen fixture is missing {len(miss)} column(s) the replay needs: "
        f"{miss}\n       If preprocessing now needs a new column, that is a "
        f"deliberate change and the fixture must be re-cut with its own row."
    )
    print(f"fixture: {FIXTURE.name}  ({len(fixture_df)} rows, "
          f"{len(fixture_df.columns)} cols, {FIXTURE.stat().st_size} bytes)")
    fixture_result = replay(fixture_df)
    print(f"         train {fixture_result['train']}  "
          f"test {fixture_result['test']}")
    failures = tier1_failures(fixture_result)
    assert not failures, "TIER 1 FAILED (this is OURS -- the fixture cannot " \
                         "move upstream):\n       " + "\n       ".join(failures)
    print(f"PASS: fixture MAE ({fixture_result['mae']:.2f}) == expected "
          f"({EXPECTED_MAE})")
    print(f"PASS: fixture bias ({fixture_result['bias']:.2f}) == expected "
          f"({EXPECTED_BIAS})")

    # --- (c2) TIER 2: live matrix, banded, plus row-count floors ---
    section(f"(c2) TIER 2 -- live matrix, BANDED at +/-{BAND_YARDS} yd, "
            f"plus row-count floors")
    live_df = pd.read_parquet(FEATURES_DIR / "qb_matrix.parquet")
    live_result = replay(live_df)
    print(f"live: data/features/qb_matrix.parquet  ({len(live_df)} rows)")
    print(f"      train {live_result['train']} (floor {TRAIN_FLOOR})  "
          f"test {live_result['test']} (floor {TEST_FLOOR})")
    failures = tier2_floor_failures(live_result)
    assert not failures, ("TIER 2 FAILED -- row-count floor breached, which "
                          "means production data LOST rows:\n       "
                          + "\n       ".join(failures))
    print(f"PASS: train/test row counts at or above their floors")
    failures = tier2_band_failures(live_result)
    assert not failures, ("TIER 2 FAILED -- live replay outside its band, "
                          "which is larger than any revision-sized move on "
                          "record:\n       " + "\n       ".join(failures))
    print(f"PASS: live MAE ({live_result['mae']:.4f}) within "
          f"+/-{BAND_YARDS} of {EXPECTED_MAE}")
    print(f"PASS: live bias ({live_result['bias']:.4f}) within "
          f"+/-{BAND_YARDS} of {EXPECTED_BIAS}")

    # --- (c3) TIER 3: reported, never asserted ---
    section("(c3) TIER 3 -- reported, NOT asserted (fixture drift monitor)")
    d_mae = live_result["mae"] - fixture_result["mae"]
    d_bias = live_result["bias"] - fixture_result["bias"]
    print(f"REPORT  fixture cut date      {FIXTURE_CUT_DATE}")
    print(f"REPORT  fixture  MAE {fixture_result['mae']:9.4f}   "
          f"bias {fixture_result['bias']:8.4f}   "
          f"train {fixture_result['train']:5d}  test {fixture_result['test']:4d}")
    print(f"REPORT  live     MAE {live_result['mae']:9.4f}   "
          f"bias {live_result['bias']:8.4f}   "
          f"train {live_result['train']:5d}  test {live_result['test']:4d}")
    print(f"REPORT  drift    MAE {d_mae:+9.4f}   bias {d_bias:+8.4f}   "
          f"train {live_result['train'] - fixture_result['train']:+5d}  "
          f"test {live_result['test'] - fixture_result['test']:+4d}")
    print("REPORT  the MAE drift above is how far the fixture has gone stale. "
          "It is information, not a failure.")
    if live_result["train"] > TRAIN_ROWS_AT_PIN or live_result["test"] > TEST_ROWS_AT_PIN:
        print(f"REPORT  row counts have GROWN since the pin "
              f"({TRAIN_ROWS_AT_PIN} / {TEST_ROWS_AT_PIN}) -- legitimate "
              f"historical spine additions, reported not failed.")

    # --- (d) reset() returns offset to 0.0 ---
    section("(d) reset() returns offset to 0.0")
    calibrator = live_result["calibrator"]
    assert calibrator.offset != 0.0, \
        "calibrator should have a nonzero offset before reset"
    calibrator.reset()
    assert calibrator.offset == 0.0, \
        f"expected 0.0 after reset, got {calibrator.offset}"
    print("PASS: offset == 0.0 after reset()")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
