"""Guards for diagnostic counting. A zero that passes these is data; a zero that
fails them is a bug.

WHY THIS EXISTS (added 2026-11-18, step 121). Absence of a COLUMN has read as
absence of DATA three separate times in this project, and each time it produced a
confident zero that was reported as a finding:

  1. "QB stale-form (as_of < 2026) is 0 of N in every week" -- the QB canonical
     logs carry no `as_of` column at all, so the filter matched nothing and the
     loop printed zeros for six consecutive weeks. Corrected in the 2026-11-18
     window-composition row.
  2. `dashboard.data.staleness_rows` silently skips any market whose frame lacks
     `as_of`, so it has only ever covered two of three markets. The QB board was
     never in it. Now documented in its docstring and covered by
     `qb_window_composition`.
  3. "2026 snap_counts rows for him: 0" while diagnosing David Montgomery --
     `snap_counts` holds `pfr_player_id`, not `gsis_id`, so filtering it by a
     `00-` id matches nothing regardless of the player. Retracted the same day.

Three instances of one mechanism is a pattern, so it gets a guard rather than
three fixes. The failure is always the same shape: a filter is applied to a frame
that cannot answer it, and the empty result is indistinguishable from a real
negative unless something checks the question was askable.

Usage:
    from scripts.diag_guards import guarded_count, require_column, require_id_namespace

    n = guarded_count(df, "as_of", lambda s: ~s.str.startswith("2026"),
                      frame_name="qb board")        # raises if as_of is absent
    require_id_namespace(snaps, "player_id", gsis_id)  # raises on pfr/gsis mix
"""

import re

import pandas as pd

GSIS_RE = re.compile(r"^00-\d{7}$")


class DiagnosticGuardError(AssertionError):
    """A count was requested that the frame cannot answer."""


def require_column(df, col, frame_name="frame"):
    """Raise unless `col` exists. The whole point: never let a missing column
    return an empty selection that reads as a real zero."""
    if not isinstance(df, pd.DataFrame):
        raise DiagnosticGuardError(
            f"{frame_name}: expected a DataFrame, got {type(df).__name__}")
    if col not in df.columns:
        near = [c for c in df.columns if col.lower() in c.lower()
                or c.lower() in col.lower()]
        raise DiagnosticGuardError(
            f"{frame_name}: column {col!r} is ABSENT, so any count filtered on it "
            f"would be a vacuous zero rather than a finding. "
            f"{len(df.columns)} columns present"
            + (f"; did you mean one of {near}?" if near else
               f"; first few are {list(df.columns)[:6]}"))
    return df[col]


def _namespace(value):
    """Which id namespace a single value looks like."""
    s = str(value)
    if GSIS_RE.match(s):
        return "gsis"
    if s.isdigit():
        return "numeric"
    if re.match(r"^[A-Za-z]{2}\d{2}$|^[A-Za-z]+\d+$", s):
        return "pfr-like"
    return "other"


def require_id_namespace(df, col, probe, frame_name="frame"):
    """Raise unless `df[col]`'s id namespace matches `probe`'s.

    `probe` is a value (or iterable of values) you intend to match against the
    column. Filtering `snap_counts.pfr_player_id` by a `00-` gsis id matches
    nothing for every player alive, which is exactly instance (3) above.
    """
    series = require_column(df, col, frame_name)
    probes = [probe] if isinstance(probe, (str, bytes)) else list(probe)
    if not probes:
        raise DiagnosticGuardError(f"{frame_name}: no probe values given")
    want = {_namespace(v) for v in probes}
    sample = series.dropna()
    if sample.empty:
        raise DiagnosticGuardError(
            f"{frame_name}: column {col!r} is entirely null, so a match count "
            f"against it is vacuous")
    have = {_namespace(v) for v in sample.head(200)}
    if not (want & have):
        raise DiagnosticGuardError(
            f"{frame_name}: id NAMESPACE MISMATCH. Column {col!r} holds "
            f"{sorted(have)} ids (e.g. {sample.iloc[0]!r}) but you are matching "
            f"{sorted(want)} ids (e.g. {probes[0]!r}). A zero here would mean "
            f"'wrong column', not 'no rows'.")
    return series


def guarded_count(df, col, predicate=None, frame_name="frame", probe=None):
    """Count rows where `predicate(df[col])` is true, having first proved the
    question is askable. `predicate` defaults to notna().

    Pass `probe` when `col` is an id column you are matching specific values
    against, and the namespace is checked too.
    """
    if probe is not None:
        series = require_id_namespace(df, col, probe, frame_name)
    else:
        series = require_column(df, col, frame_name)
    mask = series.notna() if predicate is None else predicate(series)
    mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
    return int(mask.sum())


def guarded_share(df, col, predicate=None, frame_name="frame", probe=None):
    """guarded_count as a share of len(df). Raises on an empty frame rather than
    returning nan, since a nan share has also been reported as a result."""
    if len(df) == 0:
        raise DiagnosticGuardError(
            f"{frame_name}: frame is empty, so a share is undefined -- report the "
            f"emptiness, not a rate")
    return guarded_count(df, col, predicate, frame_name, probe) / len(df)


def _selftest():
    """Reproduce all three historical failures and prove each now raises."""
    print("guarded diagnostics -- reproducing the three instances")

    qb = pd.DataFrame({"team": ["BUF", "KC"], "qb_name": ["Allen", "Mahomes"]})
    try:
        guarded_count(qb, "as_of", lambda s: ~s.astype(str).str.startswith("2026"),
                      frame_name="QB canonical log")
        print("  (1) as_of on a QB log           : FAILED TO RAISE")
    except DiagnosticGuardError as e:
        print(f"  (1) as_of on a QB log           : raised -- {str(e)[:92]}")

    snaps = pd.DataFrame({"pfr_player_id": ["MontDa01", "KnigZo00"],
                          "offense_snaps": [31, 12]})
    try:
        guarded_count(snaps, "player_id", frame_name="snap_counts",
                      probe="00-0035685")
        print("  (3a) snap_counts wrong column   : FAILED TO RAISE")
    except DiagnosticGuardError as e:
        print(f"  (3a) snap_counts wrong column   : raised -- {str(e)[:92]}")

    try:
        guarded_count(snaps, "pfr_player_id", frame_name="snap_counts",
                      probe="00-0035685")
        print("  (3b) snap_counts namespace mix  : FAILED TO RAISE")
    except DiagnosticGuardError as e:
        print(f"  (3b) snap_counts namespace mix  : raised -- {str(e)[:92]}")

    good = pd.DataFrame({"gsis_id": ["00-0035685", "00-0037157"],
                         "as_of": ["2026 wk09", "2025 wk12"]})
    n = guarded_count(good, "as_of",
                      lambda s: ~s.str.startswith("2026"), frame_name="skill board")
    print(f"  (ok) a real count still works   : {n} stale row(s)")
    n2 = guarded_count(good, "gsis_id", frame_name="skill board", probe="00-0037157")
    print(f"  (ok) a matching namespace passes: {n2} id(s) present")
    try:
        guarded_share(good.iloc[0:0], "as_of", frame_name="empty board")
        print("  (4) empty-frame share           : FAILED TO RAISE")
    except DiagnosticGuardError as e:
        print(f"  (4) empty-frame share           : raised -- {str(e)[:92]}")


if __name__ == "__main__":
    _selftest()
