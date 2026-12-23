"""Pin the INPUTS of a canonical prediction write, not just the outputs.

WHY THIS EXISTS (added 2026-11-18, step 121). The 2026 week-11 canonical logs
were written at 15:40-15:41 from `resolved_props_2026_w11_2026-11-18.parquet`.
At 16:24 a diagnostic re-ran the resolve driver to verify an unrelated change to
a report annotation, which REWROTE that artifact. Its pre-rewrite bytes were
never hashed, so "the content is identical" became an assertion that can never be
checked. The outputs were immutable; their input was not.

A diagnostic re-run must never be able to silently alter an input to an immutable
log. This writes a manifest beside the logs recording, for each input it pins,
its size, mtime and sha256 AT WRITE TIME. Run it in the same step as the runners
-- see RUNBOOK section 3.

WHAT IS PINNED, AND WHAT IS NOT (corrected 2026-12-19; this docstring said
"every input the write consumed", which was false). Pinned in every manifest:
the resolved and consensus props, the game lines, the matched-events table, both
override CSVs (week-sliced from week 14), the three feature matrices, and the
test fixture (from week 14). NOT pinned through week 15, although the runners
read them directly (runtime trace): data/raw/schedules.parquet,
player_stats.parquet, players.parquet, snap_counts.parquet, and
models/qb_residual_pool.npy, receiving_yards_ridge.pkl,
receiving_sigma_table.parquet, receiving_z_pool.npy, rushing_quantile_models.pkl.
From week 16 those nine are pinned as ROLLING (provenance, not a gate). Never
pinned because never read at write time: injuries.parquet (matrix build only)
and qb_passing_yards_ridge.pkl (loaded by nothing).

`--verify` re-hashes and reports drift against a manifest already on disk, which
is what makes a later rewrite detectable instead of arguable.

Usage:
    python scripts/pin_canonical_inputs.py --season 2026 --week 11 --pull-date 2026-11-18
    python scripts/pin_canonical_inputs.py --season 2026 --week 11 --verify
"""
import argparse
import csv
import hashlib
import io
import json

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
ODDS = ROOT / "data" / "raw" / "odds"
FEAT = ROOT / "data" / "features"
FIX = ROOT / "data" / "test_fixtures"
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"

# Raw-layer files and model artifacts the canonical write READS DIRECTLY, pinned
# as ROLLING from week 16 (added 2026-12-19). Established by a runtime trace of
# all three runners, not by reading names: build_prediction_features and
# _compute_rolling_features read schedules and player_stats AT PREDICTION TIME
# (the matrices train the model; the target week's features come from the raw
# layer), players.parquet supplies names and the status/latest_team roster
# filter, snap_counts the receiving/rushing roster window, and each runner loads
# its model artifacts. Through week 15 none of the nine was pinned.
#
# ROLLING, not FROZEN, for both groups, for different reasons:
#   raw    -- rewritten BY DESIGN every Tuesday and essentially never by
#             accident: the opposite threat profile from the odds artifacts this
#             file was built for. FROZEN would fail weekly on the normal case.
#             The value is PROVENANCE: what did week N read when it decided,
#             e.g., that a player was RSR.
#   models -- frozen in spirit, but manifests are immutable, so a FROZEN pin
#             would put every earlier week into permanent drift on the first
#             legitimate rebuild, with no week-slice analogue for a .pkl to
#             escape it. check_artifact_staleness.py already GATES model changes
#             (exit 1 on an undocumented rebuild); the manifest's job here is
#             provenance, and the hash also sees what that audit cannot -- it
#             compares mtime to a hardcoded date, so a model edited in place or
#             restored to its logged date passes it.
# NOT read at write time, so deliberately absent: injuries.parquet (enters only
# at matrix build) and qb_passing_yards_ridge.pkl (written, loaded by nothing).
RAW_FILES = ("schedules.parquet", "player_stats.parquet", "players.parquet",
             "snap_counts.parquet")
MODEL_FILES = ("qb_residual_pool.npy", "receiving_yards_ridge.pkl",
               "receiving_sigma_table.parquet", "receiving_z_pool.npy",
               "rushing_quantile_models.pkl")

# Committed test data pinned as FROZEN inputs (added 2026-12-02).
# These are NOT consumed by a canonical write. They are here because
# test_calibrate.py tier 1 asserts an exact value against a frozen
# fixture, so the whole value of that assertion rests on the fixture
# being byte-unchanged -- and git is not a RUNTIME check, which is the
# same reason this file exists at all. A silently regenerated or
# truncated fixture would let tier 1 print PASS while asserting nothing
# against a wrong baseline: the identical failure shape to the override
# CSVs before week-slice hashing. Listing them here puts them under
# --verify and --verify-all for free.
FIXTURE_FILES = ("qb_matrix_frozen_2026-12-02.parquet",)


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _mtime(path):
    return (datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .isoformat(timespec="seconds"))


def _stat(path):
    if not path.exists():
        return {"present": False}
    return {
        "present": True,
        "bytes": path.stat().st_size,
        "mtime_utc": _mtime(path),
        "sha256": _sha256(path),
    }


# ---------------------------------------------------------------------------
# WEEK-SLICED INPUTS (added 2026-12-02, after the defect below fired live).
#
# starters_override.csv and roster_override.csv are CUMULATIVE, APPEND-ONLY
# files keyed by (season, week). Pinning the WHOLE FILE made every later week's
# legitimate override invalidate every earlier week's manifest: appending the
# week-13 rows put weeks 11 and 12 into FROZEN DRIFT -- an error reserved for
# "an input to an immutable log moved underneath it" -- when nothing either log
# consumed had changed at all.
#
# THIS IS A CORRECTION TO WHAT THE MANIFEST RECORDS, NOT A RELAXATION. The input
# resolve_starters consumes is the rows for ONE (season, week):
#   src/models/predict.py:173   overrides[(season == s) & (week == w)]
#   src/features/receiving.py   ov[(season == s) & (week == w) & (market == m)]
# Overrides do not propagate forward and a later week's rows are invisible to an
# earlier week's resolution. So the whole-file hash was pinning a CONTAINER
# rather than an input, and a container that is designed to grow. The slice is
# the input; the file is where it is stored.
#
# Error semantics are UNCHANGED: a sliced entry stays FROZEN, and drift on it is
# still an ERROR. Editing week 13's own override rows still fails week 13.
SLICED = {"starters_override.csv", "roster_override.csv"}
SLICE_SCOPE = "week-slice"
FILE_SCOPE = "file"


def _slice_csv_bytes(path, season, week):
    """The canonical bytes of one week's rows: header + matching rows, in file
    order, re-serialized deterministically.

    File order is preserved rather than sorted because order is what the
    consumer sees -- when two rows name the same team, the later one wins -- so
    a reordering within the week IS a change to that week's input. Rows for
    OTHER weeks are absent by construction, which is the whole point.
    """
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return b"", 0
    header, body = rows[0], rows[1:]
    try:
        si, wi = header.index("season"), header.index("week")
    except ValueError:                                         # not week-keyed
        return None, None
    keep = [r for r in body
            if len(r) > max(si, wi) and r[si].strip() == str(season)
            and r[wi].strip() == str(week)]
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(keep)
    return buf.getvalue().encode("utf-8"), len(keep)


def _stat_sliced(path, season, week):
    """Stat a week-sliced input. Falls back to whole-file if not week-keyed."""
    if not path.exists():
        return {"present": False}
    blob, nrows = _slice_csv_bytes(path, season, week)
    if blob is None:
        out = _stat(path)
        out["scope"] = FILE_SCOPE
        out["scope_note"] = "no season/week columns; hashed whole file"
        return out
    return {
        "present": True,
        "bytes": len(blob),
        "mtime_utc": _mtime(path),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "scope": SLICE_SCOPE,
        "slice_rows": nrows,
        "file_bytes": path.stat().st_size,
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
    # Fixtures are frozen EXPLICITLY, not by falling through the suffix rule.
    # The current one happens not to end in "_matrix.parquet", so the fallback
    # would classify it correctly today -- but a future fixture could be named
    # so that it does, and silently becoming ROLLING would turn an error into
    # an informational line. Intent beats coincidence here.
    if name in FIXTURE_FILES:
        return FROZEN
    # Raw-layer files and model artifacts are ROLLING EXPLICITLY (2026-12-19):
    # none ends in "_matrix.parquet", so the fallback below would make every one
    # FROZEN and fail every Tuesday. See RAW_FILES / MODEL_FILES above.
    if name in RAW_FILES or name in MODEL_FILES:
        return ROLLING
    return ROLLING if name.endswith("_matrix.parquet") else FROZEN


def input_paths(season, week, pull_date):
    """The inputs a canonical write consumes, as far as this manifest covers them
    -- from week 16 that is every file the three runners read (runtime trace,
    2026-12-19); through week 15 it omitted the nine RAW_FILES and MODEL_FILES.
    Missing entries are recorded as absent rather than skipped, so a manifest is
    never silently partial."""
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
    # Committed test fixtures. Not consumed by the write; pinned so that a
    # change to one is an ERROR at pre-flight rather than something only git
    # would show. A deliberate re-cut is expected to fail this and gets its own
    # DECISIONS row, exactly like a re-pin.
    for name in FIXTURE_FILES:
        paths[name] = FIX / name
    # Read directly by the runners; ROLLING (see RAW_FILES / MODEL_FILES). Older
    # manifests lack these keys, and verify() skips a key the manifest never
    # recorded -- so this is forward-only from week 16 by construction.
    for name in RAW_FILES:
        paths[name] = RAW / name
    for name in MODEL_FILES:
        paths[name] = MODELS / name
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
        "inputs": {k: dict(_stat_sliced(v, season, week) if k in SLICED
                           else _stat(v), **{"class": input_class(k)})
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
            tag = ""
            if v.get("scope") == SLICE_SCOPE:
                tag = (f"  [week-slice: {v['slice_rows']} row(s) of "
                       f"{v['file_bytes']}B]")
            print(f"    in  [{v['class'][:4]}] {k:46s} {v['bytes']:>9d}  "
                  f"{v['sha256'][:16]}  {v['mtime_utc']}{tag}")
    for k, v in man["outputs"].items():
        if v["present"]:
            print(f"    out {k:52s} {v['bytes']:>9d}  {v['sha256'][:16]}  {v['mtime_utc']}")
    return man


def override_content_check(season, week, quiet=False):
    """The check that still works on a PRE-SLICE manifest's override entries.

    A manifest pinned before 2026-12-02 holds a WHOLE-FILE hash of a file that
    has since legitimately grown, so that entry can never be hash-verified
    again. Rather than let those weeks fail forever -- which re-kills the gate
    the manifest exists to be -- this confirms what is still confirmable:
    THE OVERRIDE ROWS THE WEEK ACTUALLY CONSUMED ARE STILL THERE, UNCHANGED.

    It works by re-running resolve_starters, which reads the live CSV, and
    comparing its per-team answer against the qb_name the IMMUTABLE log records.
    That catches a deleted, edited or back-dated override row. It is weaker than
    a hash -- it covers the QB market only, and a rule-vs-log difference on a
    team with no override is ambiguous because qb_matrix also rolls -- but it is
    the strongest check still available for weeks 11-13, and it is not nothing.

    Returns (n_override_rows, [failures], [unexplained]).
    """
    log = PRED / f"{season}_w{week:02d}_qb_pass_yards.parquet"
    ovp = PRED / "starters_override.csv"
    if not log.exists() or not ovp.exists():
        return None, [], []
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import pandas as pd                                        # local, lazy:
    from src.models.predict import resolve_starters            # keeps --help cheap

    boarded = pd.read_parquet(log, columns=["team", "qb_name"])
    boarded = dict(zip(boarded.team, boarded.qb_name))
    ov = pd.read_csv(ovp)
    ov = ov[(ov["season"] == season) & (ov["week"] == week)]
    overridden = dict(zip(ov.team, ov.player_name))

    _, summ = resolve_starters(season, week)
    live = dict(zip(summ.team, summ.qb_name))

    # SKIP rows (row-53 clause 2), fixed 2026-12-23. A SKIP row's intended
    # effect is that its team is ABSENT from the log, so absence SATISFIES it,
    # and presence FAILS it -- either the row was deleted/edited after the
    # write, or the board bypassed it, which is step 70's bug exactly ("omitting
    # a team from starters alone is NOT enough to keep it off the board"). This
    # branch never ran before week 16: the only earlier SKIPs (weeks 4 and 10)
    # predate the manifest, which starts at week 11.
    def _is_skip(n):
        return str(n).strip().upper() == "SKIP"

    skipped = {t for t, n in overridden.items() if _is_skip(n)}
    failures, unexplained, skips_ok = [], [], []
    for team, name in boarded.items():
        if team in skipped:
            failures.append(f"{team}: override CSV says SKIP but the log boarded "
                            f"{name!r} -- a SKIP row must keep the team OFF the "
                            f"board (step 70)")
            continue
        now = live.get(team)
        if now == name:
            continue
        if team in overridden:
            failures.append(f"{team}: log boarded {name!r}, override CSV now "
                            f"resolves {now!r} (CSV row says "
                            f"{overridden[team]!r})")
        else:
            unexplained.append(f"{team}: log boarded {name!r}, rule now names "
                               f"{now!r} -- no override row for this team, so "
                               f"this is a DELETED override row or qb_matrix "
                               f"roll; needs a look")
    for team, name in overridden.items():
        if team not in boarded:
            if team in skipped:
                skips_ok.append(team)          # absent, as the SKIP intends
            else:
                unexplained.append(f"{team}: override CSV has a row ({name!r}) "
                                   f"for a team absent from the log")
    if not quiet:
        print(f"\n  OVERRIDE CONTENT CHECK (the check that survives a grown file):")
        print(f"    override rows for this week in the CSV : {len(overridden)}"
              f"  {sorted(overridden.items())}")
        print(f"    log rows re-resolving to the same QB   : "
              f"{len(boarded) - len(failures) - len([u for u in unexplained if ':' in u])}"
              f" of {len(boarded)}")
        if skips_ok:
            print(f"    SKIP rows satisfied (team absent from the log, as intended): "
                  f"{sorted(skips_ok)}")
        for f in failures:
            print(f"    !! OVERRIDE ROW CHANGED: {f}")
        for u in unexplained:
            print(f"    ?? {u}")
        if not failures and not unexplained:
            print(f"    OK: every boarded QB still re-resolves identically, and all "
                  f"{len(overridden)} override row(s) are present and unchanged.")
    return len(overridden), failures, unexplained


def verify(season, week, content=True, quiet=False):
    mp = manifest_path(season, week)
    if not mp.exists():
        print(f"No manifest for {season} week {week} ({mp.name}).")
        print("  Weeks written before step 121 have no pinned inputs -- that gap is")
        print("  expected and is recorded in DECISIONS.")
        return 1, None
    man = json.loads(mp.read_text(encoding="utf-8"))
    pull = man["pull_date"]
    ver = man.get("manifest_version", 1)
    frozen_drift, rolling_drift, rewritten, unverifiable = [], [], [], []
    if not quiet:
        print(f"verifying {season} week {week} against {mp.name} "
              f"(pinned {man['pinned_at_utc']}, manifest v{ver})")
        if ver < 2:
            print("  manifest predates step 122 and carries no class tags; "
                  "classifying by name instead")
    for kind, paths in (("input", input_paths(season, week, pull)),
                        ("output", output_paths(season, week))):
        for k, path in paths.items():
            was = man[f"{kind}s"].get(k)
            if was is None:
                continue
            cls = was.get("class") or (FROZEN if kind == "output" else input_class(k))
            sliced_now = kind == "input" and k in SLICED
            # THE BOUNDARY. A sliced input pinned BEFORE the slice fix carries a
            # whole-file hash of a file designed to grow, so comparing it proves
            # nothing either way. That is a THIRD outcome -- not a pass, not a
            # failure -- and saying so is the honest report.
            if sliced_now and was.get("scope") != SLICE_SCOPE:
                unverifiable.append(
                    (kind, cls, k, "PRE-SLICE whole-file hash on a cumulative "
                                   "file; cannot be hash-verified. See the "
                                   "override content check below."))
                continue
            now = (_stat_sliced(path, season, week) if sliced_now else _stat(path))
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
            elif was["mtime_utc"] != now["mtime_utc"] and not sliced_now:
                # skipped for sliced entries: the FILE's mtime moves whenever a
                # LATER week is appended, which says nothing about this slice.
                rewritten.append((kind, cls, k,
                                  f"rewritten, SAME CONTENT "
                                  f"({was['mtime_utc']} -> {now['mtime_utc']})"))

    # THE SECOND LEVEL OF THE SAME DEFECT (added 2026-12-02). The loop above
    # iterates the CURRENT input_paths()/output_paths() and looks each key up in
    # the manifest, skipping on `was is None`. So it checks what the CODE now
    # thinks the inputs are -- not what the MANIFEST actually recorded. Any
    # entry recorded in a pinned manifest but absent from the current
    # input_paths() was never visited and nothing said so: A GATE COULD BE
    # SILENTLY NARROWED BY A CODE EDIT.
    #
    # This was unreachable until today. Every other key is GENERATED from
    # season, week and the manifest's own stored pull_date, so it always
    # regenerates. FIXTURE_FILES is the first HARDCODED, edit-mutable key in the
    # set -- and a future re-cut that adds the new fixture name and drops the
    # old one would stop verifying the old one in every historical manifest,
    # with no output saying so.
    covered = {"input": set(input_paths(season, week, pull)),
               "output": set(output_paths(season, week))}
    unchecked = []
    for kind in ("input", "output"):
        for k, was in (man.get(f"{kind}s") or {}).items():
            if k in covered[kind]:
                continue
            cls = was.get("class") or (FROZEN if kind == "output"
                                       else input_class(k))
            unchecked.append((kind, cls, k,
                              f"RECORDED BUT NO LONGER CHECKED -- pinned "
                              f"{was['sha256'][:16] if was.get('present') else 'ABSENT'}"
                              f" but the current {kind}_paths() does not "
                              f"generate this key"))

    if not quiet:
        if unchecked:
            print("\n  RECORDED BUT NO LONGER CHECKED -- this is an "
                  "ERROR. The manifest pinned these;")
            print("  the current code does not look at them, so they are "
                  "unguarded.")
            for kind, cls, k, msg in unchecked:
                print(f"    {kind:6s} [{cls[:4]}] {k:46s} {msg}")
        if frozen_drift:
            print("\n  FROZEN DRIFT -- this is an ERROR. An input to an immutable "
                  "log moved.")
            for kind, cls, k, msg in frozen_drift:
                print(f"    {kind:6s} {k:46s} {msg}")
        if rolling_drift:
            print("\n  rolling drift -- INFORMATIONAL. Tuesday's rebuild changes "
                  "these by design.")
            for kind, cls, k, msg in rolling_drift:
                print(f"    {kind:6s} {k:46s} {msg}")
        if rewritten:
            print("\n  rewritten but content-identical:")
            for kind, cls, k, msg in rewritten:
                print(f"    {kind:6s} [{cls[:4]}] {k:46s} {msg}")
        if unverifiable:
            print("\n  UNVERIFIABLE BY HASH -- neither pass nor fail. Stated, not "
                  "swept up.")
            for kind, cls, k, msg in unverifiable:
                print(f"    {kind:6s} [{cls[:4]}] {k:46s} {msg}")

    fails, unexp = [], []
    if content:
        _, fails, unexp = override_content_check(season, week, quiet=quiet)
        if fails:
            frozen_drift = frozen_drift + [("input", FROZEN,
                                            "starters_override.csv", f)
                                           for f in fails]

    if not quiet:
        print(f"\n  frozen drift      : {len(frozen_drift)}   <- sets the exit code")
        print(f"  rolling drift     : {len(rolling_drift)}   (expected after any "
              f"rebuild)")
        print(f"  rewritten, same   : {len(rewritten)}")
        print(f"  unverifiable      : {len(unverifiable)}   (pre-slice cumulative "
              f"entries)")
        print(f"  unexplained       : {len(unexp)}   <- ALSO sets the exit code; "
              f"see the note in verify_all")
        print(f"  unchecked         : {len(unchecked)}   <- ALSO sets the exit "
              f"code; recorded but no longer covered by the code")
    counts = {"frozen": len(frozen_drift), "rolling": len(rolling_drift),
              "rewritten": len(rewritten), "unverifiable": len(unverifiable),
              "unexplained": len(unexp), "unchecked": len(unchecked)}
    # An UNEXPLAINED board disagreement fails too, and the reasoning is worth
    # stating because it is a judgement call rather than an obvious one. For a
    # team with NO override row, the log naming one QB while the rule now names
    # another has exactly two causes: a DELETED override row (tampering with an
    # immutable log's input -- the thing this file exists to catch) or a
    # qb_matrix roll that moved the rule's pick for a past week. The second is
    # possible but should be rare, because a past week's resolution reads only
    # starts STRICTLY BEFORE it. Treating an ambiguous signal as a pass would
    # mean a deleted override row silently clears the gate, which is the one
    # outcome that makes the check pointless. So it fails and asks for a look.
    # If it ever fires from a legitimate roll, that is a DECISIONS event, not a
    # reason to silence it.
    # UNCHECKED SETS THE EXIT CODE, on the same reasoning as unexplained:
    # treating it as a pass means an edit can quietly retire a gate, which is
    # the one outcome that makes the whole check pointless. The cost is that
    # RETIRING AN INPUT IS NOW DELIBERATE WORK -- input_paths() has to keep
    # generating the key as a tombstone even after the file stops being used.
    # That is not a new burden: a pinned input that is deleted from disk already
    # fails as a presence change, so immutability already required keeping these
    # files and paths around. Entries recorded as ABSENT are included too,
    # because their absence is itself verified today (an absent-pinned input
    # that reappears is reported as a presence change), so dropping such a key
    # would lose a real check rather than a vacuous one.
    return (1 if (frozen_drift or unexp or unchecked) else 0), counts


def verify_all(season, content=True):
    """Verify EVERY week that has a manifest, not just the one just written.

    WHY (added 2026-12-02). The week-11 manifest went into frozen drift on
    2026-11-25 when the week-12 overrides were appended, and it survived a full
    week undetected -- because the only week ever checked was the one just
    written. A gate that is only ever pointed at the newest row is not a gate on
    the archive; it is a gate on the newest row. This is cheap (a few hashes per
    week) and it is what makes the guarantee mean anything.
    """
    weeks = sorted(int(m.name.split("_w")[1][:2])
                   for m in PRED.glob(f"{season}_w*_input_manifest.json"))
    if not weeks:
        print(f"No manifests found for {season}.")
        return 1
    print(f"verifying ALL {len(weeks)} pinned week(s) for {season}: {weeks}\n")
    print(f"  {'week':>4s}  {'frozen':>6s} {'rolling':>7s} {'rewrit':>6s} "
          f"{'unverif':>7s} {'unexpl':>6s} {'unchkd':>6s}   verdict")
    bad = []
    for w in weeks:
        rc, c = verify(season, w, content=content, quiet=True)
        if c is None:
            print(f"  {w:>4d}  {'-':>6s} {'-':>7s} {'-':>6s} {'-':>7s} "
                  f"{'-':>6s} {'-':>6s}   NO MANIFEST")
            bad.append(w)
            continue
        if c["frozen"]:
            verdict = "FROZEN DRIFT"
        elif c["unchecked"]:
            verdict = "RECORDED BUT NO LONGER CHECKED"
        elif c["unexplained"]:
            verdict = "UNEXPLAINED BOARD DISAGREEMENT"
        elif c["unverifiable"]:
            verdict = "ok (some unverifiable by hash)"
        else:
            verdict = "ok"
        print(f"  {w:>4d}  {c['frozen']:>6d} {c['rolling']:>7d} "
              f"{c['rewritten']:>6d} {c['unverifiable']:>7d} "
              f"{c['unexplained']:>6d} {c['unchecked']:>6d}   {verdict}")
        if c["frozen"] or c["unexplained"] or c["unchecked"]:
            bad.append(w)
    print()
    if bad:
        print(f"  FAIL: {len(bad)} week(s) need attention: {bad}")
        print(f"  Re-run with --week N --verify for the per-input detail.")
        return 1
    print(f"  OK: no frozen drift, nothing unexplained, and every recorded "
          f"entry still checked, in all {len(weeks)} pinned week(s).")
    nunv = "some entries are unverifiable by hash (pre-slice cumulative files)"
    print(f"  Note: {nunv} -- those weeks rest on the override content check.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, default=None)
    ap.add_argument("--pull-date", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-all", action="store_true",
                    help="verify EVERY week that has a manifest (Tuesday "
                         "pre-flight); exits 1 if any week shows frozen drift")
    ap.add_argument("--no-content-check", action="store_true",
                    help="skip the override content check (hash comparison only)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.verify_all:
        raise SystemExit(verify_all(a.season, content=not a.no_content_check))
    if a.week is None:
        ap.error("--week is required unless --verify-all is given")
    if a.verify:
        raise SystemExit(verify(a.season, a.week,
                                content=not a.no_content_check)[0])
    if not a.pull_date:
        ap.error("--pull-date is required when pinning")
    raise SystemExit(0 if pin(a.season, a.week, a.pull_date, a.force) else 1)


if __name__ == "__main__":
    main()
