"""Re-derive every stored prop consensus from its frozen raw payloads, under the
CURRENT consensus_prop_lines, and confirm it reproduces exactly.

    venv\\Scripts\\python.exe scripts\\verify_consensus_reproduction.py [--season 2026]

The measurement DECISIONS rows 99 and 105 pre-registered on 2026-11-25 ("re-run
after the change to confirm weeks 2 to 12 still reproduce"), made durable here
when the per-book median moved into src/ingestion/odds.py (2026-12-23).

READ-ONLY. For each consensus_props_{season}_wNN_{pull}.parquet it re-parses
props_raw_{event}_{pull}.json for every event the file covers, recomputes the
consensus, and checks:

  weeks whose file has NO line_rowmedian (written by the old all-rows code,
  weeks 2-12): new line_rowmedian == stored line exactly (the old form still
  reproduces), and every other column matches; the per-book line is compared
  with it and every row where the forms differ is listed.

  weeks whose file HAS line_rowmedian (weeks 13-15, written by a scratchpad
  driver applying the per-book form): the whole frame must be equal.

Exit 0 if every week reproduces, 1 otherwise. Re-run it whenever
consensus_prop_lines or parse_event_props changes.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.odds import consensus_prop_lines, parse_event_props  # noqa: E402

ODDS = ROOT / "data" / "raw" / "odds"
KEY = ["market", "book_name"]


def _frames_equal(a, b):
    """Exact equality, NaN == NaN, column by column; returns differing columns."""
    bad = []
    for c in a.columns:
        x, y = a[c], b[c]
        same = (x == y) | (x.isna() & y.isna())
        if not bool(same.all()):
            bad.append(c)
    return bad


def check_week(path):
    m = re.match(r"consensus_props_(\d{4})_w(\d{2})_(\d{4}-\d{2}-\d{2})\.parquet", path.name)
    season, week, pull = int(m.group(1)), int(m.group(2)), m.group(3)
    stored = pd.read_parquet(path)
    frames, missing = [], []
    for eid in sorted(stored.event_id.unique()):
        raw_path = ODDS / f"props_raw_{eid}_{pull}.json"
        if not raw_path.exists():
            missing.append(raw_path.name)
            continue
        df = parse_event_props(json.loads(raw_path.read_text(encoding="utf-8")))
        if df is not None and not df.empty:
            frames.append(df)
    out = {"week": week, "pull": pull, "rows": len(stored), "problems": [], "differ": []}
    if missing:
        out["problems"].append(f"missing raw payloads: {missing}")
        return out
    props = pd.concat(frames, ignore_index=True)
    new = consensus_prop_lines(props)
    out["raw_rows"] = len(props)
    nl = props.groupby(["market", "book_name", "bookmaker"])["line"].nunique()
    out["ladders"] = int((nl > 1).sum())
    s = stored.sort_values(KEY).reset_index(drop=True)
    n = new.sort_values(KEY).reset_index(drop=True)
    if len(s) != len(n) or not (s[KEY].values == n[KEY].values).all():
        out["problems"].append(f"row sets differ: stored {len(s)} vs new {len(n)}")
        return out
    if "line_rowmedian" in s.columns:
        out["mode"] = "full frame (per-book file)"
        if list(s.columns) != list(n.columns):
            out["problems"].append(f"column order {list(s.columns)} vs {list(n.columns)}")
        bad = _frames_equal(s[n.columns], n)
        if bad:
            out["problems"].append(f"columns differ: {bad}")
    else:
        out["mode"] = "old all-rows file"
        old = n.drop(columns="line").rename(columns={"line_rowmedian": "line"})
        bad = _frames_equal(s, old[s.columns])
        if bad:
            out["problems"].append(f"old form does not reproduce on columns {bad}")
    d = n[n.line != n.line_rowmedian]
    out["differ"] = [(r.market, r.book_name, r.n_books, r.line_rowmedian, r.line)
                     for r in d.itertuples()]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--season", type=int, default=2026)
    args = ap.parse_args(argv)
    files = sorted(ODDS.glob(f"consensus_props_{args.season}_w*_*.parquet"))
    if not files:
        print(f"no consensus files for {args.season}")
        return 1
    print(f"  {'wk':>3s} {'pull':<10s} {'rows':>5s} {'raw':>6s} {'ladders':>7s} "
          f"{'differ':>6s}  {'mode':<27s} result")
    fails, tot_rows, tot_diff = [], 0, 0
    for f in files:
        r = check_week(f)
        tot_rows += r["rows"]
        tot_diff += len(r["differ"])
        ok = not r["problems"]
        print(f"  {r['week']:>3d} {r['pull']:<10s} {r['rows']:>5d} {r.get('raw_rows', 0):>6d} "
              f"{r.get('ladders', 0):>7d} {len(r['differ']):>6d}  {r.get('mode', '-'):<27s} "
              f"{'REPRODUCES' if ok else 'FAIL: ' + '; '.join(r['problems'])}")
        for mk, bn, nb, rowmed, perbook in r["differ"]:
            print(f"        forms differ: {mk} {bn} n_books {nb} all-rows {rowmed} per-book {perbook}")
        if not ok:
            fails.append(r["week"])
    print(f"\n  {len(files)} week(s), {tot_rows} consensus rows, forms differ on {tot_diff}")
    if fails:
        print(f"FAIL: week(s) {fails} do not reproduce")
        return 1
    print("OK: every stored consensus reproduces exactly from its frozen raw payloads.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
