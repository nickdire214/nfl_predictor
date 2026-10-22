"""Build a pinned events fixture from saved Odds API payloads. ZERO API CREDITS.

WHY THIS EXISTS (step 106). The three scripts/test_2026wk1_*.py chain tests
called the live fetch_events() endpoint to recover event_id -> (season, week)
for lines_to_overrides(..., 2026, 1). fetch_events() returns only UPCOMING
events, so once 2026 week 1 was played the feed no longer contained it and the
step-75 season/week guard correctly raised:

    ValueError: lines_to_overrides: no events for 2026 week 1 in matched_events
                (28 rows in, spanning [(2026, 7), (2026, 8)]).

The guard is right; the tests were wall-clock dependent. This script pins the
feed to a snapshot so those tests are reproducible forever.

SOURCE. data/raw/odds/props_raw_<event_id>_<date>.json are the raw per-event
payloads saved by fetch_event_props(save_raw=True). Each carries exactly the
four fields fetch_events() reads -- id, commence_time, home_team, away_team --
so a faithful events frame can be rebuilt from them with no new API call:

    2026-09-09 batch: 16 payloads, all 2026 week 1   (the week-1 open pull)
    2026-09-17 batch: 16 payloads, all 2026 week 2   (the week-2 open pull)

Both batches are used, giving a 32-event two-week feed. That matters: a real
fetch_events() return spans two weeks (it returned 28 events across weeks 7-8
on 2026-10-21), so a single-week fixture would stop exercising the step-75
week FILTER -- the behaviour the tests' own comment points at. With both
batches, lines_to_overrides still filters 32 -> 16 exactly as it did live.

FIDELITY. The row construction below is copied from fetch_events() so the
fixture is byte-comparable to what the live call produced: same column names
and order, same TEAM_NAME_MAP abbreviation mapping, same tz-aware
commence_time, same ET-date gameday_et. Only the transport differs.

Run with the venv's python:
    venv\\Scripts\\python.exe scripts\\build_events_fixture.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.odds import ET_ZONE, TEAM_NAME_MAP

ODDS_DIR = PROJECT_ROOT / "data" / "raw" / "odds"
OUT_PATH = ODDS_DIR / "events_2026wk1wk2_pinned.parquet"

# The two saved pull dates that together cover 2026 weeks 1 and 2.
SOURCE_DATES = ("2026-09-09", "2026-09-17")


def main():
    paths = []
    for d in SOURCE_DATES:
        found = sorted(ODDS_DIR.glob(f"props_raw_*_{d}.json"))
        print(f"  {d}: {len(found)} payload(s)")
        paths.extend(found)

    if not paths:
        raise SystemExit(
            f"No props_raw payloads found for {SOURCE_DATES} in {ODDS_DIR}. "
            f"Nothing to build the fixture from -- refusing to fabricate one."
        )

    rows, seen = [], set()
    for p in paths:
        e = json.load(open(p, encoding="utf-8"))
        if e["id"] in seen:
            continue
        seen.add(e["id"])
        # --- identical to fetch_events() ---------------------------------
        commence_time = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        gameday_et = commence_time.astimezone(ET_ZONE).date()
        rows.append({
            "event_id": e["id"],
            "commence_time": commence_time,
            "home_team_full": e["home_team"],
            "away_team_full": e["away_team"],
            "home_team": TEAM_NAME_MAP.get(e["home_team"]),
            "away_team": TEAM_NAME_MAP.get(e["away_team"]),
            "gameday_et": gameday_et,
        })
        # -----------------------------------------------------------------

    events = pd.DataFrame(rows).sort_values("commence_time").reset_index(drop=True)

    print(f"\nevents built: {len(events)}")
    print(f"  distinct event_id : {events['event_id'].nunique()}")
    print(f"  unmapped home abbr: {int(events['home_team'].isna().sum())}")
    print(f"  unmapped away abbr: {int(events['away_team'].isna().sum())}")
    print(f"  gameday_et range  : {events['gameday_et'].min()} .. "
          f"{events['gameday_et'].max()}")
    print(f"  columns           : {list(events.columns)}")

    events.to_parquet(OUT_PATH)
    print(f"\nsaved: {OUT_PATH}")
    print("ZERO API credits used -- every field came from payloads already on disk.")


if __name__ == "__main__":
    main()
