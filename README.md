# NFL Predictor

A pipeline for predicting NFL player prop outcomes by ingesting player
statistics, sportsbook odds, injury reports, weather data, and snap counts,
transforming them into model-ready features, and training/evaluating
prediction models against those props.

**Three markets are predicted, all of them yardage:** QB passing yards,
receiving yards, and RB rushing yards. Receptions and touchdowns are **not**
predicted markets. Touchdowns do appear as *features* —
`passing_tds_l3`/`_l8`/`_std` are model inputs — but no touchdown prop is
projected or graded.

**On weather:** `temp`, `wind` and `is_dome` are genuine model features, taken
from the schedule rather than from a dedicated weather feed. One caveat a
reader should have up front: nflverse populates weather only for games already
played, so every *forward-looking* prediction takes a serve-time fill of
`temp=70, wind=0`. For 2026 that fill applies from week 5 onward, and it is
not neutral — it adds a fixed, measured **+6.76 yards** to every forward QB
prediction. See §4.1 of `RUNBOOK.md` before reading a QB edge.

## Setup (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then put your real key in `.env`. There is exactly one: `ODDS_API_KEY`, for
[The Odds API](https://the-odds-api.com/). `.env` is gitignored and must never
be committed; `.env.example` is the template and holds no secret.

The dashboard additionally needs `flask`, which is in `requirements.txt`.

## First run, from a clone

The order matters, and the reason is next to each step. `data/` and `models/`
ship as empty skeletons — **no data and no fitted artifacts are in the repo** —
so a fork trains its own before it can predict. Taken from `RUNBOOK.md`; that
file is the authority and goes into far more detail.

```
REM 1. Raw data first. Needs no API key. Everything below reads what this writes,
REM    including the odds pull, which loads schedules.parquet before it ever
REM    calls the API -- start here or you get a FileNotFoundError that looks
REM    like a broken repo.
venv\Scripts\python.exe -m src.ingestion.stats
venv\Scripts\python.exe -m src.ingestion.injuries

REM 2. Feature matrices, built from the raw layer.
venv\Scripts\python.exe -m src.features.engineer
venv\Scripts\python.exe -m src.features.receiving
venv\Scripts\python.exe -m src.features.rushing

REM 3. Fitted artifacts. NOT in the repo. Season-static by design -- built
REM    once, not weekly. The receiving/rushing runners LOAD their models, and
REM    the QB runner loads qb_residual_pool.npy for its intervals while
REM    refitting its point model inline each week, so skipping this step fails
REM    at step 5 on a missing .pkl/.npy.
venv\Scripts\python.exe -m src.models.train
venv\Scripts\python.exe scripts\build_residual_pool.py
venv\Scripts\python.exe -m src.models.train_receiving
venv\Scripts\python.exe scripts\build_receiving_prob_artifacts.py
venv\Scripts\python.exe scripts\build_rushing_prob_artifacts.py

REM 4. Sportsbook lines. THIS is the step that needs ODDS_API_KEY.
venv\Scripts\python.exe -m src.ingestion.odds --season YYYY --week N

REM 5. Predict. Writes immutable logs to data/predictions/, so a non-canonical
REM    run must carry --label.
venv\Scripts\python.exe -m src.models.predict           --season YYYY --week N
venv\Scripts\python.exe -m src.models.predict_receiving --season YYYY --week N
venv\Scripts\python.exe -m src.models.predict_rushing   --season YYYY --week N
```

Steps 1–3 are one-time setup. The recurring weekly cadence — snapshot, ingest,
rebuild, diff, grade on Tuesday; lines, props, predict on Wednesday — is
`RUNBOOK.md` §2.

## Note on the virtual environment

The `venv/` directory is not portable between machines. If you transfer this
project to a different machine, delete any existing `venv/` and repeat the
setup steps above to create a fresh virtual environment.
