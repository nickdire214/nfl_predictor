# RUNBOOK

Operational manual for the NFL player-prop prediction system.

> **Note (2026-08-11):** this file did not exist and was created at step 56. Its
> structure is a reconstruction from `DECISIONS.md` and the code, not a restored
> original. Section numbering is new. `DECISIONS.md` remains the authoritative
> record of what was built and why.
>
> **Amended 2026-08-27 (steps 57–62):** prop-pull mechanics are now real rather
> than forward-looking (§2.1), roster review rewritten after the step-61 roster
> fix (§5), known coverage gaps added (§8), current state added (§9).

Environment: Windows. Run everything through the venv:

```
venv\Scripts\python.exe -m <module> [args]
```

---

## 1. The three markets

| Market | Point estimate | Distribution / `prob_over` | Runner | Grader |
| --- | --- | --- | --- | --- |
| QB passing yards | Ridge + `RollingCalibrator(n0=150)` | pooled empirical residual CDF | `src.models.predict` | `src.models.evaluate` |
| Receiving yards | Ridge + `RollingCalibrator(n0=150)` | position × prediction-conditional sigma + z-pool | `src.models.predict_receiving` | `src.models.evaluate_receiving` |
| RB rushing yards | calibrated Ridge (**headline**) | **static quantile models** (q05…q95) | `src.models.predict_rushing` | `src.models.evaluate_rushing` |

Rushing is **hybrid**: `pred_rushing_yards` (Ridge) and `q50` (quantile model) are
two distinct estimators, deliberately both surfaced and named by source. See §5.

---

## 2. Weekly cadence

### Tuesday — rebuild features, then grade last week

Snapshot, refresh, rebuild, diff, **then** grade. Grading is LAST. Read the
note below before changing that order.

```
REM 0. PRE-FLIGHT: verify EVERY pinned week, not just last week's (step 134).
REM    Exits 1 on frozen drift or an unexplained board disagreement in ANY week.
REM    Run it FIRST -- before the ingest, while the matrices still match what
REM    was pinned, so rolling drift is zero and the output is quiet.
REM    Also covers data\test_fixtures\ as a FROZEN manifest entry (from week 14 on).
venv\Scripts\python.exe scripts\pin_canonical_inputs.py --season YYYY --verify-all

REM 1. SNAPSHOT features AND raw BEFORE re-ingesting (see note below)
REM    NAMING: taken BEFORE this week's ingest, so data\_feature_backups\D\ holds
REM    the state the most recent rebuild BEFORE D produced, NOT D's own rebuild.
mkdir data\_feature_backups\YYYY-MM-DD\features
mkdir data\_feature_backups\YYYY-MM-DD\raw
copy data\features\*.parquet data\_feature_backups\YYYY-MM-DD\features\
copy data\raw\*.parquet      data\_feature_backups\YYYY-MM-DD\raw\

REM 2. Refresh raw data
venv\Scripts\python.exe -m src.ingestion.stats
venv\Scripts\python.exe -m src.ingestion.injuries

REM 3. Rebuild feature matrices
venv\Scripts\python.exe -m src.features.engineer
venv\Scripts\python.exe -m src.features.receiving
venv\Scripts\python.exe -m src.features.rushing

REM 4. Diff against the snapshot — confirm the refresh was purely additive
venv\Scripts\python.exe scripts\diff_snapshot.py --date YYYY-MM-DD

REM 4b. Artifact staleness audit — exits 1 on an undocumented rebuild (step 109)
venv\Scripts\python.exe scripts\check_artifact_staleness.py

REM 4c. Quantify any drift the diff found, and update the ledger (step 113)
venv\Scripts\python.exe scripts\drift_ledger.py --date YYYY-MM-DD
venv\Scripts\python.exe scripts\drift_ledger.py --ledger

REM 5. Grade the completed week (all three markets) — LAST, see note below
REM     PRE-SEASON: skip — there is nothing to grade before week 1 is played.
venv\Scripts\python.exe -m src.models.evaluate           --season YYYY --week N
venv\Scripts\python.exe -m src.models.evaluate_receiving --season YYYY --week N
venv\Scripts\python.exe -m src.models.evaluate_rushing   --season YYYY --week N

REM 4d. Refresh the §4.1 band figures from the new grades (step 128).
REM     Numbered 4d, placed here: it READS what step 5 just wrote.
venv\Scripts\python.exe scripts\refresh_band_figures.py --season YYYY
```

**Why grading is LAST, and must not be moved back to first (corrected
2026-09-15, step 88).** This section previously ordered grading *first*, on the
reasoning that "graders read the canonical prediction logs, which the rebuild
does not touch". That statement is true, and it is not the point. What the
graders also read is the **actuals** — and the actuals for the week just played
arrive in step 2, the ingestion. Run in the old order, grading week N executes
against a raw layer whose most recent week is N-1: there is nothing to join to,
and **every row comes back ungraded**.

The prediction logs being untouched by the rebuild means the two halves of the
cadence are safely independent, which is why grading can sit anywhere *after*
ingestion. It does not mean grading can precede the arrival of the data it
grades. The original note reasoned about the wrong input.

This survived undetected until the first live grading run (2026 wk1, step 87)
because every prior grading run was a **replay of a completed season**, where
the actuals were already on disk before the module was ever invoked. A replay
cannot detect an ordering bug of this kind; only a live week can. If you are
tempted to "correct" grading back to the top of the list, check whether the week
you want to grade is present in `data/raw/player_stats.parquet` first — that,
not the integrity of the prediction logs, is the binding constraint.

**Step 4 is not optional either.** The diff is what converts "the refresh
probably just appended this week" into a checked fact. `scripts/diff_snapshot.py`
compares by natural key rather than row count (a count cannot tell 10 added from
15 added and 5 dropped), reports which season/week the added rows belong to, and
checks every shared row for value drift. Read its VERDICT block before doing
anything downstream.

**Step 4c, and why it exists (added 2026-11-04, step 113).** `scripts/diff_snapshot.py`
answers *did anything drift*; `scripts/drift_ledger.py` answers *how much, in what, and
what does it do to the features the model actually reads*. For each drifted raw column it
reports rows affected, mean and max absolute change, whether the column is a
**FEATURE_COLS parent** (i.e. whether its `_l3`/`_l8`/`_std` derivatives are model inputs),
and the implied forward effect on an 8-game window — the per-row change divided by the
window length. `--ledger` reconstructs the whole series by diffing adjacent full snapshots,
which bracket exactly one rebuild each, because a snapshot is taken before its own run's
ingest and nothing in the Wednesday sequence touches a matrix.

Two reasons this is not decoration. First, the *week-8* drift could not be cleared the way
the week-7 one was: every drifted raw column was a FEATURE_COLS parent, so safety had to be
established by sweeping the 70 rolling columns directly rather than by reasoning about
parents. The sweep is now a printed number instead of an ad-hoc check. Second, "third
consecutive week of drift" turned out to be wrong when checked — it was two, because the
week-6 grading run was clean. `--ledger` makes that a looked-up fact rather than a
remembered one.

**Step 4d, and why a living reference needs a refresh step (added 2026-11-24,
step 128).** §4.1 holds the three settled constraints the edge-threshold work
opens at, and every figure in it is a *pooled reading over the graded weeks*.
That makes it correct when written and progressively wrong afterwards: the
0.6–0.7 band moved from n=186 / gap −0.1569 to n=207 / gap −0.1520 in a single
week, and both band-test values changed (omnibus 5.3446 on 8 df → 5.4960 on 9,
Cochran–Armitage 0.5273 → 0.1716). Left alone for a season it would still *look*
authoritative while being badly wrong, which is §4.1's own failure mode in a new
form — the section exists so settled measurements are not rediscovered, and a
stale settled measurement is worse than none.

`scripts/refresh_band_figures.py` recomputes the pooled band table, both test
statistics, and the week count, and rewrites exactly those numbers in §4.1
in place. It changes **nothing else** in the section: the three constraints, the
interpretation, the two reporting bars and the weather and thin-form items are
untouched. It runs **after** step 5, because it reads the grades that step 5
writes. §4.1 carries a `Last refreshed` line; if it disagrees with the graded
weeks, the figures are stale and must be recomputed before being quoted.

Two defects in this step as first written, recorded because of where they
were. It was added **above** step 5 carrying the comment `run AFTER step 5`,
and its command line was left **commented out** so it did not match the form
of every other step in the block. Both are the same failure this step exists
to prevent, one level up: a correctness requirement enforced by a comment
rather than by position is a reference that looks authoritative and is wrong
the first time someone copy-pastes the block, and a commented-out command in a
list of live commands silently does nothing. The step that guards §4.1 against
drifting into confident wrongness had itself been written that way. Fixed
2026-11-24: the command is live and the step sits after step 5's three
graders, where its ordering requirement is structural instead of advisory.

**The principle this step establishes (added 2026-12-02, after step 4d's first
live run).** **§4.1 carries only figures step 4d maintains. Everything else
points to a dated `DECISIONS.md` row.**

Step 4d's first live run moved all 17 figures and advanced the stamp, exactly as
intended — and in doing so it exposed a sentence it does *not* maintain. A
per-market caveat added to item 1 on 2026-11-26 shipped with its own figures
(a rushing band gap, a QB cell count) measured over ten graded weeks. One
refresh later the item around those figures read eleven weeks while the caveat
still read ten, and nothing in the file said so. **That is §4.1's own failure
mode occurring inside the sentence added to warn about it**, which is the second
time this step's subject matter has recurred one level up (the first being the
`run AFTER step 5` comment above).

The fix is a **principle, not another anchor**: adding the caveat's numbers to
the refresher's substitution list would have worked and would have been wrong,
because it grows the 17 anchors every time a sentence gains a figure, and each
anchor is a uniqueness constraint that the refresher's refuse-to-partially-apply
guarantee rests on. The caveat was rewritten with **no figures at all**, stating
only the qualitative claim and citing the dated rows that hold the tables.

**The asymmetry that makes this the right rule: a dated row going out of date is
a historical record; a reference section going out of date is a trap.** A
DECISIONS row is a claim about what was measured on a stated day and stays true
forever. §4.1 is a claim about what is *currently* known, read by someone who
wants a number they can use — so an unmaintained figure there is not merely old,
it is actively misleading, and it is most misleading precisely where it looks
most authoritative. Before adding any figure to §4.1, either make step 4d
maintain it or move it to a dated row and cite that row.

**Step 0, the pre-flight, and why it verifies EVERY week (added 2026-12-02,
step 134).** The manifest check used to be pointed at the week just written,
and only at that week. On 2026-11-25 appending the week-12 overrides put the
**week-11** manifest into frozen drift, and **it survived a full week
undetected** — not because the check was broken but because nothing ever ran it
against week 11 again. A gate aimed only at the newest row is not a gate on the
archive; it is a gate on the newest row. `--verify-all` walks every
`{season}_w*_input_manifest.json`, prints one line per week with its
frozen/rolling/rewritten/unverifiable/unexplained counts, and **exits 1 if any
week shows frozen drift or an unexplained board disagreement.** It costs a few
hashes per week.

**Run it before the ingest.** After step 2 the three feature matrices have
moved, so every pinned week reports three rolling-drift entries — expected, but
it turns a quiet check into a wall of noise, which is how a check stops being
read. Before the ingest the whole table should be zeros apart from
`unverifiable`.

**`unverifiable` is a third outcome, not a pass and not a failure.** The two
override CSVs are cumulative and append-only, keyed by `(season, week)`. Through
week 13 they were pinned as **whole-file** hashes, so those entries can never be
hash-verified again — the file has legitimately grown. From **week 14** the
manifest pins the **week slice** instead, which is what `resolve_starters` and
`_apply_roster_override` actually read. Error semantics are unchanged: a sliced
entry stays `frozen`, and editing, deleting or reordering that week's own rows
still fails. For weeks 11–13 the check that still works is the **override
content check**, which re-runs `resolve_starters` against the live CSV and
compares its answer to the `qb_name` the immutable log recorded — weaker than a
hash, QB-market only, and the strongest thing still available there.

**Step 4b, and why it exists (added 2026-10-22, step 109).** `scripts/check_artifact_staleness.py`
compares every `models/` artifact mtime against a ledger of the DECISIONS row that
documents its most recent rebuild, and **exits 1** if a file is newer than its
ledger date or is missing from the ledger entirely. The rule below -- rebuild
artifacts only on a deliberate decision **and log it** -- was skipped on
2026-09-07, when four artifacts were rebuilt during the pre-season reingestion
with no DECISIONS row. Nothing failed loudly; what failed quietly is that the
2025 Ridge-q50 reference values in `scripts/test_2026wk1_rushing_predictions.py`
went on describing a q50 estimator that no longer existed, and 81 days later a
diagnostic read a real 2026-vs-2025 difference out of what was purely an
artifact-version mismatch (steps 107-108). A stale **descriptive** value buys a
wrong inference; a stale **gate** would mean a test returning verdicts against
the wrong bar, which is worse. **When you rebuild an artifact, log it in
DECISIONS.md and bump the ledger in the same commit** -- the check is what makes
forgetting cost a red Tuesday instead of a silent month.

**Why the snapshot (step 1) is not optional.** An nflverse refresh can silently
change *historical* values, not just append new ones. After the August 2026
refresh the rushing quantile artifacts moved (crossing rate 5.12% → 5.80% at an
identical row count and identical spine membership) and we could not isolate the
cause: 2025 values were verified unchanged, so the drift originated somewhere in
2021–24 — but no pre-refresh matrix survived to diff against, because `/data/` is
gitignored and the rebuild had already overwritten it. A dated copy costs seconds
and makes that diff possible. Keep at least the last two.

Backups live in `data/_feature_backups/` — a **sibling** of `data/features/`, not
inside it, so nothing that globs the features directory can pick them up.

Proven in the 2026-08-27 dry run: the snapshot diff caught receiving 30,574 →
30,575 (one added row, Jacoby Jones WAS 2025 wk11, from a refreshed crosswalk),
confirmed purely additive with 0 rows lost and QB/rushing unchanged — in seconds,
and with certainty rather than inference.

**Why `data/raw/` is snapshotted too (added 2026-09-07).** The original snapshot
step copied only `data/features/`, on the assumption that the matrices are where
change shows up. On 2026-09-07 that assumption failed in the other direction:
all three matrices came back **byte-identical** — 0 rows added, 0 removed, 0
changed values — while `players.parquet` was the file that had actually moved,
and it drove **87 players off the receiving and rushing boards** as camp cuts
flipped their `status` out of `{ACT, PUP}` (receiving 412 → 350, rushing
111 → 92; DEV 65, RES 10, RSR 10, EXE 1, including Josh Jacobs GB and Isiah
Pacheco DET). Because `/data/` is gitignored and the ingestion had already
overwritten it, there was no pre-ingestion `players.parquet` to diff — the 87
drops had to be reconstructed *indirectly* from the before/after board outputs.
That works, but it is inference rather than a diff, and it only worked because
labeled board logs from the prior run happened to still be on disk. The matrices
are the thing that changes rarely; the raw layer is the thing that changes
weekly, and it is what roster resolution actually reads.

Snapshots go in `features/` and `raw/` subfolders of the dated directory so a
diff script knows which side of the pipeline it is looking at.

**Size cost, so the habit does not get quietly abandoned.** `data/raw/` is
roughly 8 MB and `data/features/` roughly 6 MB, so a dated snapshot of both runs
about **14 MB**. At one per week that is **~250 MB across a season** — cheap
against a single un-diagnosable drift, but large enough to notice if it is never
pruned. **Old snapshots can be deleted once that week's diff has been read** —
the value is entirely in the comparison, not in the archive. Keep at least the
last two (§2 rule above).

**Watch the spine builders' output during step 2** — see §6 (label audit).

Artifact rebuilds are **not** part of the weekly cadence. The receiving sigma
table / z-pool and the rushing quantile models are season-static by design; the
point models and calibrators absorb new games each week on their own. Rebuild
artifacts only on a deliberate decision (and log it):

```
venv\Scripts\python.exe -m src.models.train_receiving
venv\Scripts\python.exe scripts\build_receiving_prob_artifacts.py
venv\Scripts\python.exe scripts\build_rushing_prob_artifacts.py
```

### Wednesday — game lines, then props, then predict

Three stages, preceded by one free local capture. Game lines feed
`line_overrides` (game-script features); player props feed the runners' `lines=`
parameter (`prob_over`). They are separate pulls with very different costs — see
§2.1.

```
REM 0. Record the nflverse QB designation BEFORE kickoff (free, local; from wk10)
venv\Scripts\python.exe scripts\capture_designations.py --season YYYY --week N

REM 1. Game lines: events + spreads/totals (2 credits per snapshot)
venv\Scripts\python.exe -m src.ingestion.odds

REM 2. Player props + predictions — see §2.1 (no CLI; driven from Python)

REM 3. If skipping props, predict without prob_over:
venv\Scripts\python.exe -m src.models.predict           --season YYYY --week N
venv\Scripts\python.exe -m src.models.predict_receiving --season YYYY --week N
venv\Scripts\python.exe -m src.models.predict_rushing   --season YYYY --week N

REM 4. PIN THE INPUTS, in the same step as the runners (step 121)
venv\Scripts\python.exe scripts\pin_canonical_inputs.py --season YYYY --week N --pull-date YYYY-MM-DD
```

**Step 4, and why the outputs alone were not enough (added 2026-11-18, step 121).**
The prediction logs are immutable; their *inputs* were not. The 2026 week-11 logs
were written at 15:40-15:41 from `resolved_props_2026_w11_2026-11-18.parquet`, and
at 16:24 a diagnostic re-ran the resolve driver to check an unrelated change to a
report annotation — which **rewrote that artifact**. Its pre-rewrite bytes had
never been hashed, so "the content is identical" became an assertion that can
never be checked. In that instance it was almost certainly true (all 163 lines the
logs consumed reproduce exactly from the current table), but *almost certainly* is
not the standard the immutability rule exists to provide.

`scripts/pin_canonical_inputs.py` writes `{season}_w{NN}_input_manifest.json`
beside the logs, recording size, mtime and sha256 for each input it pins —
resolved and consensus props, game lines, the matched-events table, both
override CSVs, and all three feature matrices — plus the three outputs.

**What is pinned and what is not (corrected 2026-12-19).** This paragraph used to
say the manifest covers "every input the write consumed". It did not. A runtime
trace of all three runners shows they also read nine files directly, **none of
which was pinned through week 15**: `data/raw/schedules.parquet`,
`player_stats.parquet`, `players.parquet` and `snap_counts.parquet` (the target
week's features, names and the roster filter come from the raw layer at
prediction time, not from the matrices), and `models/qb_residual_pool.npy`,
`receiving_yards_ridge.pkl`, `receiving_sigma_table.parquet`,
`receiving_z_pool.npy` and `rushing_quantile_models.pkl`. **From week 16 all nine
are pinned as ROLLING** — provenance, not a gate: the raw files change by design
every Tuesday, and model changes are gated by step 4b, not here. Older manifests
simply lack the keys, so weeks 11–15 are unaffected. Never pinned, because never
read at write time: `injuries.parquet` (matrix build only) and
`qb_passing_yards_ridge.pkl` (loaded by nothing). See the 2026-12-19
`DECISIONS.md` rows.

Missing inputs are recorded as **absent** rather than skipped, so a manifest is
never silently partial. Re-pinning an existing manifest is **refused**: it is as
immutable as the logs it describes. `--verify` re-hashes and reports drift, which
is what makes a later rewrite *detectable* rather than arguable, and it
distinguishes "content changed" from "rewritten, same content".

> A diagnostic re-run must never be able to silently alter an input to an
> immutable log. Weeks before 11 have no manifest; that gap is expected.

> **`-m src.ingestion.odds` takes `--season`/`--week` (fixed 2026-11-25, step 130).**
> It saves to `game_lines_{season}wk{week}_open.parquet`, which is exactly the
> name the input manifest looks for, and its summary filters on the requested
> week. With neither flag it **derives** the target week as the earliest matched
> scheduled week, i.e. the one about to be played; `--label` overrides the name
> entirely for non-canonical runs.
>
> Previously `main()` hardcoded the label `2026wk1_test_{today}` and a
> 2026-week-1 summary filter, flagged 2026-08-27 and left unfixed because a
> hand-rename was cosmetic. **The manifest changed that cost**: an input pinned
> by filename is either there under the right name or is recorded as *absent*,
> so the mislabel decided whether the week's game lines were pinned at all. See
> the 2026-11-25 DECISIONS row.

**Step 0, and why it is first (added 2026-11-11, step 116).**
`scripts/capture_designations.py` writes one dated CSV per week recording each
team's `home_qb_name`/`away_qb_name` designation **as it reads at pull time**,
beside the starter `resolve_starters` names, with an `agrees` flag.

It runs first because it is free, reads only local files, and must happen before
kickoff. **nflverse back-fills the designation columns with the actual starter
after a game is played**, so reading them afterwards measures almost nothing: in
2026 week 9 the designation scored 30 of 30 against actuals, which is close to a
tautology. Through week 9 we held exactly **n=3** genuinely pre-game observations
(wk09 SEA / CLE / PHI), and only because they surfaced incidentally from a bug.
Week 10's capture alone added **5 pre-game disagreements**, so the series
overtakes the accidental sample in its first week.

The script **refuses (exit 1)** to capture a week already present in
`player_stats.parquet`, and refuses to overwrite an existing capture. A
back-filled row would silently poison the one series the file exists to create,
and a poisoned row is worse than a missing one because it reads as evidence.
`--series` grades every pre-game capture against the actual leading passer from
`qb_matrix` once the week has been played, and reports the **disagreement rows
only** — weeks where the designation and the rule name the same quarterback carry
no information in either direction.

> **This is a recorded observation, not a rule input.** Nothing it writes is read
> by `resolve_starters`, by the row-53 override rule, or by any model. **Row 53 is
> untouched.** The point is to make "should the designation be a rule input"
> answerable later from pre-registered data rather than from memory. Do not act on
> the series until the disagreement count is meaningful; see DECISIONS.

---

## 2.1 Prop pull — mechanics

**Endpoint (per-event, not bulk).** Player props are only available on
`/v4/sports/americanfootball_nfl/events/{event_id}/odds`. The bulk `/odds` route
used for game lines does not return them. Wrapper: `fetch_event_props(event_id,
markets, regions="us", save_raw=True)`, which saves the untouched payload to
`data/raw/odds/props_raw_{event_id}_{date}.json`.

Markets: `player_pass_yds,player_reception_yds,player_rush_yds`.

**Cost — 1 credit per market per event, but ONLY for events that return data.**
An event with no props posted costs **0 credits**. So the headline figure is an
upper bound at full coverage, not the expected bill.

| Pull | Cost |
| --- | --- |
| Game lines (whole slate, spreads+totals) | **2 credits** |
| Props, 3 markets × 16 games, **full coverage** | 48 credits (ceiling) |
| Props, 3 markets × 16 games, **measured 2026-08-27** | **9 credits** |

The 2026-08-27 dry run requested all 16 week-1 events and paid 9, because only
3 events had any props posted. Budget against the 48 ceiling, but expect far less
outside the final days before kickoff.

**Coverage ramps as kickoff approaches.** In late August, 3 of 16 week-1 games
had props; the other 13 returned zero bookmakers. Do not read an empty event as
an error — it means the books have not posted yet. Re-pull closer to game day.

**Books are thin and the roster changes.** Props come back from a handful of
books versus 9 for game lines, and some props appear on one book only. Observed
2026-08-26: DraftKings, FanDuel, BetRivers. Observed 2026-08-27: those three plus
**BetOnline.ag**, and the NE@SEA event went from 3 books to 4 overnight. **Do not
hardcode or rely on a fixed book list** — read `n_books` per prop instead. A
median over one book is not a consensus.

**The chain:**

```
fetch_event_props(event_id, markets)          # raw JSON, saved to disk
  -> parse_event_props(raw_json)              # long form: one row per (book, market, player, side)
  -> consensus_prop_lines(props_df)           # one row per (market, player): median line,
                                              #   n_books, over_price/under_price kept SEPARATE
  -> resolve_prop_lines_event(cons, season, week)   # -> gsis_id
  -> runner lines= parameter                  # -> prob_over
```

Over and under prices are medianed **separately** on purpose: a −115/−109 prop is
not the same product as −112/−112, and averaging the sides erases the vig
asymmetry.

Runner `lines=` keys differ — **receiving and rushing key by `gsis_id`; QB keys by
`team`**:

```python
run_week_receiving(season, week, line_overrides=ovr, lines={gsis_id: line}, label="...")
run_week_rushing(  season, week, line_overrides=ovr, lines={gsis_id: line}, label="...")
run_week(          season, week, line_overrides=ovr, lines={team: line},    label="...")
```

**Payload shape — why resolution is event-scoped.** The props endpoint carries
**no per-player team and no player id**. The player name is in the outcome's
`description` field, `name` is `"Over"`/`"Under"`, `point` is the line, `price` is
American odds — and that is the entire outcome object. Team is known only at
event level. (This is inverted from the game-lines endpoint, where `name` carries
the team.)

So `resolve_prop_lines_event` tries **each of the event's two teams separately**
through the unchanged team-scoped `resolve_player`, then arbitrates:

| Outcome | Meaning |
| --- | --- |
| exactly one team matches | resolved; `resolved_team` records which |
| **both** teams match | `ambiguous_both_teams` — two equally good answers |
| neither matches | `unresolved` |

**Always read the resolution report.** The two failure methods mean different
things and need different responses:

- **`unresolved` — split it by position. These are two different failure modes
  and only one of them is a roster question.**
- **An unresolved `player_pass_yds` name is a row-53 override candidate, not a
  roster gap.** `build_candidate_pool` admits exactly **one quarterback per team**,
  and that quarterback is by construction the one `resolve_starters` names — so a
  book-priced backup has no candidate to match and *can only ever* appear as
  `unresolved`. This is the **canonical detection channel for clauses 1 and 2**;
  the resolved table's clause-1/2 count is a tautology and is always zero
  (DECISIONS row 64). **Procedure:** take each distinct `book_name`, look it up in
  `players.parquet` filtered to `position == "QB"`, count its prior `qb_matrix`
  starts before `(season, week)`, then **clause 1 at ≥ 1** or **clause 2 at 0**.
- **An unresolved skill-market name is the roster question §5 already describes**
  — a rookie with no NFL history, or a `ROSTER_WINDOW_GAMES` window gap. Check §5.
- **The pool is not being changed.** One QB per team is correct for a market
  predicted one row per team and keyed by team; admitting backups would manufacture
  exactly the `ambiguous_both_teams` class the resolver exists to refuse.
- **Why this earns the space:** the blind spot fired **twice from the same
  mechanism** before it was named — week-8 BAL (five books on Lamar Jackson) and
  week-9 SEA (four books on Drew Lock) — and both runs first reported it as "no QB
  line at all", which was true of our board and false of the market.
- **`ambiguous_both_teams`** — two equally good matches, one on each side of the
  game. This needs a **human decision**, not a retry.

**Never force a match.** A wrong silent match corrupts grading invisibly and is
strictly worse than an unresolved line a human can fix.

---

## 3. File and immutability conventions

- Prediction and grade logs live in `data/predictions/` and are **immutable**.
  Runners and graders raise `FileExistsError` unless `force=True` / `--force`.
- Any non-canonical run **must** carry `--label` (e.g. `--label aug_test`), which
  suffixes the filename so it cannot collide with a real weekly log.
- Graders always read the **canonical** (unlabelled) file.
- Never edit a hard-assertion test (`scripts/test_*.py`) to make it pass. The only
  acceptable edit is updating a pinned regression value for a deliberately adopted
  change — and that gets a `DECISIONS.md` row.

---

## 4. Edge thresholds and bet sizing

2026 begins as **paper trading**: every player with a posted line gets a logged
prediction + `prob_over`, with no bet flagging. The edge threshold is deferred
until ~4–6 weeks of live calibration data exist, then **frozen** for the season.

**Per-market threshold guidance:**

- **Rushing needs a more conservative threshold than QB or receiving.** Its
  prop-slice MAE is ~27 yards with honest-but-wide intervals — the intervals are
  trustworthy (2025 replay reproduced nominal within ~2pp on the prop slice), but
  a market this volatile means only **large projection-vs-line gaps** clear a
  useful edge. A gap that would be actionable in the QB market is noise here.
- Receiving and QB prop-slice errors are materially smaller, so a common
  threshold across all three markets would systematically over-bet rushing.

### 4.1 Three constraints that are already known, so they are not rediscovered here

These are settled measurements waiting for the threshold question, not open
problems. Each narrows what a threshold can be keyed on.

1. **`prob_over` is trustworthy only between roughly 0.4 and 0.6.** Pooled over
   2026 graded weeks 1–15 (fourteen weeks), n=2,660, the band table shows **compression
   toward 0.5 at both extremes**: the 0.2–0.3 band realizes 0.524 against 0.265
   predicted and 0.3–0.4 realizes 0.477 against 0.358 (both above, outside ±2SE),
   while 0.6–0.7 realizes 0.505 against 0.638 (below, outside ±2SE). The two
   middle bands, holding 1,790 of 2,660 rows, are well calibrated (0.4–0.5 gap
   +0.038, 0.5–0.6 gap −0.010, both inside ±2SE). **A threshold keyed on a
   confident `prob_over` is keyed on the part of the distribution that is wrong.**

   **Caveat: every figure in this item is pooled across all three markets, and
   the per-market split differs materially.** The pooled table is substantially
   receiving's — both by row count and by which bands fail. **Rushing fails
   inside the span this constraint calls trustworthy.** The QB low tail is too
   thin to have tested the low-side claim at all, and its lowest bands are
   *empty* rather than merely thin, which is a structural property of the QB
   pipeline and not a sampling shortfall. **See the two 2026-11-26 DECISIONS
   rows** — the first carries all four band tables and the per-market verdicts,
   the second corrects the low-band reading to one about statistical power — and
   note that neither is maintained by step 4d, so read them as of their date.
   What this constraint becomes is a decision for the threshold session, not a
   refresh, so the item is deliberately left otherwise unamended.

   This caveat deliberately carries **no figures of its own**; see the
   `Last refreshed` note below and §2 step 4d for why.

   **Every figure here is the POOLED weeks 1–15 reading**, which is the canonical
   one. Weekly readings for the same band are *not* alternative figures for it and
   must not be quoted against it — they aggregate to it exactly (0.6–0.7: weekly
   n sums to 321 = pooled n, n-weighted realized 0.5047 = pooled 0.5047).

   **The weekly series carries no resolving power and must not be read as a trend
   in either direction.** Three measurements, on the 0.6–0.7 band:
   - All fourteen weekly ±2SE intervals contain the pooled gap of −0.133; **none is
     distinguishable from it.** The narrowest weekly 2SE is ±0.160 (week 15, n=38)
     against a pooled ±0.056, because a weekly cell holds 12–38 rows.
   - **Omnibus dispersion test** of the fourteen realized rates against a constant
     0.5047, each week weighted by its own binomial variance under that null:
     **χ² = 9.3536 on 13 df** (χ²/df = 0.72, p for over-dispersion 0.746). The
     observed dispersion is **below its expectation**, so **no excess
     week-to-week variation is present in the data** — which is sufficient to
     retire the trend reading. It is **not** a finding of under-dispersion
     either: p(under-dispersion) is 0.2543. And with only fourteen weekly cells the
     test has **limited power against modest over-dispersion** (simulated at
     these cell sizes, a true week-to-week rate sd of 0.05 is detected 3% of the
     time and 0.10 only 19%), so this retires the reading on the data in hand
     rather than ruling out a small effect.
   - **Cochran–Armitage trend test** (the canonical 1-df test for a
     *directional* claim, score = week number): **χ² = 0.6863 on 1 df**,
     z = +0.83, two-sided p 0.407. It partitions the omnibus test exactly
     (9.3536 = 0.6863 + 8.6674 on 1 + 12 df), so the two tests cannot disagree
     about the total evidence.
   - Predicted values range only **0.629 to 0.653** across the fourteen weeks (sd
     0.0067) against a realized range of 0.375 to 0.606. **Band composition is
     stable**, so the realized-rate movement is sampling noise, not a changing
     mix of rows.

   **The pooled gap is the finding; the per-week ordering is not one.** An
   ordering of weekly cells is reportable only if the omnibus test's
   over-dispersion p is **below 0.01**; a *directional* claim only if
   Cochran–Armitage's p is **below 0.01**. Neither clears on fourteen weeks (0.746
   and 0.407). See the 2026-11-18 DECISIONS rows retiring the "weeks 9 and 10
   are the two worst back to back" reading and setting both bars, and the
   2026-11-24 row recording that week 11 came in at −0.109 — the best since
   week 8 — so that sentence would have been contradicted within one week.

   > **These figures are refreshed every Tuesday** as part of §2 step 4d. If
   > the week count below does not match the graded weeks, the refresh was
   > skipped and the numbers are stale — recompute before quoting them.
   > **Last refreshed: 2026-12-23, graded weeks 1–15 (fourteen weeks).**
2. **Every forward-looking QB prediction carries a fixed +6.7575 yards** from the
   `temp=70` / `wind=0` serve-time fill (see the 2026-11-11 and 2026-11-18
   DECISIONS rows). It is a property of the fitted coefficients and the fill, not
   an inference, so it survived both of its supporting observations failing.
   **Subtract it before reading a QB edge.** On the week-11 board it moved the mean
   edge from +8.60 to +1.85 and flipped four rows' sign.
3. **The thin-form finding, if its criterion fires, is about a cohort mean and
   carries essentially no power for an individual row.** Model 1 R² is 0.0064 and
   Model 2's 0.0005, with a residual sd of ~72.6 against a thin-cohort mean signed
   error of +50.90 — **0.70 sd of bias against the dispersion it sits in.** So a
   thin-form flag is a reason to widen or skip, never a reason to size up, and it
   cannot be converted into a per-row correction term.

All three say the same kind of thing: **the quantities that look most actionable
are the ones measurement has already constrained.** Read them before proposing a
threshold rule, not after.

---

## 5. Roster review

**What step 61 automated.** Receiving and rushing rosters are now built from a
**4-game window** (`ROSTER_WINDOW_GAMES = 4` — any player with an offensive snap
for that team across its last 4 games) and then reassigned to
`players.parquet.latest_team`, filtered to `status ∈ {ACT, PUP}`. On the 2026
week-1 board this took stale-team rows from 81 → **0** (receiving) and 23 → **0**
(rushing). Those two markets no longer need a manual team check.

Both changes are **prediction-time only**, gated on
`_latest_team_is_authoritative(players, season)`, which is true only when the
crosswalk describes the season being predicted. A 2025 replay cannot be relabelled
with 2026 teams — verified at 0/288 team mismatches.

Every prediction row still carries `as_of` (the player's **own** most recent game
in the window), so it remains the per-player staleness signal. Rushing and
receiving logs carry `team_implied_total`; rushing carries `carries_l8`, the
prop-slice selector (`carries_l8 >= 8`).

### 5.1 Early-season caveats (weeks 1–4)

Week-1 predictions are structurally different from mid-season ones:

- `calibrator_offset` is **exactly 0** — there are no completed weeks to replay.
- Every `_std` feature is filled from its `_l8` counterpart, and rolling windows
  are thin or empty.

Consequence: the Ridge point estimate and the quantile median **diverge far more
in week 1 than later**, and the Ridge estimate runs hot. 2025 prop slice,
`pred_rushing_yards − q50`:

| Segment | n | mean gap |
| --- | --- | --- |
| week 1 | 21 | **+12.73** |
| weeks 2–18 | 574 | +4.54 |
| playoffs | 35 | +0.28 |

The calibrator is **not** the main driver — its offset averages only +0.33 over
weeks 2–18, ~4% of the week-1 effect. Thin/`_std`-filled features are.

**Which estimator to weight early.** On 2025 graded outcomes, `q50` had lower MAE
than the Ridge headline in *every* segment, and the margin was largest in week 1
(prop slice: Ridge 30.85 vs q50 21.46). Week 1 is also the only segment where
Ridge bias is **positive** (+6.55 prop slice, +8.57 all-graded) — it over-predicts
out of the gate.

Stated at the confidence the evidence supports:

- **Week 1 — provisional (n=21 prop slice):** treat the Ridge headline as running
  hot and lean on `q50` and the quantile intervals. Do not treat the 9.4-yard MAE
  margin as a stable estimate; it rests on 21 rows.
- **Mid-season — better evidenced but partly structural:** `q50`'s ~2–3 yard MAE
  edge holds on n=470–630, but MAE is a *median-optimal* metric and `q50` is a
  median estimate, so this comparison structurally favors it. Ridge is much closer
  to unbiased (full-season prop bias −1.54 vs `q50`'s −6.12). Neither estimator
  dominates: prefer Ridge when you care about bias, `q50` when you care about
  typical error.
- A large Ridge-vs-`q50` divergence remains a **visible sanity signal**, not a
  defect — but in week 1, expect it to be large by default.

### 5.2 What still needs a human — three things

**(a) QB starters are a MANDATORY manual step, because the correct answer is not
in our data.**

This is the important framing, and it took a failed fix to arrive at. Who starts
at quarterback in September is decided by offseason signings, trades, camp
battles, and recoveries — **none of which appear in any input we ingest**. Our
only evidence is who started in 2025. No resolution rule can bridge that gap: a
4-game modal window was tried in step 67 and reverted, because it changed only
2 of 32 teams (one to a QB who is out of the league) and lagged every measured
mid-season change by an extra game. `STARTER_WINDOW_GAMES = 1`, so the default is
simply each team's most recent prior start.

**Treat the default as a starting point for review, never as an answer.** On the
2026 week-1 board, 8 of 32 teams closed 2025 with someone other than their
season-long primary starter — KC (Mahomes out from wk16, Oladokun closing), MIA
(Tua → Ewers from wk16), IND, DEN, LV, ATL, NYJ, WAS — and 3 more had QBs who
have since changed teams (Kirk Cousins → LV, Kenny Pickett → CAR, Josh Johnson →
CIN). Both groups need a human.

**Two review aids**, neither of which is a fix:

- **`latest_team` / `status`** (from `players.parquet`) catches the QB who has
  *moved*. Compare against the resolved team; flag any mismatch, and flag any
  status outside `{ACT, PUP}`. Caught 3 of 32 on the week-1 board.
- **`window_starts`** in the summary shows how contested the window was. At N=1
  it always reads `1/1` — which is itself the reminder that the default rests on
  a single game.

Neither aid sees the "right team, wrong quarterback" case, which is the larger
group: the backup genuinely is on that team, so `latest_team` agrees.

**A populated `starters_override.csv` is the EXPECTED steady state for week 1,
not an exception.** An empty override file in week 1 means the review has not
been done, not that the defaults were correct. Rows matching `(season, week)`
override the default; names resolve against `players.parquet` by exact
`display_name`, and an unknown or ambiguous name raises with candidates listed.

```csv
season,week,team,player_name
2026,1,KC,Patrick Mahomes
2026,1,ATL,SKIP
```

**`SKIP` — when the job is genuinely undecided.** `player_name = SKIP`
(case-insensitive, whitespace-tolerant) drops that team from the board entirely:
it is omitted from the `{team: gsis_id}` dict, but appears in the summary with
`source="skip"` and a null `qb_id`, so a short board is **visible rather than
silent**. The team's opponent is unaffected and still gets predicted normally.

**Use SKIP rather than guessing.** A two-way quarterback competition turns on
front-office decisions — how contract money is committed, whether a veteran is
judged to be declining, whether the organisation is ready to commit to a young
starter — and **none of that is derivable from passing statistics**. Picking the
QB with better 2025 numbers is not analysis, it is a coin flip dressed up as one,
and it produces a logged prediction we would then grade as if it meant something.
Dropping the team costs one row; guessing wrong costs a corrupted record.

The 2026 week-1 file uses SKIP for two teams: **ATL** (Penix Jr. vs Cousins, an
open job) and **LV** (the plausible starter has no NFL history — see below).

**No-history guard.** A named override QB with **zero `qb_matrix` rows** before
`(season, week)` raises a `ValueError` naming his `rookie_season`,
`last_season`, and `latest_team`, and pointing at `SKIP`. Without the guard he
would resolve fine, produce all-NaN rolling features, and be dropped silently in
preprocessing — the add would appear to work and quietly do nothing. This mirrors
the `roster_override.csv` guard (§5.2b). Fernando Mendoza (LV, 2026 rookie) is
the worked example.

So the three override failure modes all raise, none degrade:

| Condition | Result |
| --- | --- |
| Unknown `player_name` | `ValueError` — no QB `display_name` match |
| Ambiguous `player_name` | `ValueError` listing candidate gsis_ids |
| Resolved but no `qb_matrix` history | `ValueError` — points at `SKIP` |

**SKIP is enforced explicitly** (step 70), on future and historical weeks alike.
`build_prediction_features(..., skip_teams=[...])` drops those teams *before* the
schedules fallback, and `run_week` derives the list from the summary
(`source == "skip"`) and passes it through.

This matters because `_build_team_game_view` seeds `qb_id` from schedules'
`home_qb_id`/`away_qb_id`, which is populated for every completed week. Before
the fix, a SKIP row on 2025 wk8 still produced a KC prediction using the
schedule's own Patrick Mahomes, with fully-populated features that survived
preprocessing — the sentinel only appeared to work on future weeks, where those
columns are null and the row happened to die in preprocessing.

> ⚠ **If you call `build_prediction_features` directly, you must pass
> `skip_teams` yourself.** Omitting a team from `starters` alone is not enough —
> it will fall back to the schedule's QB. `run_week` handles this for you.

Mid-season the defaults become reliable — a team's most recent start is a good
predictor of its next one once games are being played — so the override file
should shrink to genuine in-week news (injury, benching) after week 1.

**(b) The 4-game window misses long-absence players.** A player whose last
appearance predates his team's last game by **more than 4 team-games** is absent
from the board entirely — season-ending injuries, mostly. Named 2026 week-1
examples:

| Player | Last game | Team's roster drawn from |
| --- | --- | --- |
| Malik Nabers | 2025 wk4 | NYG wk18 |
| James Conner | 2025 wk3 | ARI wk18 |
| Garrett Wilson | 2025 wk10 | NYJ wk18 |
| Sam LaPorta | 2025 wk10 | DET wk18 |
| Alvin Kamara | 2025 wk12 | NO wk18 |

They will not appear. **If a book posts a line for one of them, that is the signal
to add them manually** — the book knows he is back and we do not. (N=4 recovered
36 of 52 such receivers and 11 of 16 backs; these are the remainder.)

This happened on the first live slate pull: **Malik Nabers came back unresolved
with a posted 60.0 receiving line.**

**The mechanism is `data/predictions/roster_override.csv`** (step 67B), read by
both `build_receiving_prediction_features` and
`build_rushing_prediction_features`:

```csv
season,week,market,team,player_name
2026,1,receiving,NYG,Malik Nabers
```

`market` is `receiving` or `rushing`. The player is injected onto the board with
his **real rolling history** (Nabers arrives with `targets_l8` 9.875,
`receiving_yards_l8` 82.0 from his 2025 weeks 1–4). Rows are scoped to their
exact `(season, week, market)` — a week-1 receiving row does not leak into week 2
or onto the rushing board. If the player is already on the board, the override
wins on team assignment.

Three guards, all raising rather than degrading silently:

| Condition | Result |
| --- | --- |
| Unknown `player_name` | `ValueError` — no `display_name` match |
| Ambiguous `player_name` | `ValueError` listing candidate gsis_ids |
| **Resolved but no spine history** | `ValueError` — every rolling feature would be NaN |

That third guard is why a rookie cannot be forced onto the board: adding Jadarian
Price raises rather than producing a row of NaNs that `preprocess_*` would quietly
drop.

**(c) Rookies are structurally absent, and that is correct.** A player with no NFL
history has all-NaN rolling features and cannot be predicted; the window roster is
derived from the historical spine, so rookies never enter it in the first place
(verified: 0 zero-history players on either final board). **A rookie prop
resolving as `unresolved` is correct behavior, not a bug.** We do not price a
rookie until he has games. Jadarian Price (2026 rookie, SEA) is the worked
example — a real posted line, correctly unresolved.


---

## 6. Snap-label vocabulary audit

Both spine builders (`src.features.rushing`, `src.features.receiving`) print the
full `snap_counts.position` vocabulary among offensive-snap rows and **FLAG any
label outside `KNOWN_SNAP_POSITIONS`**.

**If that FLAG fires during a Tuesday rebuild, stop and investigate before
predicting.** An unrecognized label can silently remove an entire position group
from a spine — this is exactly how the `HB` defect hid: CIN's whole 2025 backfield
was labeled `HB`, which the old exact-match candidacy gate excluded from *both*
the rushing and receiving matrices, with no counter firing. The only visible
symptom was a thin prediction roster three steps downstream.

If the flagged label is a skill-position synonym, add it to `SNAP_LABEL_SYNONYMS`
in `src/features/receiving.py`, rebuild both matrices, and log it in
`DECISIONS.md`.

Healthy output looks like:

```
Snap position labels among 52672 offensive-snap rows:
  WR=13968, TE=8556, RB=7639, ...
  OK: all labels recognized (no unknown synonyms)
```

Candidacy is a **union gate**: a row is admitted if *either* its canonical
position (from `players.parquet`) *or* its synonym-normalized snap label is a
spine position. Canonical position always supplies the position value.

---

## 7. Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `FileExistsError` on a runner/grader | Canonical log already written | Intended. Use `--label` for a test run; `--force` only to deliberately overwrite. |
| A team resolves suspiciously few players | Snap-label synonym excluded them, or genuine roster staleness | Check the §6 FLAG line first, then `as_of`. |
| `FLAG: unrecognized snap position label` | New upstream label | Stop. See §6. |
| Unresolved prop line | Book name not matched to the week's pool | By design — never guesses. Usually a rookie (§5.2c) or a long-absence player (§5.2b). Fix by hand. |
| `ambiguous_both_teams` | One name matched a player on each side of the game | Needs a human decision. Do not retry, do not force. §2.1. |
| A prop resolves but gets no `prob_over` | Player not on that market's board | Most often a QB rushing prop — §8. Otherwise §5.2b. |
| `prob_over < 0.5` despite pred > line (receiving) | Right-skewed z-pool | Expected. Crossover is at `line = pred + median(z)·sigma`, i.e. ~0.204·σ **below** pred — a positive margin alone is not enough. Not an inversion. |
| Wide rushing intervals | Intrinsic to the market | Not a defect. See §4. |
| Week-1 Ridge/q50 divergence | Structural, no calibrator history | Expected. See §5.1. |
| Artifacts moved after a refresh, cause unclear | Historical values changed upstream | Diff against the Tuesday snapshot (§2). Without one you cannot isolate it. |

---

## 8. Known coverage gaps

Neither is a defect. Both are places where the books price something we do not.

**QB rushing props.** Books post `player_rush_yds` for quarterbacks on
essentially every game — roughly **2 lines per game, ~32 per slate**. Our rushing
board is **canonical-RB only** by construction (`build_rushing_base` gates on
canonical position `== "RB"`), so these lines **resolve to a valid `gsis_id` but
cannot be priced**. In the week-1 validation this was Drake Maye (23.5) and Sam
Darnold (5.5) — 2 of 3 resolved rushing lines.

**This is a measured decision NOT to build, not an unbuilt backlog item** — see
the 2026-08-27 QB-rushing row in `DECISIONS.md`. The step-64 diagnostic rejected
the two-model design (the distribution is continuous, not bimodal), found naive-L8
already at 12.49 MAE with +0.11 bias, and found 39% of games (pocket QBs) buy only
0.61 MAE over a constant. The binding constraint is a missing feature — there is
no designed-run vs scramble split in `player_stats` — so the real gate is whether
to ingest play-by-play, not how to architect the model. Deferred to the offseason
as a pre-registered experiment against fresh 2026 data. **Do not treat these lines
as a gap to close mid-season.**

**Two-way players.** Travis Hunter is **still canonically CB** in
`players.parquet` after the August 2026 refresh — the refresh did not resolve
this upstream. He sits in the receiving matrix with 7 rows (2025), encodes as
`pos_WR=0, pos_TE=0` (RB baseline), and `sigma_for("CB", x)` returns the **RB**
curve (22.4 at pred=40) rather than the WR curve (32.1). His intervals are
therefore **too tight** for WR-like usage.

**If he has a posted line, apply a manual discount** and treat the interval as
optimistic. The 2025 replay measured him at MAE 28.85 vs a 25.7 WR average with
2× `above_p90` exceedances. A usage-based position override remains deferred.

---

## 9. Current state (2026-08-27)

Status board for Week 1. Sections in parentheses are where the detail lives.

### In place

**Three markets live**, all with runners, graders, immutable logs, and validated
probability layers.

| Market | Roster | Starter/QB |
| --- | --- | --- |
| QB passing yards | n/a | manual review each week (§5.2a) |
| Receiving yards | automated (§5) | n/a |
| RB rushing yards | automated (§5) | n/a |

**Full chain validated end to end against real book payloads**, offline:

| Scope | Consensus pairs | Resolved | Priced |
| --- | --- | --- | --- |
| Single event (NE@SEA) | 14 | 13 | 11 |
| 3-event slate | 31 | 29 | 25 |

Zero fuzzy matches and zero `ambiguous_both_teams` in either run — every
resolution was an exact normalized match.

**QB starters for 2026 wk1 are resolved.** `starters_override.csv` holds 8 named
overrides and **zero SKIPs** → **full 32-team board, zero `latest_team` mismatches** (was 3
before the overrides, plus 5 right-team/wrong-QB cases).

| Team | Starter | Source | Resolved |
| --- | --- | --- | --- |
| DEN | Bo Nix | override | 2026-08-27 |
| IND | Daniel Jones | override | 2026-08-27 |
| KC | Patrick Mahomes | override | 2026-08-27 |
| LV | Kirk Cousins | override | **2026-09-02** (was SKIP) |
| MIA | Malik Willis | override | 2026-08-27 |
| NYJ | Geno Smith | override | 2026-08-27 |
| WAS | Jayden Daniels | override | 2026-08-27 |
| ATL | Tua Tagovailoa | override | **2026-09-07** (was SKIP) |

The other 24 teams resolve from the default rule (most recent 2025 start).

LV was SKIP from 2026-08-27 to **2026-09-02**; ATL from 2026-08-27 to
**2026-09-07**. Both clear the no-history guard (Cousins 64 `qb_matrix` rows,
latest 2025 wk18; Tua 67 rows, latest 2025 wk15) and both have a matching
`latest_team`, so no mismatch fires. His rolling form is carried
from his ATL games — correctly so: historical rows are never rewritten to a
player's current team (step 61), only the prediction-time team assignment moves.

**SKIP sentinel and no-history guard both enforced.** Step 70 made SKIP explicit
(`build_prediction_features(..., skip_teams=...)`) rather than incidental — it
previously worked only on future weeks by accident (§5.2a).

**Roster manual-add live** via `roster_override.csv`, currently one row: Malik
Nabers (NYG, receiving) (§5.2b).

**Receiving/rushing pre-season review complete:** 141 receiving + 44 rushing
prop-relevant rows, **zero team mismatches, zero bad statuses**.

**Pure-logging mode.** Every player with a posted line gets a logged prediction
and a `prob_over`. Market probabilities may be displayed alongside ours
(de-vigged), but there is **no edge flagging and no bet recommendation**. The
threshold decision is deferred to **weeks 5–6** and then frozen (§4).

### Open before Week 1, in priority order

1. **ATL quarterback — BLOCKING.** SKIPped until the organization announces.
   Until then there is simply no Atlanta QB prediction. This is the only item
   that blocks a complete board.
2. **Live props pull closer to kickoff.** Coverage was 3/16 events in late
   August and ramps as games approach (§2.1). The full slate has not been pulled
   or resolved yet.
3. **First canonical run.** Everything so far has been labeled. Week 1 is the
   first unlabeled, immutable write — no `--label`, no `--force`.

Lower priority, not blocking: `-m src.ingestion.odds` `main()` hardcodes a
2026-wk1 label/filter (§2); no CLI wraps the prop pull (§2.1); unexplained small
artifact drift from the August refresh, now guarded by the Tuesday snapshot (§2).

### Manual-discount watchlist

These will look like every other row on the board but rest on far less. Discount
them by hand; nothing in the pipeline marks them.

| Player | Issue |
| --- | --- |
| Jawhar Jordan (HOU, RB) | 4 games of history, `carries_l8` 10.75 — inside the prop slice |
| Theo Wease (MIA, WR) | 3 games, sitting at the slice boundary |
| Malik Willis (MIA, QB) | 6 career games, 1 from 2025 — thinnest history on the QB board |
| Malik Nabers (NYG, WR) | form from four September games, 13 team-games stale; live 60.0 line |
| Travis Hunter | still canonically CB → RB-baseline σ despite WR usage (§8) |

### Known non-problems

Do not re-investigate these; each is measured and settled.

- **~4 QB-rushing lines per game resolve but cannot be priced** — a measured
  decision not to build, not a gap (§8).
- **Rookies resolving as `unresolved`** — correct behavior. No NFL history means
  no rolling features (§5.2b).
- **Players at 2.375 targets / 3.75 carries sitting outside the prop slice while
  books price them** — the threshold working as designed, not a roster miss.
