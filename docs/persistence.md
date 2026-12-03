# Persistence

All learning data is stored in a single SQLite database:

```
/config/.storage/open_spot_forecast_{region}_learning.db
```

## Schema

| Table                  | Key                                                    | Content                                                                                                                                                      |
| ---------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `predictions`          | `id` (autoincrement)                                   | Pending predictions awaiting comparison with actual prices; `bias_offset` is the offset subtracted from each (#203)                                          |
| `error_metrics`        | `hour` (0-95 = 15-min slot)                            | Per-slot error arrays (errors, abs_errors, pct_errors, predictions, actuals; `raw_errors`: the bias windows per lead-time bucket and day)                    |
| `bias_correction`      | `(hour, bucket)`                                       | Additive bias offsets per slot (0-95) and lead-time bucket (currency/kWh; column `correction`, #118)                                                         |
| `spot_prices`          | `timestamp` (UTC slot key)                             | The model's price history: raw spot price excl. VAT (currency/kWh) per 15-min slot (#24)                                                                     |
| `price_history`        | `date` (YYYY-MM-DD)                                    | Legacy JSON days, emptied by the v8 migration (only older migrations read it)                                                                                |
| `dayahead_prices`      | `timestamp` (UTC slot key)                             | Raw day-ahead auction prices, EUR/MWh per 15-min slot (`dayahead` price source, #27)                                                                         |
| `openmeteo_weather`    | `(timestamp, point)`                                   | Open-Meteo 15-min weather per sampling point (`lat,lon`): wind 80 m, temp, irradiance, pressure, humidity (#22)                                              |
| `entsoe_load`          | `timestamp` (UTC slot key)                             | ENTSO-E's week-ahead load forecast as a 15-min curve, MW (`load`, #30; only with an ENTSO-E key)                                                             |
| `gas_prices`           | `timestamp` (UTC day)                                  | The daily natural-gas price (`price`, Instrat PLN/MWh, #28; only in `GAS_PRICE_REGIONS`)                                                                     |
| `neighbour_prices`     | `(timestamp, zone)`                                    | Neighbours' raw day-ahead prices, EUR/MWh per 15-min slot (`price`, #29; only with the cross-border model)                                                   |
| `umm_messages`         | `(message_id, version)`                                | Every stored version of the outage messages for the area (Nord Pool UMM #123, ENTSO-E documents #138): `published`, `message_type`, `status`                 |
| `umm_periods`          | `(message_id, version, unit, event_start, event_stop)` | A version's unavailable capacity per unit and period: `kind`, `unavailable_mw`, `installed_mw` (#123, #138)                                                  |
| `weather_history`      | `timestamp` (UTC slot key)                             | 15-min local weather snapshots, keyed `YYYY-MM-DDTHH:MM:SSZ`; score the local forecast, not training data (#23)                                              |
| `meta`                 | `key`                                                  | Training state, schema version, the latest holdout metrics, source state (old `hpo_*` keys deleted at startup)                                               |
| `lead_time_accuracy`   | `(date, bucket)`                                       | Per slot date and lead-time bucket: sample count and sums of error, absolute error and squared error                                                         |
| `bias_accuracy`        | `(date, bucket)`                                       | The same sums over the predictions with a stored `bias_offset`, as stored and for the raw model (`sum_raw_*`), so the bias correction can be measured (#203) |
| `evaluation`           | `(timestamp, target_hours)`                            | Per scored slot (UTC slot key) and lead time (12, 24, 48 h): the prediction made closest to it, the actual price and its lead time (#36)                     |
| `external_forecasts`   | `(start, source, stored_at)`                           | Other integrations' forecasts awaiting scoring: raw spot price per UTC slot, source (entity id) and reading (#120)                                           |
| `external_accuracy`    | `(source, date, bucket)`                               | Per source, slot date and lead-time bucket: sample count and sums of error, absolute and squared error (#120)                                                |
| `external_slot_errors` | `(start, bucket, source)`                              | Per scored slot and lead-time bucket: the forecast count and mean signed error of every external source and of the model (`model`) (#157)                    |
| `interval_errors`      | none (index on `date`)                                 | One row per scored prediction: slot date, lead-time bucket, slot of the day by wall clock (0-95) and the raw model's signed error; the p10/p90 sample (#280) |

The price history never stores an invalid day (known prices all zero, or not
all finite; see `is_invalid_price_series()` in `price_series.py`), and
an invalid day never overwrites prices already stored for that date.

`meta` holds the latest successful training's holdout error: `holdout_mae`
and `holdout_rmse` (raw spot price excl. VAT, currency/kWh) and
`holdout_trained_at` (UTC ISO). They are written after every promoted
training, kept after a rejected or failed retrain (the live model keeps
serving, #275), deleted after a failed training without a live model, and
restored at startup. `meta` is a
key/value table, so this needs no schema change.

Next to them (#178, `ml/training_info.py`): `training_seconds`, the
duration of that training, and `stage1_seconds`, the part the cross-border
stage-1 fits took (only with that model), both deleted after a failed
training without a live model; `model_options`, a JSON object of what shapes the model
(`cross_border`, `training_days`, `near_term`, `outages`); and
`model_options_since`, the UTC time of the first training with those
options. A restart keeps it and a changed option moves it, so an export
says by itself which model made the predictions it scores and from when.

The latest retrain whose candidate was not promoted (#275, see
[Promotion Gate](ml_documentation.md#promotion-gate-275)):
`last_retrain_rejected_at` (UTC ISO), `last_retrain_rejected_reason`
(`non_finite`, `near_constant`, `worse_mae` or `error`) and
`last_retrain_rejected_mae`, the candidate's holdout MAE (deleted for an
`error`, which has none). A promoted training leaves them, the next
rejection replaces them, and they are restored at startup. The trained
models themselves are not in the database: see [Saved model](#saved-model).

`lead_time_accuracy`, `evaluation`, `external_forecasts`, `external_accuracy`, `external_slot_errors`, `interval_errors`, `entsoe_load`, `gas_prices`,
`neighbour_prices`, `umm_messages` and `umm_periods` are created with `CREATE TABLE IF NOT EXISTS` on every startup, so existing databases gain them without
a versioned migration. `evaluation` keeps the last 7 days of slots (pruned
whenever it is written or reloaded; about 700 rows per lead time, #113). An
`evaluation` table from before #113 (one row per slot, no `target_hours`
column) is rebuilt once at startup by `migrate_evaluation_to_lead_times()`
(`ml/evaluation_storage.py`): its rows are kept as the 24 h ones. The
migration is detected by the table's columns, like v4's forecast columns, so
it needs no schema version. Rows
older than the 30-day rolling window are pruned whenever the metrics are
refreshed. The table is dropped and recreated by `clear_all()`.

`external_forecasts` (#120) only has rows with external forecast sensors
configured: every forecast run adds one row per source and predicted slot,
a slot's rows are deleted when it is scored, and readings older than the
training window are pruned at every run. `external_accuracy` has the layout
and the 30-day window of `lead_time_accuracy`, with the source in its key.
`external_slot_errors` (#157) keeps what the daily sums cannot give: both
errors of the same slot, which scoring a blend of the model with a source
needs. A scored slot adds one row per lead-time bucket and source with a
forecast in it, and the model's own row (source `model`) in those buckets: the
mean signed error (forecast − actual, currency/kWh) of the forecasts in the
bucket and their count. Slots older than the same 30 days are pruned whenever
the metrics are refreshed (about 11,500 rows per source and for the model
with every bucket filled; the table is `WITHOUT ROWID`, its key is the row).
Nothing in the integration reads it: it is for `scripts/live_report.py`.
All three are dropped and recreated by `clear_all()`.

`interval_errors` (#280, `ml/interval_storage.py`) is the sample of the
forecast's p10/p90 bounds (see
[Prediction Intervals](ml_documentation.md#prediction-intervals-280)). When a
slot is scored, every matched prediction with a stored `bias_offset` adds one
row: the slot's local date, the prediction's lead-time bucket, the slot of the
local day by wall clock (0-95, as `error_metrics`) and its raw error
(`price + bias_offset - actual`, currency/kWh). Rows are not aggregated: the
bounds are quantiles, which sums cannot give. Every slot is predicted by about
30 forecast runs, so a day adds about 3,000 rows and the 30-day window
(`INTERVAL_WINDOW_DAYS`) holds about 90,000 (a few MB). Rows before the window
are deleted before every forecast run, which then reads the window once. It is
dropped and recreated by `clear_all()`.

## Code Layout

`LearningStorage` (`ml/storage.py`) is the only class that touches the
database. It owns the connection, the write lock, the schema and the
migrations, and inherits its table operations from one mixin per group of
tables:

| Module                     | Mixin                          | Tables                                                                   |
| -------------------------- | ------------------------------ | ------------------------------------------------------------------------ |
| `ml/prediction_storage.py` | `PredictionStorageMixin`       | `predictions`                                                            |
| `ml/history_storage.py`    | `HistoryStorageMixin`          | `weather_history`, `nordpool_prognoses`, `price_history`                 |
| `ml/series_storage.py`     | `SeriesStorageMixin`           | Time-series source tables (`nordpool_prognoses`), source state in `meta` |
| `ml/state_storage.py`      | `LearningStateStorageMixin`    | `error_metrics`, `bias_correction`, `volatility`, `meta`, bulk save/load |
| `ml/accuracy_storage.py`   | `LeadTimeAccuracyStorageMixin` | `lead_time_accuracy`, `bias_accuracy`                                    |
| `ml/evaluation_storage.py` | `EvaluationStorageMixin`       | `evaluation`                                                             |
| `ml/external_storage.py`   | `ExternalForecastStorageMixin` | `external_forecasts`, `external_accuracy`, `external_slot_errors`        |
| `ml/interval_storage.py`   | `IntervalStorageMixin`         | `interval_errors`                                                        |

The mixins inherit `StorageMixinBase` (`ml/storage_base.py`), which declares
the shared `_lock`, `_ensure_conn()` and `last_data_write` for type checking
only. The versioned data migrations live next to them in `ml/bias_storage.py`
(v5, v9 and v10) and `ml/spot_migration.py` (v6).

`LearningStateStorageMixin` exposes only the bulk `save_all()` / `load_all()`
pair (plus their async wrappers) and the `meta` key writers `save_meta_dict()`
and `delete_meta_keys()`. There is no per-table save/load accessor: the
predictor persists and restores all learned state in one transaction, and tests
go through the same pair (#130).

## Connection Management

- Single persistent connection per integration lifetime
- WAL journal mode with `synchronous=FULL` for durability
- `threading.Lock` serializes all writes
- Auto-checkpoint after bulk prediction storage
- Clean shutdown via `PRAGMA wal_checkpoint(TRUNCATE)` before close

## Saved model

The trained models are not in SQLite: after each promoted training
`.storage/open_spot_forecast_<region>_model.npz` is written (atomically,
numeric arrays only, no pickle; `ml/model_storage.py`). A failed write
removes its temporary file (`…_model.npz.tmp`) and leaves the previous file
in place. `meta` keeps `last_trained_at`; it is written after the model file,
and not at all when that save failed, so the file and `meta` always describe
the same model.

The file's JSON header says what trained the model. The file is used only if
all of it matches the running code and options; otherwise the next forecast
run trains a new model (reason `no_model`):

| Header field          | Must equal                                                         |
| --------------------- | ------------------------------------------------------------------ |
| `version`             | `MODEL_FILE_VERSION`, the file layout                              |
| `semantics_version`   | `MODEL_SEMANTICS_VERSION`, what the features and the target mean   |
| `integration_version` | the installed version (`manifest.json`)                            |
| `feature_names`       | `FEATURE_NAMES`                                                    |
| `model_options`       | `model_options()`: cross-border, training days, near-term, outages |
| `stage1_folds`        | the cross-border zones and their fold count                        |
| `models.*.params`     | the hyperparameters of `create_price_model()`                      |

`trained_at` and `training_samples` are restored, not compared. A file from
before `semantics_version` and `integration_version` existed has neither
field and is retrained once. See
[retrain_schedule.md](retrain_schedule.md#when-a-saved-model-is-not-used).

## Schema Migrations

Auto-migration runs at startup (no user intervention):

| Version  | Change                                                                                                            |
| -------- | ----------------------------------------------------------------------------------------------------------------- |
| v1 → v2  | Added `id` autoincrement to predictions (was `start PRIMARY KEY`)                                                 |
| v2 → v3  | Switched error_metrics/bias_correction from hour-based (0-23) to slot-based (0-95)                                |
| v3 → v4  | Added forecast weather columns to predictions                                                                     |
| v4 → v5  | Reset `bias_correction`: multiplicative factors became additive offsets (#15)                                     |
| v5 → v6  | Discard consumer-price learning data: the model learns the raw spot price (#16)                                   |
| v6 → v7  | Rewrite `weather_history` timestamps as UTC slot keys (#59)                                                       |
| v7 → v8  | Move the price history's JSON days into `spot_prices` rows per UTC slot (#24)                                     |
| v8 → v9  | Key `bias_correction` by (slot, lead-time bucket); pooled offsets become `day_1` (#118)                           |
| v9 → v10 | Add `predictions.bias_offset`; reset `bias_correction`: offsets are the mean of the raw errors in a window (#203) |

The `meta` table tracks `schema_version` so migrations only run once.

The v6 migration deletes the rows of `price_history`, `predictions`,
`error_metrics`, `bias_correction`, `volatility` and `lead_time_accuracy`,
which held (or were learned from) Stromligning's consumer price, and logs how
many days and predictions it discarded. `weather_history`,
`nordpool_prognoses` and the hyperparameters in `meta` are kept.

The v9 migration rebuilds `bias_correction` with a `bucket` column and keeps
every existing offset as the `day_1` offset of its slot (see
[Bias Correction](self_learning.md#bias-correction)); it logs how many it
kept. A database created after #118 already has the column, so only the
version is written.

The v10 migration adds the nullable `bias_offset` column to `predictions`
and deletes the rows of `bias_correction` once, logging how many. Those
offsets were an exponential moving average that followed the bias with a lag
of about ten days (#203); the new ones are learned from the predictions stored
from then on, each with the offset that was subtracted from it
(`price + bias_offset` is the raw model output; `0.0` without an offset). A
prediction stored before the migration keeps `bias_offset` `NULL`: the offset
it was made with is unknown, so it is scored as before (`lead_time_accuracy`,
the slot's error lists) and left out of the bias windows and of
`bias_accuracy`. The `bucket_errors` lists in `error_metrics` are dropped
when their slot is next matched; `raw_errors` takes their place, per
lead-time bucket `{day: [samples, sum of raw errors]}` for the days of the
bucket's window.

## Stored Timestamps

A weather snapshot is keyed by the UTC start of its 15-minute slot,
`YYYY-MM-DDTHH:MM:SSZ` (`utc_slot_key()` in `time_slots.py`), e.g. the
snapshot taken at 10:00:01 local (CEST) is `2026-09-24T08:00:00Z`. Nordpool
rows keep the UTC timestamps Nordpool publishes (`…Z`, one per hour).

`find_weather_for_timestamp` and `find_nordpool_for_timestamp` accept any ISO
timestamp (naive = Home Assistant local time) and normalize it to UTC:

- **Weather**: the snapshot closest to the timestamp, at most 30 minutes away
  (inclusive). A slot's own snapshot is 0 minutes from its start, so it wins
  over its neighbours; a slot without one falls back to a snapshot within 30
  minutes, even across midnight, and never further.
- **Nordpool**: the row of the timestamp's UTC hour (the first stored in the
  hour), the row training uses for all four slots of the hour. A missing hour
  returns None, not a neighbouring hour's row.

Window bounds are computed in Python and compared with the stored keys as
SQLite julian days on both sides, as is the pruning cutoff, so a row
exactly on a bound is always inside. Before #59 the lookups compared the
stored strings with SQLite `datetime()` results (UTC with a space separator),
which never matched a row on the same date: self-learning never recorded the
forecast weather error, and the Nordpool backfill re-fetched every stored day
at each startup. Until #46 the weather window was a float distance in julian
days, so rounding decided whether a snapshot exactly 30 minutes away was
found, and the Nordpool lookup took the nearest row within an hour, the next
hour's for every :45 slot. Training was not affected: it matches both tables
on the UTC epoch in Python (`TrainingInputs`).

The v7 migration rewrites the snapshots stored before: naive timestamps (as
written before #17) are read as Home Assistant local time, one in the
repeated hour of a DST fall-back day as its first pass, and the offset
timestamps written since as their instant. Each becomes its slot's UTC key;
when several fall into one slot the earliest is kept, as training does.
Unreadable timestamps are dropped. The migration logs how many snapshots it
rewrote, merged and dropped.

## Price History

The ML layer keeps its price history as one entry per local day (one price
per 15-minute slot from local midnight, `None` if missing), in memory
exactly as it is read back from the database: a list that runs past
midnight (today's prices followed by tomorrow's) is split into its days
when it is stored (`store_daily_prices`, #173). Since #24 it is
stored as one `spot_prices` row per UTC slot (`ml/price_storage.py`): a
long history is not rewritten as a JSON blob per day on every save, only
the days that changed since they were last written or read are, and
pruning compares UTC instants like every other table. Reading groups the
rows back into local days (92/96/100 slots). The v8 migration moves the old
`price_history` JSON days into rows once and empties that table; an
unreadable day is skipped.

## Time-Series Sources

Upstream time series are stored through one shared layer (#32), so every
source fetches only what it is missing:

- `SeriesSpec` (`ml/series_storage.py`) describes a table on a fixed UTC
  grid: `timestamp` (`…Z`), optionally a key column (e.g. a sampling point),
  and value columns. `nordpool_prognoses` is `NORDPOOL_PROGNOSES` (hourly),
  `dayahead_prices` is `DAYAHEAD_PRICES` (15-minute, #27) and
  `openmeteo_weather` is `OPENMETEO_WEATHER` (15-minute, keyed by point,
  #22: a slot counts as stored when every point of the region has it) and
  `entsoe_load` is `ENTSOE_LOAD` (15-minute, #30: the curve built from each
  day's forecast minimum and maximum, requested in whole ISO weeks, one
  document each, with the weeks on each side for the curve's edges, #114).
  With the cross-border model
  (#29), `neighbour_prices(zone)` gives each neighbour's prices a spec of
  its own in the shared `neighbour_prices` table (keyed by zone), and each
  neighbour's Open-Meteo points go into `openmeteo_weather` under a spec
  named `openmeteo_<zone>`: the tables are shared, the source state
  (`source_state_<name>`) is per zone. `gas_prices` is `GAS_PRICES` (#28,
  one row per UTC day: a daily grid, aligned to UTC midnight like the
  15-minute one). `load_series` can ask a keyed table
  for some keys only.
- A grid point counts as stored when its row has a value in every column
  (and, for a keyed table, every expected key has such a row). Nordpool rows
  without the per-type production breakdown are therefore incomplete until
  it is published. Nordpool can publish the breakdown's structure before its
  values: a `null` per-type prognosis is stored as missing, never as 0 MW,
  and a day whose breakdown is all `null` counts as not yet published (#260).
- `upsert_series` writes new values over old ones but never replaces a
  stored value with a missing one, and reports whether anything changed. A
  change moves `last_data_write`, which makes the model retrain.
- `TimeSeriesSource` (`api/time_series_source.py`) runs an update of a range:
  it requests only the missing grid points (grouped into requests: one per
  CET/CEST delivery day for Nordpool), plus an optional refresh window for
  revised forecasts, and records what upstream did not have as holes in
  `meta` (`source_state_<name>`, JSON). A hole reaching into the requested
  future is the source's horizon ("no data yet beyond T"): neither it nor
  anything after it is requested again before its retry time (for Nordpool
  15 minutes for recent data, 1 day for older history). A failed request records nothing,
  so it is retried at the next update. `horizon_cutoff` hides everything
  after a moment, for backtests, and `available_until()` keeps a source
  from asking for what cannot exist yet (the day-ahead prices of a day
  whose auction has not run, #180).

Nord Pool's outage messages (#123, `ml/outage_storage.py`) are not grid
rows: `NordpoolUmmSource` (`api/nordpool_umm.py`) stores every published
**version** of every production or transmission message naming a unit in
the region's area (a version that dropped the area's units is kept too, as
a header without periods, so it supersedes the earlier ones), and its
periods of unavailable capacity. A version never changes once published,
so rows are only added (`INSERT OR IGNORE`); a new version moves
`last_data_write`. The source's coverage — the event window fetched and the
publication time it is complete up to — is kept in `meta`
(`source_state_umm_outages`, JSON): an update fetches the parts of the
wanted event window not covered yet with every version, and the covered
part only with what was published since, paged with `skip`/`limit`. A
failed request leaves the coverage, so the window is asked for again.
`load_umm_rows(start, end)` returns every stored version with its periods
overlapping the range, the rows `OutageIndex` aggregates per origin.

`EntsoeOutageSource` (`api/entsoe_outages.py`, #138) fills the same tables
for DE, NL, BE and FR through the shared `OutageSource` cycle
(`api/outage_source.py`), its coverage under `source_state_entsoe_outages`:
a document is a version (`mRID`, `revisionNumber`, `createdDateTime`), a
cancelled or withdrawn one (`docStatus` A09/A13) is dismissed, and the
platform serves only a document's current revision, so each enters once at
that revision's publication time and later revisions are added as the
publication-window updates find them. A region uses one of the two sources
(`UMM_REGIONS` and `ENTSOE_OUTAGE_REGIONS` never overlap).

Nordpool revises the current days' prognoses, so its refresh window starts
at today's delivery day: each forecast run re-fetches today and tomorrow
(the upsert tells whether anything changed) and reads them from the table.
Older days are only requested while incomplete, so complete history costs
no request, and never beyond `NORDPOOL_HISTORY_DAYS` (6) days back:
without a login Nordpool answers 401 for delivery days older than a week. The history the model trains on (the stored price days up to
today) is filled by a background task at setup and after midnight, which
resumes where it stopped.

### Retention

History is kept for the training window (**Training days**, default 180,
`max_history_days`, #24) plus
2 days. Once a day (at midnight) older `weather_history` snapshots,
`price_history` days, `nordpool_prognoses` rows, `openmeteo_weather` rows,
`entsoe_load` rows, `dayahead_prices` rows, the cross-border model's
`neighbour_prices` rows (#29) and remembered holes are deleted. `gas_prices`
keeps 14 more days (`GAS_LOOKBACK_DAYS`, #28): the training window's first
day uses the latest price published before it. `umm_periods` ending before
the cutoff are deleted, and with them the message versions published before
it that have no period left (#123). Without the ML model only `dayahead_prices` is
stored, and only the margin is kept. Before #32 only `weather_history` was pruned, to a fixed 30 days,
whenever the snapshot count was a multiple of 100.

## Data Flow

```
Predictions stored ──→ predictions table (individual INSERTs)
         │
         │  when the predicted slot arrives
         ▼
Self-learning matches prediction → error_metrics updated
         │                         bias_correction updated
         │                         lead_time_accuracy sums added (committed)
         │                         interval_errors rows added (committed)
         │                         prediction removed from table
         │
Every 6 hours ──→ save_all() flushes error_metrics, bias_correction,
                  price_history, meta to disk
         │
Every 15 min ──→ weather snapshot inserted into weather_history
         │
Each forecast ──→ today's and tomorrow's missing Nordpool prognoses fetched;
                  interval_errors pruned to 30 days and read for the bounds
         │
At midnight ──→ history older than the training window + 2 days pruned;
                missing Nordpool history backfilled in the background
```

Predictions are stored individually as they're generated (672 per forecast run).
Error metrics and bias corrections are persisted in bulk via `save_all()`.

Nordpool prognosis rows are upserted and only rewritten when a value differs.
`LearningStorage.last_data_write` records (in memory) when a weather snapshot
or a changed Nordpool row was last written; the predictor uses it to decide
whether to retrain (see `docs/ml_documentation.md` → Retraining).

## JSON Legacy

The old JSON format (`open_spot_forecast_DK1_learning.json`) is auto-migrated
on first startup if the SQLite database is empty. Only its training state
is imported: its prices, predictions and error metrics are consumer prices
(#16), and its bias factors are multiplicative (#15). After
migration the JSON is renamed to `.json.bak` and never used again.

## Live Exports for Analysis

A learning database copied from a running installation (for
`scripts/live_report.py` or `scripts/backtest.py --nordpool-db` /
`--outages-db`) goes in the
git-ignored `.cache/live/`, **never in the repository root**: its
`weather_history` holds the local weather entity's snapshots and the inverter
output, which roughly locate the home. `.gitignore` also keeps
`open_spot_forecast_*_learning*` files and SQLite `-shm`/`-wal` files in the
root out of git.

Take the copy with SQLite's online backup, which stays consistent while Home
Assistant writes to the database (a plain file copy misses what is still in
the WAL):

```bash
sqlite3 /config/.storage/open_spot_forecast_DK1_learning.db ".backup /tmp/osf_dk1.db"
# copy /tmp/osf_dk1.db from the HA host to .cache/live/
```

See [Live accuracy](ml_documentation.md#live-accuracy-94) for the full
procedure.
