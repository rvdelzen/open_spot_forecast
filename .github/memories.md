# Open Spot Forecast Repository Memory

This file is the canonical memory for the Open Spot Forecast (OSF) repository. Read it
before starting any work. It records the module responsibility map, canonical patterns,
feature-vector layout, and the rules that must never be re-invented inline.

## RTK CLI Rule (Mandatory)

Always prefix shell commands with `rtk` (e.g. `rtk git status`, `rtk pytest`). RTK filters
and compresses command output, saving 60-90% of tokens. Meta commands (`rtk gain`,
`rtk discover`, `rtk proxy <cmd>`) are run directly.

## Architecture — Module Responsibilities

### Component layer (`custom_components/open_spot_forecast/`)

| File                      | Responsibility                                                                                                                                              |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `const.py`                | `DOMAIN`, `CONF_*` keys, `REGIONS`, `PRICE_IN`, `PLATFORMS`, `UPDATE_SIGNAL`                                                                                |
| `config_flow.py`          | Two-step config flow (basic settings → sensor configuration) + options flow                                                                                 |
| `sensor.py`               | Price sensors (current, today/tomorrow min/max/mean, ML prediction, confidence, learning metrics)                                                           |
| `evaluation_sensor.py`    | Diagnostic `Forecast evaluation` sensor (#36): MAE and s/t/a arrays of the day-ahead prediction vs the actual price, last 48 h                              |
| `day_ahead_sensor.py`     | Diagnostic `Day-ahead prediction` sensor (#113): the ~24 h-ahead prediction of the current slot as a recorded state (`ml_predictor.day_ahead_prediction()`) |
| `accuracy_sensor.py`      | Diagnostic forecast MAE/RMSE sensors per lead-time bucket (day 1/2/3/4+)                                                                                    |
| `predbat_sensor.py`       | Optional Predbat rate entities (#124): import/export × today/tomorrow, Stromligning's `prices_today` / `prices_tomorrow` shape, `kr/kWh`, budget-trimmed    |
| `binary_sensor.py`        | `TomorrowAvailableSensor`, `MLModelTrainedSensor`                                                                                                           |
| `sensor_reader.py`        | `SensorReader` — all external entity reads (Stromligning, fallback price, weather, Solcast)                                                                 |
| `price_series.py`         | `align_to_grid()` (prices by timestamp onto a day's 15-min grid), `is_invalid_price_series()`                                                               |
| `spot_prices.py`          | `ml_price_inputs()` (the model's raw spot prices + where they end), `known_until()`, `with_known_prices()` (confirmed, then predicted; #40)                 |
| `time_slots.py`           | 15-min slot arithmetic (floor/ceil, first predicted slot, DST-aware day slots), component + ML                                                              |
| `tomorrow_prices.py`      | `TomorrowPriceChecker` — re-reads prices every ~5 min from 13:00 local until tomorrow is complete                                                           |
| `__init__.py`             | Setup and unload: builds the predictor and `ForecastUpdater`, runs the initial fetch, registers timers                                                      |
| `updater.py`              | `ForecastUpdater` — update cycle (15-min / 6-hour / tomorrow poll / midnight), the one `run_forecast()` pipeline                                            |
| `history_updater.py`      | `HistoryUpdaterMixin` — background backfill (day-ahead price days, Nordpool prognoses) and daily retention of stored history                                |
| `sensor_entities.py`      | `SensorEntities` (the entity ids a config entry reads) and `external_forecast_sensors()` (#120)                                                             |
| `external_forecasts.py`   | `async_record_external_forecasts()` — external forecast sensors → raw spot rows (`PriceOutput.to_spot()` − tariff) at every forecast run (#120)             |
| `price_source.py`         | `PriceSettings` (price source, currency, `PriceOutput`, ENTSO-E key) and `DayAheadPrices` (fetch, convert, history) for the `dayahead` source               |
| `services.py`             | `get_forecast` (#37) and `reset_learning` (#132) actions, registered in `async_setup`; forecast as response data via `PriceOutput`                          |
| `forecast_attributes.py`  | Forecast attribute layouts (#38): `detailed_forecast()`, `compact_forecast()` (l/h bounds, #280), `fit_compact()` (16 KB), `forecast_freshness()` (#277)    |
| `price_output.py`         | `PriceOutput` — the one transformation of exposed prices: unit, `(price + surcharge) × (1 + VAT)`, rounding, hourly averages (#39), forecast tariffs (#107) |
| `tariffs.py`              | `TariffSchedule` — per-slot tariff = Stromligning consumer − spot (excl. VAT); later days: latest day's time of day + national charge changes (#107, #278)  |
| `attribution.py`          | `price_attribution()` / `model_attribution()` and their entity mixins: every entity credits its data sources (#41)                                          |
| `source_health.py`        | `SourceHealth` — per-source last attempt/success/error and `data_until` (#276); `async_refresh()`, `describe_error()` (no URLs or keys)                     |
| `diagnostics.py`          | `async_get_config_entry_diagnostics` (#276): redacted entry, source health, forecast freshness, training info, table row counts                             |
| `source_health_sensor.py` | Diagnostic `Data sources` sensor (#276): healthy-source count, per-source status and the failing names as attributes                                        |
| `validation.py`           | `vol` — the schema library Home Assistant validates with (probatio, voluptuous before it); never import either directly (#195)                              |

### ML layer (`custom_components/open_spot_forecast/ml/`)

| File                    | Responsibility                                                                                                                                                                                                 |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predictor.py`          | `SpotPricePredictor` — composes `FeatureMixin` + `ModelMixin` + `LearningMixin` + `CatchUpMixin` + `LeadTimeMixin` + `RetrainMixin`                                                                            |
| `features.py`           | `FeatureMixin` — feature extraction (wind, solar, time, Nordpool prognoses)                                                                                                                                    |
| `sun.py`                | `sun_features()` / `zone_centre()` — sun elevation, azimuth, time since sunrise/sunset at the zone centre (#25)                                                                                                |
| `public_holidays.py`    | `public_holiday()` — the `holiday` feature: Sunday or public holiday (share of subdivisions), cached per country/year (#26)                                                                                    |
| `zone_weather.py`       | `ZoneWeatherIndex` — Open-Meteo point rows aggregated per slot into the zone features (#22)                                                                                                                    |
| `gas_price.py`          | `GasPriceIndex` — the `gas_price` feature: the latest daily gas price dated before a slot's local day (#28); `gas_band_edges()` / `gas_bands()`: the price as its band in the model's rows (#202)              |
| `outages.py`            | `OutageIndex` / `day_ahead_gate()` — UMM outages per slot as known at an origin: `unavailable_production/_transmission` (#123)                                                                                 |
| `outage_storage.py`     | `OutageStorageMixin` — `umm_messages` (every message version) and `umm_periods` tables (#123)                                                                                                                  |
| `cross_border.py`       | `CrossBorderModels` / `Stage1Model` — the cross-border model's stage-1 price models per neighbour, out of sample per day (#29)                                                                                 |
| `price_lags.py`         | `PriceLagIndex` / `NEAR_TERM_DAYS` — yesterday's same-slot price (`price_same_slot_last_known_day`), the near-term model's extra column (#135)                                                                 |
| `models.py`             | `ModelMixin` — training + prediction; fits a candidate into new objects and rolls back to a `ModelSnapshot` on rejection (#275)                                                                                |
| `promotion.py`          | `rejection_reason()` / `ModelSnapshot` — the promotion gate of a retrained model: finite, not constant, holdout MAE ≤ max(live × 1.25, live + 0.005) (#275)                                                    |
| `training_info.py`      | `TrainingInfoMixin` — the latest training's duration, the model options with the date they last changed (#178) and the last rejected retrain (`last_retrain_rejected_*`, #275), in `meta`                      |
| `learning.py`           | `LearningMixin` — self-learning, bias correction, error metrics                                                                                                                                                |
| `catch_up.py`           | `CatchUpMixin` — startup replay of stored predictions against known prices (`catch_up_learning`)                                                                                                               |
| `gbm.py`                | `NumpyGradientBoosting` — the price model: histogram GBM (binned features, leaf-wise depth-limited trees, native NaN)                                                                                          |
| `numpy_models.py`       | `NumpyRandomForest` and other legacy pure NumPy models                                                                                                                                                         |
| `storage.py`            | `LearningStorage` — SQLite connection, write lock, schema and migrations; composes the storage mixins below                                                                                                    |
| `storage_base.py`       | `StorageMixinBase` — type-only declarations (`_lock`, `_ensure_conn()`, `last_data_write`) shared by the storage mixins                                                                                        |
| `prediction_storage.py` | `PredictionStorageMixin` — `predictions` table (pending predictions awaiting self-learning)                                                                                                                    |
| `history_storage.py`    | `HistoryStorageMixin` — `weather_history`, `nordpool_prognoses` and `price_history` tables                                                                                                                     |
| `series_storage.py`     | `SeriesStorageMixin` + `SeriesSpec` — generic time-series tables: stored grid points, change-detecting upsert, load, prune, state                                                                              |
| `state_storage.py`      | `LearningStateStorageMixin` — `error_metrics`, `bias_correction`, `volatility`, `meta`, bulk `save_all` / `load_all`                                                                                           |
| `accuracy_storage.py`   | `LeadTimeAccuracyStorageMixin` — `lead_time_accuracy` and `bias_accuracy` (#203) tables, mixed into `LearningStorage`                                                                                          |
| `evaluation_storage.py` | `EvaluationStorageMixin` — `evaluation` table (the prediction per lead time 12/24/48 h next to the actual price, #36, #113)                                                                                    |
| `external_storage.py`   | `ExternalForecastStorageMixin` — `external_forecasts` (awaiting scoring), `external_accuracy` (daily sums per source and bucket, #120) and `external_slot_errors` (per-slot errors of model and sources, #157) |
| `retraining.py`         | `RetrainMixin` — retrain when training data changed                                                                                                                                                            |
| `lead_time.py`          | `LeadTimeMixin` — lead-time bucketing + rolling MAE/RMSE per bucket                                                                                                                                            |
| `bias.py`               | `BiasMixin` — bias offsets per slot and lead-time bucket: windows of raw errors (`add_raw_errors`, `window_offset`, `BIAS_WINDOW_DAYS`), #203                                                                  |
| `intervals.py`          | `IntervalMixin` — p10/p90 bounds (`price_low`/`price_high`) from quantiles of raw errors per (bucket, local hour), 30 days: `group_quantiles()`, `interval_bounds()` (#280)                                    |
| `interval_storage.py`   | `IntervalStorageMixin` — `interval_errors` table: one raw error per scored prediction, the bounds' sample (#280)                                                                                               |
| `external_forecasts.py` | `ExternalForecastMixin` — store external forecasts, score them per lead-time bucket with the slot (#120)                                                                                                       |

### API layer (`custom_components/open_spot_forecast/api/`)

| File                    | Responsibility                                                                                                          |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `nordpool_data.py`      | `fetch_consumption_prognosis`, `fetch_production_prognosis` — Nordpool public APIs                                      |
| `nordpool_prognoses.py` | `NordpoolPrognosisSource` — both prognoses as `nordpool_prognoses` rows, one request per missing CET delivery day       |
| `time_series_source.py` | `TimeSeriesSource` — gap-aware incremental updates shared by every upstream time series (#32)                           |
| `dayahead_prices.py`    | `DayAheadPriceSource` — energy-charts (+ ENTSO-E fallback) day-ahead prices as `dayahead_prices` rows (#27)             |
|                         | `NeighbourPriceSource` — a neighbouring zone's day-ahead prices in `neighbour_prices`, keyed by zone (#29)              |
| `gas_prices.py`         | `GasPriceSource` — Instrat's daily TGE gas day-ahead index in `gas_prices`, one row per UTC day (#28)                   |
| `entsoe.py`             | ENTSO-E request (`async_entsoe_get`) and XML helpers, shared by the price fallback and the load forecast                |
| `entsoe_load.py`        | `EntsoeLoadSource` — ENTSO-E week-ahead load (A65/A31, daily min/max) as a 15-min curve in `entsoe_load` (#30)          |
| `nordpool_umm.py`       | `NordpoolUmmSource` / `parse_umm_messages` — Nord Pool UMM outage messages, every version, incremental by publication   |
| `openmeteo_weather.py`  | `OpenMeteoWeatherSource` — Open-Meteo 15-min weather at the region's `WEATHER_POINTS` as `openmeteo_weather` rows (#22) |
| `exchange_rates.py`     | `ExchangeRates` — ECB EUR reference rates by day (DKK peg fallback)                                                     |
| `http.py`               | `async_get` — the one GET with retries/backoff/`Retry-After` for every API client; never logs URLs or params            |
| `tariff_changes.py`     | `TariffChangeSource` / `NationalCharges` — Energinet's dated national charges, Energi Data Service, daily (#278)        |

## Canonical Patterns — Use These, Never Re-Invent

### Domain & config constants

`DOMAIN = "open_spot_forecast"`. All config keys (`CONF_REGION`, `CONF_CURRENCY`,
`CONF_VAT`, `CONF_PRECISION`, `CONF_PRICE_TYPE`, `CONF_STROMLIGNING_SENSOR`,
`CONF_ENABLE_ML_PREDICTION`, weather/solar sensor keys) live in `const.py`. Region
definitions and price-unit conversions (`PRICE_IN`) also live there. Never hard-code a
config key, region name, or price-unit factor elsewhere.

### Sensor reading

All external entity reads go through `SensorReader` in `sensor_reader.py`. Never call
`hass.states.get(...)` directly in platform or ML code. Methods:
`read_stromligning_sensor`, `read_stromligning_tomorrow_sensor`, `read_spot_prices`, `read_weather_sensors`,
`read_solcast_sensor`, `read_met_weather`, `read_external_forecast` (#120: another integration's
forecast from a `prices`/`forecast` attribute; recorded and scored, never a model input).

**The ML model's prices are the raw day-ahead spot price excl. VAT and tariffs** (#16),
from `read_spot_prices()` (Stromligning's `spotprice_ex_vat` sensors) via `ml_price_inputs()`:
training target, self-learning actual and prediction. Stromligning's consumer price is read
excl. VAT (`current_price_ex_vat`, `CONF_CONSUMER_PRICE_SENSOR`, #107) and never fed to the model.
Every exposed price is excl. VAT until `PriceOutput` (`price_output.py`, #39) converts it once:
`(price + surcharge) × (1 + VAT)` in the configured unit, optionally averaged per local hour
(`convert()`, `day_prices()`, `forecast()`), read by `PriceSettings.from_entry()`; there is no
all-in path. The forecast adds each slot's tariff, `TariffSchedule` (`tariffs.py`,
`api_data["tariffs"]`, built in `ForecastUpdater.read_spot_prices()`): consumer − spot per slot,
later days the latest day's same local time plus the change in Energinet's dated national charges
(`NationalCharges`, `api/tariff_changes.py`, #278; DK1/DK2 with Stromligning only). Pass it to `forecast()`/`forecast_series()`/
`evaluation()`; never add a tariff inline. Never multiply by `(1 + vat)` inline, and never add
tariffs or VAT in `ml/`.
A prediction's p10/p90 bounds (`price_low`/`price_high`, `PRICE_BOUNDS` in `const.py`, #280)
take the same path: `with_tariffs()`, the hourly mean and `PriceOutput.convert_entry()` shift and
convert them with the price; never convert a forecast entry's `price` alone. The bounds come from
`ml/intervals.py` (quantiles of the raw errors per lead-time bucket and local hour) and are never
clamped at 0.

With the `dayahead` price source (#27) the model's prices are the stored day-ahead auction
prices (`dayahead_prices`, EUR/MWh) converted by `dayahead_spot_data()` / `dayahead_prices_by_day()`
(`spot_prices.py`) with the day's ECB rate: the same currency/kWh excl. VAT series. The displayed
prices are these via `PriceOutput` (`api_data["prices_today"]` holds the raw spot); Stromligning is not read. A day
the APIs lack is filled from the optional fallback price sensor (`SensorReader.read_price_sensor()` +
`fill_missing_days()`, #270, never stored). Every HTTP client uses
`api/http.py` `async_get`; never add another retry loop.

A day's prices are one value per 15-min slot from local midnight (92/96/100), `None` for a
slot missing in the source: the readers place items by their own timestamps with
`align_to_grid()` (`price_series.py`; hourly expanded, gaps up to 4 slots filled). Use
`known_prices()` before min/max/mean and skip `None` slots in training and learning; never
guess the resolution from a list's length. `is_invalid_price_series()` rejects a day whose known
prices are all zero or not finite; the readers drop it and `store_daily_prices` / `predict`
refuse it. Never add an inline "all prices are 0" check.

Stromligning's consumer prices are stored in one place, `ForecastUpdater.read_consumer_prices()`
(full read, `new_quarter`, `new_day`): the whole read as `api_data["stromligning_data"]`, merged
with the previous read by `carry_over_day_prices()` (`price_series.py`; a known price stays
known, yesterday's `tomorrow` is today's after midnight). The price entities read today's list
(`source_day_prices()` + `PriceOutput.price_at()`), never the sensor state of an earlier read
(#201). Do not read the Stromligning sensor into `api_data` anywhere else.
The raw spot prices go through the same helper (`ForecastUpdater._carry_over_spot()`, both
price sources, #277), and without any known price `predict()` keeps the last good forecast
(minus past slots, returns False). `run_forecast()` sets `api_data["forecast_generated_at"]` /
`["forecast_stale"]`; the forecast sensor shows them via `forecast_freshness()`
(`forecast_attributes.py`, `generated_at`, `stale`); the diagnostics show them next to the source health.

### Source health (#276)

`SourceHealth` (`source_health.py`, `api_data["source_health"]`) is recorded only at the
existing error-handling points: `HistoryUpdaterMixin._refresh()` (→ `async_refresh()`), the
price reads in `updater.py` (`record_prices()` / `record_source_prices()`) and the backfill.
A source reports a failed request through `failed_requests` (`TimeSeriesSource`,
`OutageSource`, reset per update) and its name through `source_name`; never add a try/except
or a health call inside an API client. Errors go through `describe_error()` (class + message,
no URL or key); the diagnostics redact `entsoe_api_key` with `async_redact_data`. Nothing is
persisted.

### Time-series sources

Every upstream time series (Nordpool prognoses now; day-ahead prices and
Open-Meteo weather next) is a `TimeSeriesSource` subclass (`api/time_series_source.py`)
over a `SeriesSpec` table (`ml/series_storage.py`, created in `LearningStorage._create_schema`).
Subclasses implement `_fetch(start, end)` (rows, `[]` for "nothing", `None` for a failed
request) and may override `chunks()` / `max_request_span`, `refresh_from()` (revised
forecasts), `keys()` (keyed tables), `retry_time()` and `available_until()` (never request
beyond it: day-ahead prices end with today before 12:45 CET and with tomorrow after, #180).
A source's "no data for this range" answer (energy-charts: 404) is `[]`, not `None`, so the
hole and its retry time are recorded; log a failed request with its zone and range. `async_update(start, end)` requests
only missing grid points, skips remembered holes until their retry time (the horizon is
open-ended), upserts (a change moves `last_data_write` → retrain) and persists the state in
`meta`. Range helpers (`missing_ranges`, `split_range`, …) and `SourceState` live in
`time_series.py`. `NordpoolPrognosisSource.async_update` never reaches back further than
`NORDPOOL_HISTORY_DAYS` (Nordpool answers 401 beyond a week without a login). Instrat
requests carry `INSTRAT_USER_AGENT` (403 for HA's default User-Agent). Never re-fetch
complete history outside a source's refresh window, and never
prune on a fixed day count: `ForecastUpdater.prune_history()` keeps the training window plus
`HISTORY_MARGIN_DAYS`.

### ML predictor

`SpotPricePredictor` in `ml/predictor.py` is the single ML predictor. It composes
`FeatureMixin`, `ModelMixin`, `LearningMixin`, `CatchUpMixin`, `LeadTimeMixin`, `ExternalForecastMixin`, and `RetrainMixin`. Never re-implement
feature extraction, model training, or self-learning outside `ml/`.

### Retraining

The model retrains when its inputs change, not on a timer: `predict()` stores today's prices
via `record_training_prices()` and retrains only if `needs_retraining()` (untrained, or
`last_data_update > last_trained_at`). New training-data writes must move
`LearningStorage.last_data_write` (or `_prices_updated_at` for prices), or they will never
reach the model. `price_history` holds **one entry per local day** (92/96/100 prices):
`store_daily_prices()` splits today's-then-tomorrow's list at local midnight
(`split_local_days()` in `price_series.py`, #173), as `rows_to_days()` returns it from the
database. Never store a list that runs past midnight under one date: its second day would be
trained on twice and without its stored inputs. There is no hyperparameter optimization (removed in #92: it tuned on a
month-long extrapolation and forecast worse than the defaults); old `hpo_*` meta keys
(`OBSOLETE_HPO_META_KEYS`) are deleted at startup. Change the defaults only with a backtest.

The trained models are saved in `.storage/open_spot_forecast_<region>_model.npz`
(`ml/model_storage.py`) and loaded at startup (`RetrainMixin.load_model_file()`), so a restart
does not retrain (`docs/retrain_schedule.md`). The file is used only if its header matches the
installed integration version, `MODEL_SEMANTICS_VERSION`, `FEATURE_NAMES`, `model_options()`
and the hyperparameters of `create_price_model()`. **Bump `MODEL_SEMANTICS_VERSION` in every
change that alters how a feature is built, which rows are trained on or the target without
renaming a feature**: the manifest version only changes in a release, so nothing else retrains
an install from `main`.

Pure helpers shared by training, prediction and the dev backtest — never inline them:
`build_feature_row()` (the one definition of every feature), `build_feature_vector()`
(model input row, column order `FEATURE_NAMES`) and `slot_time_features()` (per-slot time
features) in `ml/features.py`, and
`create_price_model()` (production GBM hyperparameters, the same for every installation) in `ml/models.py`.
The price model handles NaN inputs natively (each split learns where missing values go),
so a missing feature can reach it as NaN instead of an invented value.

### Update cycle

`ForecastUpdater` in `updater.py` owns every update path; `async_setup_entry` only builds it,
runs `async_initial_fetch()` and registers its callbacks. The forecast pipeline (weather →
Nordpool prognoses → known-data end → `predict` → `save_learning_data`) exists once, in
`ForecastUpdater.run_forecast()`, used by the initial fetch, the tomorrow-price refresh and the
6-hourly update. Never copy it into another callback.

### Entity state writes

`native_value` and `extra_state_attributes` run in the event loop, and Home Assistant warns
above 0.4 s. An entity that exposes a converted series builds it once per data update, cached on
the identity of its inputs (`ml_predictor.predictions` and its length, `api_data["spot_data"]`,
`api_data["tariffs"]`, the evaluation lists): the forecast sensor (#179), the Predbat sensors
(`PredbatSeries`, one per kind, shared by today and tomorrow) and the evaluation sensor (#295).
The Predbat and evaluation sensors build in the executor on their signal, then write the state.
Never convert a whole forecast inside a property.

### Model backtest

`scripts/backtest.py` (dev-only, never shipped) is the rolling 1/2/3-day-ahead MAE/RMSE
backtest: naive last-week baseline, current NumPy GBM, optional LightGBM reference
(`requirements_backtest.txt`, never `manifest.json`). It imports the helpers above and
enforces a strict horizon cutoff. Run `./scripts/quality.sh backtest` before and after any
model or feature change; the baseline is in `docs/ml_documentation.md` → Backtesting.

`scripts/live_report.py` (dev-only, #94) is the live counterpart: it reads a learning-DB
export read-only (`?immutable=1`) and prints per-bucket MAE/RMSE/bias from
`lead_time_accuracy`, the `evaluation` MAE, the holdout metrics and the covered dates
(`--currency DKK` / `--eur-per-unit` → EUR ct/kWh, `--since`, `--log` for
`ML model trained in … s`, an INFO line HA does not log by default). Since #178 the export
carries `training_seconds`, `model_options` and `model_options_since` in `meta`
(`ml/training_info.py`): take the training time and the `--since` date from there. Since #288 it also replays the p10/p90 bands on `interval_errors`
(`scripts/live_intervals.py`, through `group_quantiles()` / `interval_key()`) and prints the
live coverage per bucket and local hour. Exports go to the git-ignored `.cache/live/`, never the
repository root (location-revealing weather; `.gitignore` blocks root learning DBs and
`-shm`/`-wal`, see `docs/persistence.md` → Live Exports for Analysis). Procedure: `docs/ml_documentation.md` →
Live accuracy.

`scripts/benchmark.py` (dev-only, #115) compares OSF with external forecasts (Smartere
Elforbrug, Carnot, EpexPredictor): `collect` stores every source's forecast as published,
OSF's too (`get_forecast` `raw` over REST, or `--osf-db`), in the git-ignored
`.cache/benchmark/<region>.db`; `report` scores them per lead with the backtest's metrics, a
forecast only counting for day T at lead k if published before `--cutoff` on T−k. Sources and
storage live in `scripts/benchmark_sources.py`. Smartere Elforbrug's forecasts may not be
redistributed or refined: never ship a connector for them, never feed them to the model, never
commit them (tests use made-up prices); credentials come from the environment as headers only.

### Learning storage

`LearningStorage` in `ml/storage.py` is the single SQLite persistence layer. Never open a
raw `sqlite3` connection or write to the learning DB outside this class. Its table
operations live in mixins (`prediction_storage.py`, `history_storage.py`,
`state_storage.py`, `accuracy_storage.py`) that inherit `StorageMixinBase`
(`ml/storage_base.py`); add a new table's methods to the matching mixin (or a new one),
not to `storage.py`.

### Floating-point comparisons

Production code uses an epsilon guard (`abs(x) > 1e-9` instead of `x != 0`). Tests use
`pytest.approx()`.

## Feature Vector (26 features)

The canonical feature vector is defined in `docs/ml_documentation.md`. Every row, training
and prediction alike, comes from `build_feature_row(slot_start, SlotInputs, region)` in
`ml/features.py`, then `build_feature_vector()` in `FEATURE_NAMES` order. Only the inputs
differ: `TrainingInputs` (`ml/training_inputs.py`, stored zone weather + `nordpool_prognoses`,
matched by UTC epoch) vs `FeatureMixin._combine_features()` (stored/live forecasts, matched by
UTC hour). Both phases use forecasts (#23): past zone weather is Open-Meteo's archive of past
forecasts; the local weather entity is not a model input (its forecast is only recorded with
predictions, and `weather_history` snapshots score it and never trigger a retrain). The zone weather (#22) comes from the stored
`openmeteo_weather` rows in both phases, aggregated over the region's `WEATHER_POINTS` by
`ZoneWeatherIndex` (`ml/zone_weather.py`); never aggregate it inline. Unknown inputs are `None` → NaN; never fill in
0/15 °C/50 % or the current observation, and never copy prediction values into training rows.
Nordpool prognoses (`NORDPOOL_FEATURES`, 10-15) exist for today and tomorrow only, so almost no
prediction row has them (#91): training fits every row plus its Nordpool-masked copy
(`with_masked_nordpool()` in `ml/features.py`), added **after** the chronological 80/20 split,
per side (`_train_models`). Prediction rows are never copied.
`scripts/backtest.py --nordpool-db .cache/live/<export>.db` measures it on a live DB export.
`--outages-db <export>` (#168, `load_outages_db()` in `scripts/backtest_umm.py`) replays the
outage versions an instance stored, as known at each origin; the only real version history for
ENTSO-E zones (the API serves the latest revision only). Only origins inside the archive count.
Wind speed is m/s in both phases (`wind_speed_to_ms()` in `sensor_reader.py`).

| #   | Feature                    | Source        |
| --- | -------------------------- | ------------- |
| 0   | `day_of_week`              | Time          |
| 1   | `is_weekend`               | Time          |
| 2   | `holiday`                  | Calendar      |
| 3   | `slot_sin`                 | Time          |
| 4   | `slot_cos`                 | Time          |
| 5   | `morning_peak`             | Time          |
| 6   | `sun_elevation`            | Sun           |
| 7   | `sun_azimuth`              | Sun           |
| 8   | `since_sunrise`            | Sun           |
| 9   | `since_sunset`             | Sun           |
| 10  | `consumption_forecast`     | Nordpool API  |
| 11  | `solar_generation`         | Nordpool API  |
| 12  | `wind_offshore`            | Nordpool API  |
| 13  | `wind_onshore`             | Nordpool API  |
| 14  | `net_demand`               | Derived       |
| 15  | `wind_share`               | Derived       |
| 16  | `load_forecast`            | ENTSO-E       |
| 17  | `gas_price`                | Instrat       |
| 18  | `unavailable_production`   | Nord Pool UMM |
| 19  | `unavailable_transmission` | Nord Pool UMM |
| 20  | `zone_wind`                | Open-Meteo    |
| 21  | `zone_wind_power`          | Open-Meteo    |
| 22  | `zone_temperature`         | Open-Meteo    |
| 23  | `zone_irradiance`          | Open-Meteo    |
| 24  | `zone_pressure`            | Open-Meteo    |
| 25  | `zone_humidity`            | Open-Meteo    |

Time features follow the local wall clock per 15-min slot (`slot_time_features()`); sun
features come from `sun_features()` in `ml/sun.py` (astral, at the region's `zone_centre()`,
the mean of its `WEATHER_POINTS`). `build_feature_row(start, inputs, region)` looks it up; never compute sun
positions inline or from `sun.sun` (current state only, home location). `holiday` comes from
`public_holiday(local_date, region)` in `ml/public_holidays.py` (`holidays` package, country per
region in `REGIONS[...]["holidays"]`, subdivision share per `HOLIDAY_SUBDIVISIONS`; Sunday = 1),
cached per country and year; never build a `holidays` calendar in the event loop.
`load_forecast` (#30) is ENTSO-E's week-ahead load curve (`load_curve()`, `entsoe_load` table),
only with an ENTSO-E key and in `ENTSOE_LOAD_REGIONS`; it is its own feature, never merged into
Nordpool's `consumption_forecast`. The ENTSO-E key is optional in the config and options flow.
`gas_price` (#28) is the latest daily gas price dated **before** the slot's local day
(`GasPriceIndex.before()`, 14-day lookback), in both phases; only `GAS_PRICE_REGIONS` fetch it.
The model sees it as its **band** among the training rows' prices (#202): `_model_inputs()`
sets the edges at training (`gas_band_edges()`, bands of at least 30 days, 5 at most) and
applies them to training and prediction rows (`gas_bands()`), and the backtest does the same.
Never feed the raw price to a model: at the edge of the window's range it gets the price level
of the few days that were there.
`unavailable_production` / `unavailable_transmission` (#123) are Nord Pool UMM outages per slot
(`OutageIndex.for_slot(start, origin)`, `ml/outages.py`), **as known at an origin**: training rows
use `day_ahead_gate(day)` (12:00 CET the day before), prediction rows now; every message version is
stored (`umm_messages`/`umm_periods`); only `UMM_REGIONS` fetch them, and that set is **SE3 and
NO2 since #137** (lower at every forecast day): with the near-term model the features lower no
day's error in DK1 (#175, and raised days 2-7 by 0.3-0.5 ct/kWh on the origins from 2026-08-27);
DK2, SE4, FI, EE, LT and LV got worse at a later day.
`UMM_AREAS` is where the backtest can run them (`--outages umm`, `--outages-near-term-only`);
tests that need a region with the features use the `umm_in_dk1` fixture (`tests/conftest.py`).
`ENTSOE_OUTAGE_REGIONS` is empty too (FR was only ever in the docs, #187). Whether a region's
model uses an outage source is decided by `outage_source_kind(region)` in `ml/outages.py` alone:
`outage_source()` (update cycle), `SpotPricePredictor._outage_index()` and `model_options()` all
call it; never test `UMM_REGIONS` / `ENTSOE_OUTAGE_REGIONS` anywhere else.
NaN before the first fetch and elsewhere, 0 when nothing is announced. Never aggregate the
latest versions only. `for_slot()` bisects a step function built once per UTC day and origin from
the periods in force (#167): never loop over the stored periods per slot (ENTSO-E archives hold
tens of thousands a month).
The cross-border model (#29, option `cross_border`, on by default since #122, regions in `NEIGHBOURS`) lives in
`ml/cross_border.py`: stage-1 models per neighbour (`Stage1Model`, out-of-sample per
`local_day_fold`) whose columns follow the 26 features via `ModelMixin._model_inputs()`;
build model input rows there, never with `build_feature_vector()` alone.

Adding or removing a feature is a model change — see the `osf-ml-change` skill and update
`docs/ml_documentation.md`.
Lagged prices (same slot yesterday / last week, 7-day mean) were backtested in #119 and not
kept in the price model: they help at 1-2 days and hurt at 3-7 days (`docs/ml_documentation.md`
→ Lagged prices). The experiment lives in `scripts/backtest_lags.py` (`--lags`).
The **near-term model** (#135, `near_model`, only in `NEAR_TERM_REGIONS` = DK1 and DK2, the
regions measured: day-1 MAE −2.6 to −5.2 %, no day worse) takes the day-1 gain
instead: a second `create_price_model()` model, fitted in `_train_models` on the price model's rows plus
`price_same_slot_last_known_day` (`PriceLagIndex` in `ml/price_lags.py`, inserted after the 26
features by `near_term_inputs()`), which `_generate_predictions` uses for the rows whose lag is
at most `NEAR_TERM_DAYS` (2) days old, counted from the last day with stored prices; the price
model serves the rest and every row when the near-term model is not fitted. A training row lags
to the day before it, a prediction row to the last known day; never give a row a price of its
own day or later, and never add the lag to the price model's own vector. The backtest routes
the same way (`--near-term-days`, default as the integration per region; 0 = one model, the
tables recorded before #135).

## Slot Granularity — 96 Slots

The system models **96 slots per day** (15-minute intervals), not 24 hours. Per-slot bias
correction and error metrics are keyed `0-95`. Never assume hourly (0-23) granularity.

Slot boundary arithmetic lives in `time_slots.py`: `floor_to_slot()`, `ceil_to_slot()`,
`first_prediction_slot()` (where predictions start), `slots_in_local_day()` (96, or 92/100 on
DST days), `tomorrow_prices_complete()` (the only "tomorrow is available" check), and
`slot_start_in_day()` / `slot_index_in_day()` (slot n of a local day and back, stepped in UTC
from local midnight). Stored slot timestamps are written with `utc_slot_key()` (UTC slot start,
`YYYY-MM-DDTHH:MM:SSZ`) and read with `parse_utc()` (naive = HA local time); storage lookups
compare instants (SQLite `julianday()` of the stored key against window bounds computed in
Python), never ISO strings with different offsets or a float julian-day distance; the
Nordpool lookup returns the row of the slot's UTC hour, as `TrainingInputs` does. Never build slot times as `date + n * 15 min` or index a day's prices
with `hour * 4 + minute // 15`, and never call naive `datetime.now()` — use `dt_util.now()`. They round on the UTC timeline, so
never round with `dt.replace(minute=...)` or add minutes to a local datetime inline.

## Bias Correction Formula

Each 15-minute slot has an additive offset (currency/kWh) per lead-time bucket
(`LEAD_TIME_BUCKETS`), the mean of the raw model's recent errors (#15, #118, #203;
`ml/bias.py`):

```
raw_error = stored_price + stored_bias_offset - actual    # predictions.bias_offset
offset[slot][bucket] = mean(raw_error)                    # the bucket's last N measured days
corrected_price = raw_price - offset[slot][bucket]        # bucket = the prediction's own lead time
```

`offset > 0` → model overpredicts → subtract. `offset < 0` → model underpredicts → add.
Every stored prediction keeps the offset subtracted from it, so the raw error is known and
nothing is smoothed on top (the EMA of before #203 lagged the bias by ~10 days and added to
the error after a change of sign). **No bucket has an offset since #206**: `BIAS_WINDOW_DAYS`
is empty because on 14 live DK1 days every trailing offset (per slot or pooled, any window)
raised the error; tests turn the #203 windows on with the `bias_windows` fixture. A window
without 3 errors from its last N days gives no offset, and no bucket uses another's. Offsets are set
at each match and refreshed before every forecast run (`refresh_bias_offsets`).
`bias_accuracy` holds the error sums with and without the correction, for
`scripts/live_report.py`. Prices can be negative: never clamp predictions at 0 and never
divide by a price. Never invent a different correction scheme.

## Solar Scaling Factor

A learned EMA ratio between Solcast's estimate and actual inverter output:

```python
solar_scale = EMA(actual_power / solcast_estimate)
```

Updated every prediction run and persisted, but not applied to the price model since #17
(there is no site-solar feature; scaling only prediction rows would break consistency).

## Confidence Score

- **Phase 1 — Heuristic** (< 5 samples): `base = 0.80 - wind_penalty - solar_penalty -
weekend - days_ahead`, floor `0.30`.
- **Phase 2 — Learned** (≥ 5 samples): `confidence = max(0.10, 1.0 - (MAE / mean(|actual|)))`
  minus forecast temperature/wind error penalties (max `-0.15` each).

## Storage Schema

SQLite database at `/config/.storage/open_spot_forecast_{region}_learning.db`.

| Table                  | Key                                                    | Content                                                                 |
| ---------------------- | ------------------------------------------------------ | ----------------------------------------------------------------------- |
| `predictions`          | `id` (autoincrement)                                   | Pending predictions awaiting comparison                                 |
| `error_metrics`        | `hour` (0-95)                                          | Per-slot error arrays                                                   |
| `bias_correction`      | `(hour, bucket)`                                       | Additive bias offsets per slot and lead-time bucket (schema v5, v9)     |
| `spot_prices`          | `timestamp` (UTC key)                                  | The model's price history per UTC slot (#24); `price_history` is legacy |
| `weather_history`      | `timestamp` (UTC key)                                  | 15-min weather snapshots, keyed by UTC slot start (`…Z`)                |
| `meta`                 | `key`                                                  | Training state, schema version                                          |
| `lead_time_accuracy`   | `(date, bucket)`                                       | Daily per-lead-time error sums (rolling 30 days)                        |
| `evaluation`           | `(timestamp, target_hours)`                            | Per scored slot and lead time (12/24/48 h): prediction and actual (#36) |
| `external_forecasts`   | `(start, source, stored_at)`                           | Other integrations' forecasts awaiting scoring (#120)                   |
| `external_accuracy`    | `(source, date, bucket)`                               | Daily error sums per external source and bucket (#120)                  |
| `external_slot_errors` | `(start, bucket, source)`                              | Per scored slot: mean error of each source and of the model (#157)      |
| `umm_messages`         | `(message_id, version)`                                | Every UMM outage message version for the area (#123)                    |
| `umm_periods`          | `(message_id, version, unit, event_start, event_stop)` | A version's unavailable MW per unit and period                          |

Migrations are versioned in `meta.schema_version` and run once at startup: v5 resets the
multiplicative bias factors (`ml/bias_storage.py`), v6 discards consumer-price learning
data (`ml/spot_migration.py`), v7 rewrites weather snapshot timestamps as UTC slot keys
(`ml/weather_migration.py`), v8 stores the price history per UTC slot (`ml/price_storage.py`),
v9 keys the bias offsets by lead-time bucket (`ml/bias_storage.py`). The legacy JSON format
(`open_spot_forecast_DK1_learning.json`) only contributes its training state.

## File Size Rules

Hard limit for the integration: **30 KiB (30,720 bytes) AND 1000 lines** per Python file;
`scripts/` and `tests/` get twice that. `CODE_QUALITY_STANDARDS.md` → File Size Limits is the
single statement of the rule. `./scripts/quality.sh file-size` (`scripts/check_file_size.py`)
enforces it in `all`, in CI and as a pre-commit hook. If a file exceeds either limit, split
it before adding more features.

## Documentation Style

Docs live in `docs/` and are organized by responsibility, not by theme. The canonical docs
are `architecture.md`, `ml_documentation.md`, `self_learning.md`, `persistence.md`,
`stromligning_integration.md`, and `using_existing_sensors.md`. Any change that alters
behaviour must update the docs that describe it in the same PR.

## Sensor Wiring

To wire a new external entity into OSF, follow the full stack in order:

1. `const.py` — add a `CONF_*` key (and default entity-id string where sensible)
2. `config_flow.py` — add to the `sensors` step schema and options flow `init` step
3. `translations/en.json` — add `data` label for both `config.step.sensors` and `options.step.init`
4. `translations/da.json` — add the Danish translation
5. `sensor_reader.py` — add a `read_*` method on `SensorReader`
6. `sensor_entities.py` — add the entity to `SensorEntities` (and `sensor_config()`); `updater.py` —
   read the value in `ForecastUpdater._read_weather()` and pass it into `weather_data`

Always check `docs/using_existing_sensors.md` first for the verified entity list.

## Testing Rules

- Use mock-based approach (`MagicMock`/`AsyncMock`) — compatible with Windows.
- Config flow tests: fresh install, reconfigure, abort-on-duplicate, validation errors.
- Entity tests: assert `unique_id`, `device_info`, `native_value`,
  `native_unit_of_measurement`, `state`, `extra_state_attributes`.
- Float comparisons: `pytest.approx()` in tests, epsilon guard in production.
- ML tests: feature extraction, model output shape, bias-correction convergence, storage
  round-trip, schema migration.
- DST days: use the `dst_day` fixture (parametrized over 2026-03-29, 92 slots, and
  2026-10-25, 100 slots), `spring_forward_day` or `fall_back_day` from `tests/conftest.py`
  (#279); never copy the dates. Do time arithmetic in UTC: an aware local datetime adds by
  wall clock.

## Logging

- Use `%`-formatting for logging (never f-strings) to avoid evaluating the string when the
  log level is suppressed.
- No component/platform name in log messages (added automatically).
- No period at the end of log messages.
- Never log API keys, tokens, usernames, or passwords.
- Restrict `_LOGGER.info` — use `_LOGGER.debug` for non-user-facing details.

## GitHub Operations — `gh` CLI Is Available

The `gh` CLI is installed and authenticated in the devcontainer (`/usr/bin/gh`). Use it for
GitHub API operations (PRs, issues, reviews, branches, releases). GitHub MCP tools are not
present in every session — never assume they exist. Prefer `rtk gh ...` to cut output
tokens. Pass multiline bodies via `--body-file`, never as an inline shell argument.

## Shared Checkout — One Worktree per Session (#55)

`/workspaces/osf` is shared by concurrent agent sessions and the user. Never run
`git checkout` / `switch` / `pull` / `rebase` / `reset` / `stash` there. Each task runs in
its own worktree, `git worktree add /workspaces/worktrees/osf-<issue> -b <branch>
origin/main` (the `osf-worktrees` volume), and is removed after the merge
(`git worktree remove`, `git branch -D`). `scripts/quality.sh` namespaces the mypy, ruff
and pytest caches per worktree path. Procedure: `osf-pre-flight`, `osf-pr-workflow`.

## Home Assistant Marketplace Replaces HACS (#244)

Home Assistant 2026.11 ships HACS in core as the **Marketplace**. HACS installs migrate on the first start. OSF is not in the hacs/default catalog, so new users add it with **Add from link**. The catalog PR is the maintainer's call (it must come from the owner's personal account).

What the Marketplace reads (verified for HSEM, woopstar/hsem#1354, against `homeassistant/components/marketplace`):

- `hacs.json` is read **from the release tag**. A release whose `homeassistant` is newer than the running core is refused. `main` declares `2026.10.0`, the core CI pins and tests against. Bump it (and `OLDEST_SUPPORTED_HOMEASSISTANT` in `tests/test_marketplace_metadata.py`) when the code needs a newer core.
- The version shown and compared is the release **`tag_name`** (`v1.0.0`), never the manifest `version`. The manifest `version` only has to be loadable (CalVer/SemVer/SimpleVer/BuildVer/PEP 440). `release.yml` writes the tag version into the ZIP only, so the tagged tree keeps `0.2.0-beta1`. That is harmless: from the tree the Marketplace only reads `domain`, `name`, `codeowners` and `config_flow`. Do not change the release flow for this.
- The HACS action's `brands` check passes with `custom_components/open_spot_forecast/brand/icon.png` (256 px) and `icon@2x.png` (512 px), copies of `assets/`. The release ZIP is built from the integration folder, so they ship. `hacs-validate.yml` has no `ignore`; the catalog does not accept ignored checks.
- `manifest.json` `categories` is `["energy.energy_prices"]`, from the published integration category list. hassfest rejects a parent (`energy`) next to its subcategory.
