# Retrain schedule and the saved model

## Problem

Training the price model (180-day window, ~17k samples) costs about 107 s of
CPU on a Home Assistant Green. It used to run on almost every forecast run:
the 6-hourly `update_forecasts` (00:10, 06:10, 12:10, 18:10), every
tomorrow-prices refresh after ~13:00, a new history day, and every restart —
because Open-Meteo revises the zone weather every few hours, so "training
inputs changed" was nearly always true, and the trained trees were kept in
memory only.

## Where training and prediction happen

| Step                | Code                                                                                                                                                        | When                                        |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Forecast run        | `ForecastUpdater.update_forecasts` / `async_initial_fetch` / `check_tomorrow_prices` / `new_day` (`updater.py`) → executor job `SpotPricePredictor.predict` | 6-hourly, tomorrow prices, startup, new day |
| Store known prices  | `RetrainMixin.record_training_prices` (`ml/retraining.py`)                                                                                                  | every run (cheap)                           |
| **Decision**        | `RetrainMixin.retrain_reason()`                                                                                                                             | every run                                   |
| **Training**        | `RetrainMixin.retrain()` → `ModelMixin._train_models()` (`ml/models.py`): holdout copy, price model, near-term model, stage-1 models                        | only when the decision says so              |
| **Prediction**      | `ModelMixin._generate_predictions()`: builds features with `build_feature_row()` from the fresh prices/weather/prognoses and walks the saved trees          | every run                                   |
| Save learning state | `LearningStorage.save_all` (SQLite)                                                                                                                         | after every run                             |
| Save model          | `RetrainMixin.save_model_file()` → `ml/model_storage.py` (`.storage/open_spot_forecast_<region>_model.npz`)                                                 | after a promoted training                   |
| Load model          | `SpotPricePredictor._load_learning_data()` → `restore_saved_model()`                                                                                        | setup / restart                             |

Before this change nothing but `is_trained`, `training_samples` and the
metrics was persisted, so the first forecast after every restart retrained.
Prediction never needs training data: it needs the trees, the gas band edges
(and the stage-1 models with the cross-border model) plus the _current_
feature rows, all of which are now restored from the model file. The
`loop_friendly()` wrappers around `predict`, `save_all` and the sensor state
build (see [loop_friendly_training.md](loop_friendly_training.md)) are kept.

## Options

| Option             | Values                                    | Default     |
| ------------------ | ----------------------------------------- | ----------- |
| `retrain_interval` | `every_run`, `daily`, `weekly`, `monthly` | `every_run` |
| `retrain_hour`     | local hour 0–23                           | `3`         |

Why `every_run` is the default: it is the previous behaviour — exactly
`needs_retraining()` on main (retrain when the model is missing or its inputs
changed since `last_trained_at`) — so an upgrade changes nothing for existing
installs. `daily`, `weekly` and `monthly` are opt-in, e.g. `monthly` to keep a
month between trainings (`retrain_interval: monthly`).

Both are in the options flow ("Configure") with English and Danish
translations. Entries without them (all existing installs) use the defaults;
nothing is migrated and the entry data is untouched. Changing them reloads
the entry (as every option does) but does not retrain.

## Decision (`retrain_reason`)

1. **No usable model → train now, at any hour** (`no_model`): `is_trained`
   false, no trees, or no `last_trained_at`. This covers a first install, a
   missing/corrupt model file, a different feature set (`FEATURE_NAMES`) or
   file format, another integration or model semantics version, changed
   hyperparameters, and model-changing options — the stored `model_options`
   (`cross_border`, `training_days`, `near_term`, `outages`) or the
   cross-border zones differ from the running ones, so the file is rejected
   at load (see [When a saved model is not used](#when-a-saved-model-is-not-used)).
   A different region has its own file.
2. **`every_run`** (default): retrain when `last_data_update > last_trained_at` (the
   old behaviour, at any hour).
3. **`daily` / `weekly` / `monthly`**: train in the first run of the
   `retrain_hour` (local, Home Assistant's time zone) when `days` local
   calendar dates have passed since `last_trained_at` (1 / 7 / 30). Dates, not
   durations, are compared, so training time drift never skips a night.
4. Otherwise predict only: no `fit` call is made.

A time listener at `retrain_hour`:10 runs `update_forecasts` so a run exists
in that hour (hours 0, 6, 12 and 18 are already covered by the 6-hourly run;
no extra listener with `every_run`). If Home Assistant is down in the
retrain hour, the next night after it starts is the next chance (a missing
model is trained at startup regardless). A candidate rejected by the
promotion gate (the old model is kept) does **not** move `last_trained_at` with `daily`, `weekly` or `monthly`,
neither in memory nor in `meta`, so `retrain_reason()` still says `scheduled`
at the next retrain hour and the candidate is retried the next night; other
runs only predict. An accepted candidate sets `last_trained_at` to the time
training started. The exception is `every_run` (the default), which has no
schedule: like main (#275) it marks a rejected candidate as trained too, so
the same data is not retrained on every run, and new data triggers the next
attempt.

## When a saved model is not used

A saved model must mean the same to the code that loads it as to the code
that trained it. `RetrainMixin.load_model_file()` therefore compares the
file's header with the running integration, and a mismatch makes the file
unusable: the next forecast run trains (`no_model`), at any hour, and the new
model replaces the file. Three checks cover what the feature names and the
model options do not:

1. **Integration version.** The header stores the installed version
   (`manifest.json`, read by Home Assistant's loader and passed to the
   predictor at setup, so nothing reads the file in the event loop). Every
   upgrade or downgrade to another release retrains once. A release that
   changes how a feature is built, or a default, never serves the old trees.
2. **`MODEL_SEMANTICS_VERSION`** (`ml/model_storage.py`). The manifest
   version in the repository only changes in a release: the release workflow
   writes the tag into the zip, and `main` keeps the previous value. An
   install from `main`, a dev checkout and two commits between releases
   therefore share one version, and check 1 sees no difference. The constant
   covers that. **Bump it in every change that alters what the trees mean
   without renaming a feature or changing the file layout**: how a feature
   is built (gas band coding, the near-term lag input, NaN handling), which
   rows are trained on, the target. `MODEL_FILE_VERSION` stays for the file
   layout.
3. **Hyperparameters.** Every model in the file must have the parameters of
   `create_price_model()`. A retrain copies the live model's parameters
   (`ModelMixin._candidate_model()`), so without this check a restored model
   would hand the old `n_estimators`, learning rate or depth to every later
   training, the near-term model included. The check works without a version
   bump.

Without a usable model the promotion gate accepts the first candidate
unless it is not finite, as on a first install. A restored model keeps its
holdout MAE (`meta`), so the gate applies to the first retrain after a
restart.

### A failed save

The model file is written to `…_model.npz.tmp` and renamed. If the write or
the rename fails, the temporary file is removed and the previous file stays.
`last_trained_at` goes to `meta` only after the model file is saved. After a
failed save the new model serves until the restart (in memory, with its own
training time); the restart then loads the previous file with the previous
`last_trained_at`, never an old model with a new time.

## After upgrading

The first start after the upgrade to this version finds `is_trained` in the
database but no model file, so it **trains once** (reason `no_model`), saves
the model and `last_trained_at`, and from then on follows the schedule (with
the default `every_run`: whenever the inputs changed; with `monthly`, 30 days
later at 03:xx). Later restarts load the model file and do not retrain. Every
later upgrade to another release also trains once at its first forecast run
(check 1 above); before this change every restart did.

## Diagnostics

`training_info()` (config entry diagnostics `model`, and the attributes of
the learning-metrics sensor) now has `last_trained_at` (UTC),
`retrain_interval`, `retrain_hour` and `next_scheduled_retrain` (local; null
with `every_run`).

## Not included

A manual "retrain now" action: delete
`.storage/open_spot_forecast_<region>_model.npz` and reload the entry (a
missing model is trained at the next run), or, with a scheduled interval, set
`retrain_interval: every_run` once.
