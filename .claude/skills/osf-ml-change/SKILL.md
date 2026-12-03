---
name: osf-ml-change
description: Activate when making any change to the OSF ML layer — feature vector, model, self-learning, bias correction, confidence scoring, or storage schema.
---

# OSF ML Change — Model, Features & Self-Learning

Activate this skill when touching **any file under `custom_components/open_spot_forecast/ml/`**:
`predictor.py`, `features.py`, `models.py`, `learning.py`, `gbm.py`, `numpy_models.py`, or
`storage.py`.

## Step 1: Read the ML Documentation

**Always read `docs/ml_documentation.md` and `docs/architecture.md` before
touching any ML code.** These are the source of truth for the model, feature
vector, and data flow.

## Step 2: Verify These Invariants for Every ML Change

Every ML change must satisfy ALL of these invariants:

- [ ] **Feature vector** — 26 canonical features; any add/remove is a model change
- [ ] **Slot granularity** — 96 slots (15-min), never assume hourly (0-23)
- [ ] **Bias correction** — additive offset per (slot, lead-time bucket): the mean of the raw errors (`price + stored bias_offset - actual`) of the bucket's last N measured days (`BIAS_WINDOW_DAYS` in `ml/bias.py`), applied as `price - offset`; no bucket is listed since #206 (every offset added error live), none without recent errors; never invent a new scheme, never clamp at 0
- [ ] **Solar scaling** — EMA of `actual_power / solcast_estimate`; learned and persisted, not a price-model input (#17)
- [ ] **Feature consistency** — training and prediction rows both come from `build_feature_row()`; unknown inputs are NaN
- [ ] **Confidence score** — heuristic (< 5 samples) → learned (≥ 5 samples); floor respected
- [ ] **Training vs prediction segmentation** — both phases use forecasts: stored Open-Meteo zone weather (archived for past days, #23) and Nordpool prognoses; `weather_history` only scores the local forecast
- [ ] **Storage schema** — `predictions`, `error_metrics`, `bias_correction`, `price_history`, `weather_history`, `meta`; migrations versioned
- [ ] **Saved model** — a change to how a feature is built, which rows are trained on or the target, without renaming a feature, bumps `MODEL_SEMANTICS_VERSION` (`ml/model_storage.py`), or installs keep predicting with trees trained the old way (`docs/retrain_schedule.md`)
- [ ] **Float comparisons** — epsilon guard (`abs(x) > 1e-9`) in production, `pytest.approx()` in tests
- [ ] **No blocking calls** — offload model training via `hass.async_add_executor_job()`

## Step 3: Update the Docs If Semantics Change

If a change intentionally alters the model, feature vector, bias-correction
formula, confidence logic, or storage schema, **update the relevant doc in the
same PR**:

- `docs/ml_documentation.md` — model, features, data sources, confidence
- `docs/self_learning.md` — learning loop, bias correction, metrics
- `docs/persistence.md` — schema, migrations
- `docs/architecture.md` — data flow, component layout

Docs and implementation must never diverge silently.

## Step 4: Add or Update Tests

Add tests covering the affected invariants. Every ML change must have regression
test coverage for:

- Feature extraction correctness
- Model training / prediction output shape
- Bias correction convergence
- Storage round-trip (save/load)
- Schema migration

## Step 5: Check File Size

Hard limit: 30 KiB AND 1000 lines per integration file (`CODE_QUALITY_STANDARDS.md` → File
Size Limits). Check before PR:

```bash
./scripts/quality.sh file-size
```

## Definition of Done for ML Work

- [ ] `docs/ml_documentation.md` read and understood
- [ ] All invariants verified
- [ ] Docs updated if semantics changed
- [ ] Tests added or updated
- [ ] Model/feature changes: before/after `./scripts/quality.sh backtest` tables in the PR
- [ ] Docs and implementation are consistent
- [ ] Lint, typing, quality, and test checks pass
