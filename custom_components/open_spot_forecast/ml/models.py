"""Model training and prediction generation."""

import logging
import time
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np

from homeassistant.util import dt as dt_util

from ..const import NEAR_TERM_REGIONS
from ..price_series import known_prices
from ..time_slots import first_prediction_slot, slot_start_in_day
from .base import PredictorBase
from .features import (
    FEATURE_NAMES,
    build_feature_vector,
    optional_float,
    with_masked_nordpool,
)
from .gas_price import gas_band_edges, gas_bands
from .gbm import NumpyGradientBoosting
from .intervals import with_bounds
from .lead_time import prediction_bucket
from .price_lags import (
    NEAR_TERM_DAYS,
    PriceLagIndex,
    near_term_inputs,
    slot_start,
)
from .promotion import (
    REJECTED_ERROR,
    ModelSnapshot,
    previous_mae_to_beat,
    rejection_reason,
)

_LOGGER = logging.getLogger(__name__)


# meta keys of the latest training's holdout metrics (see _train_models)
HOLDOUT_META_KEYS = ("holdout_mae", "holdout_rmse", "holdout_trained_at")

# Production hyperparameters, chosen with the backtest (docs/ml_documentation.md)
# for every installation; there is no per-installation search any more (#92)
DEFAULT_N_ESTIMATORS = 200
DEFAULT_LEARNING_RATE = 0.05
DEFAULT_MAX_DEPTH = 3
# About one day of 15-minute slots: a leaf never describes a single day's noise
MIN_SAMPLES_LEAF = 100

# meta keys of the removed hyperparameter optimization (#92); deleted at startup
OBSOLETE_HPO_META_KEYS = (
    "hpo_n_estimators",
    "hpo_learning_rate",
    "hpo_max_depth",
    "hpo_best_mae",
    "hpo_counter",
)


def create_price_model(
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> NumpyGradientBoosting:
    """Return an untrained price model; defaults are the production hyperparameters.

    Used by ``SpotPricePredictor`` and the dev backtest
    (``scripts/backtest.py``), so both evaluate the same model
    configuration. Leaf count and L2 regularization keep their
    ``NumpyGradientBoosting`` defaults.
    """
    return NumpyGradientBoosting(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=42,
    )


class ModelMixin(PredictorBase):
    """Training and prediction methods.

    Designed to be mixed into SpotPricePredictor — all attributes
    referenced via self are provided by the owning class.
    """

    def _model_inputs(self, features: list[dict], train: bool = False) -> np.ndarray:
        """Return the price model's input rows for feature dicts.

        The ``build_feature_vector`` columns, the gas price as its band
        among the training rows' prices (``train`` sets the bands, #202),
        and, with the cross-border model (#29), one stage-1 price column per
        neighbour: out of sample for training rows (``train`` refits stage
        1), forecasts otherwise.
        """
        X = np.array(
            [build_feature_vector(feature) for feature in features], dtype=float
        ).reshape(len(features), len(FEATURE_NAMES))
        # The gas price as its band among the training rows' prices (#202)
        if train:
            self.gas_edges = gas_band_edges(X, len(self.price_history))
        X = gas_bands(X, self.gas_edges)
        cross = self.cross_border
        if cross is None:
            return X
        starts = [datetime.fromisoformat(feature["start"]) for feature in features]
        columns = cross.fit(starts) if train else cross.predict(starts)
        return np.column_stack([X, columns])

    def _near_term(
        self, features: list[dict], rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the near-term model's rows and which slots it serves (#135).

        The rows are the price model's ``rows`` with each slot's price in
        the same slot of its reference day (``PriceLagIndex``, from the
        stored price history): the day before a training row's day, the
        last known day for a prediction row. The model serves the slots
        whose lag is at most ``NEAR_TERM_DAYS`` old.
        """
        lags = PriceLagIndex.from_days(self.price_history, self.tz)
        starts = [slot_start(feature) for feature in features]
        return (
            near_term_inputs(rows, lags.column(starts)),
            lags.near_term(starts, NEAR_TERM_DAYS),
        )

    def _candidate_model(self) -> NumpyGradientBoosting:
        """Return an untrained model with the live price model's parameters."""
        return NumpyGradientBoosting(**self.price_model.get_params())

    def _fit_near_model(
        self, features: list[dict], X: np.ndarray, y: np.ndarray
    ) -> NumpyGradientBoosting:
        """Return a near-term model fitted on the price model's rows plus the lag.

        Only in ``NEAR_TERM_REGIONS``. Elsewhere, and after a failed fit, it
        is untrained: the price model then serves every forecast day.
        """
        model = self._candidate_model()
        if self.region not in NEAR_TERM_REGIONS:
            return model
        try:
            model.fit(*with_masked_nordpool(self._near_term(features, X)[0], y))
        except Exception as err:
            _LOGGER.warning(
                "Near-term price model not trained, the price model serves "
                "every forecast day: %s",
                err,
            )
            model = create_price_model()
        return model

    def _snapshot_models(self) -> ModelSnapshot:
        """Return the live models and their training state, for a rollback."""
        cross = self.cross_border
        return ModelSnapshot(
            price_model=self.price_model,
            near_model=self.near_model,
            gas_edges=self.gas_edges,
            training_samples=self.training_samples,
            stage1=cross.snapshot() if cross is not None else None,
            stage1_fit_seconds=cross.fit_seconds if cross is not None else None,
        )

    def _restore_models(self, snapshot: ModelSnapshot) -> None:
        """Serve the models of a snapshot again (a rejected or failed retrain)."""
        self.price_model = snapshot.price_model
        self.near_model = snapshot.near_model
        self.gas_edges = snapshot.gas_edges
        self.training_samples = snapshot.training_samples
        if self.cross_border is not None and snapshot.stage1 is not None:
            self.cross_border.restore(snapshot.stage1, snapshot.stage1_fit_seconds)

    def _train_models(self) -> None:
        """Train a candidate on all stored price history and promote it if good.

        Training rows come from ``get_all_historical_prices`` (stored
        actuals and prognoses), never from the current forecast's features.
        Today's prices must already be in price_history (see
        RetrainMixin.record_training_prices). The candidate price model and
        near-term model (#135) are fitted into new objects. They replace the
        live models only if the candidate passes ``rejection_reason`` (#275);
        a rejected or failed candidate leaves the live models, their holdout
        metrics and the stage-1 models serving.
        """
        began = time.monotonic()
        snapshot = self._snapshot_models()
        # The live model to keep; none without a usable saved model at the
        # start (retraining.py) or after a failed first fit
        had_model = self.is_trained and bool(self.price_model.trees)
        try:
            # Get ALL historical prices and features (multi-day training)
            all_prices, all_features = self.get_all_historical_prices()

            if len(all_prices) < 24:
                _LOGGER.debug(
                    "Not enough historical data to train models (need 24, have %d)",
                    len(all_prices),
                )
                return

            _LOGGER.info(
                "Training on %d samples from %d days of history",
                len(all_prices),
                len(self.price_history),
            )

            X = self._model_inputs(all_features, train=True)
            y = np.array(all_prices, dtype=float)

            # Chronological train/test split (80/20), used only to measure
            # holdout error with a copy of the model on the oldest 80 %.
            # Each side gets its rows' Nordpool-masked copies (#91) after the
            # split, so both copies of a row stay on the same side.
            split_idx = int(0.8 * len(X))
            X_train, y_train = with_masked_nordpool(X[:split_idx], y[:split_idx])
            X_test, y_test = with_masked_nordpool(X[split_idx:], y[split_idx:])

            holdout_model = self._candidate_model()
            holdout_model.fit(X_train, y_train)

            # Evaluate
            y_pred = holdout_model.predict(X_test)
            mae = float(np.mean(np.abs(y_test - y_pred)))
            rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))

            previous_mae = previous_mae_to_beat(
                had_model, self.holdout_mae, len(all_prices)
            )
            reason = rejection_reason(y_test, y_pred, mae, previous_mae)
            if reason is not None:
                self._reject_candidate(snapshot, had_model, reason, mae)
                return

            # The live model trains on all rows, so the most recent days
            # (closest to what is being predicted) are part of it
            price_model = self._candidate_model()
            price_model.fit(*with_masked_nordpool(X, y))
            near_model = self._fit_near_model(all_features, X, y)
            self.price_model, self.near_model = price_model, near_model

            seconds = time.monotonic() - began
            _LOGGER.info(
                "ML model trained in %.1f s: holdout MAE=%.2f, RMSE=%.2f, "
                "samples=%d, days=%d",
                seconds,
                mae,
                rmse,
                len(all_prices),
                len(self.price_history),
            )

            self.is_trained = True
            self.training_samples = len(all_prices)
            self._store_holdout_metrics(mae, rmse)
            self._store_training_info(seconds)

        except Exception as err:
            _LOGGER.error("Error training ML models: %s", err, exc_info=True)
            self._reject_candidate(snapshot, had_model, REJECTED_ERROR, None)

    def _reject_candidate(
        self,
        snapshot: ModelSnapshot,
        had_model: bool,
        reason: str,
        mae: float | None,
    ) -> None:
        """Keep the live models after a rejected or failed retrain (#275).

        With a live model it keeps serving with its holdout metrics and
        durations. Without one the predictor stays untrained (heuristic
        forecast) and the holdout metrics and durations are cleared.
        """
        self._restore_models(snapshot)
        self._store_rejection(reason, mae)
        if had_model:
            _LOGGER.warning(
                "Retrained price model rejected (%s): candidate holdout MAE=%s, "
                "live model's holdout MAE=%s; keeping the live model",
                reason,
                "n/a" if mae is None else f"{mae:.4f}",
                "n/a" if self.holdout_mae is None else f"{self.holdout_mae:.4f}",
            )
            return
        _LOGGER.warning(
            "Price model not trained (%s, holdout MAE=%s); using the heuristic "
            "forecast",
            reason,
            "n/a" if mae is None else f"{mae:.4f}",
        )
        self.is_trained = False
        self.near_model = create_price_model()
        self._store_holdout_metrics(None, None)
        self._store_training_info(None)

    def _store_holdout_metrics(self, mae: float | None, rmse: float | None) -> None:
        """Keep the latest training's holdout MAE/RMSE and persist them in meta.

        ``None`` (a failed training) clears them, in memory and in meta, so a
        stale error is never shown for a model that is not in use.
        """
        if mae is None or rmse is None:
            self.holdout_mae = self.holdout_rmse = self.holdout_trained_at = None
        else:
            self.holdout_mae, self.holdout_rmse = mae, rmse
            self.holdout_trained_at = dt_util.utcnow()
        try:
            if self.holdout_trained_at is None:
                self.storage.delete_meta_keys(HOLDOUT_META_KEYS)
            else:
                self.storage.save_meta_dict(
                    {
                        "holdout_mae": mae,
                        "holdout_rmse": rmse,
                        "holdout_trained_at": self.holdout_trained_at.isoformat(),
                    }
                )
        except Exception as err:
            _LOGGER.warning("Could not store the holdout metrics: %s", err)

    def _restore_holdout_metrics(self, data: dict[str, Any]) -> None:
        """Restore the holdout metrics from loaded meta data (None if invalid)."""
        mae = optional_float(data.get("holdout_mae"))
        rmse = optional_float(data.get("holdout_rmse"))
        trained_at = dt_util.parse_datetime(str(data.get("holdout_trained_at", "")))
        if mae is None or rmse is None or trained_at is None:
            self.holdout_mae = self.holdout_rmse = self.holdout_trained_at = None
            return
        self.holdout_mae, self.holdout_rmse = mae, rmse
        self.holdout_trained_at = dt_util.as_utc(trained_at)

    def holdout_metrics(self) -> dict[str, Any]:
        """Return the latest training's holdout MAE/RMSE and when it ran.

        The errors are in the model's unit (raw spot price excl. VAT,
        currency/kWh), from a copy of the model fitted on the oldest 80 % of
        the history and scored on the newest 20 %. All None before the first
        successful training.
        """
        trained_at = self.holdout_trained_at
        return {
            "holdout_mae": self.holdout_mae,
            "holdout_rmse": self.holdout_rmse,
            "holdout_trained_at": trained_at.isoformat() if trained_at else None,
        }

    def _generate_predictions(
        self, features: list[dict], forecast_days: int, interval_minutes: int
    ) -> None:
        """Generate predictions using trained models."""
        self.predictions = []
        self.confidence_scores = []

        _LOGGER.info("Generating predictions for %d features", len(features))

        # Log feature statistics
        if features:
            sample_feature = features[0]
            _LOGGER.info(
                "Sample feature keys: %s",
                list(sample_feature.keys())[:10],
            )
            _LOGGER.info(
                "Sample feature values: hour=%s, wind=%s, solar=%s, consumption=%s",
                sample_feature.get("hour"),
                sample_feature.get("wind_speed_mean"),
                sample_feature.get("solar_generation"),
                sample_feature.get("consumption_forecast"),
            )

        # One batch call: walking every tree once per slot costs ~100x more
        feature_vectors = self._model_inputs(features)
        raw_prices = (
            self.price_model.predict(feature_vectors) if features else np.empty(0)
        )
        # The first forecast days come from the near-term model (#135)
        if features and self.near_model.trees:
            near_rows, near_term = self._near_term(features, feature_vectors)
            if near_term.any():
                raw_prices[near_term] = self.near_model.predict(near_rows[near_term])
        # The lead time of every prediction of this run is measured from now
        now = dt_util.now()
        # The offsets as of today: a window without recent errors has none
        self.refresh_bias_offsets(now.date())
        # The p10/p90 bands' error quantiles of the last scored days (#280)
        self.refresh_interval_quantiles(now.date())

        for idx, feature in enumerate(features):
            feature_vector = feature_vectors[idx].tolist()

            # Log first few feature vectors
            if idx < 3:
                _LOGGER.info(
                    "Feature vector %d (NaN = unknown input): %s",
                    idx,
                    feature_vector,
                )

            price = float(raw_prices[idx])

            start = feature.get("start")

            # Log first few predictions
            if idx < 3:
                _LOGGER.info(
                    "Prediction %d: start=%s, raw_price=%.4f",
                    idx,
                    start,
                    price,
                )

            # Subtract the bias offset of the 15-min slot (0-95) and of this
            # prediction's lead time (#118). Additive and never clamped:
            # prices can be zero or negative
            hour = feature.get("hour", 0)
            minute = feature.get("minute", 0)
            slot = hour * 4 + minute // 15
            bucket = prediction_bucket(str(start), now)
            offset = self._bias_offset(slot, bucket) or 0.0
            price = self.apply_bias_correction(price, slot, bucket)
            confidence = round(self._estimate_confidence(feature), 2)

            prediction: dict[str, Any] = {
                "start": start,
                "end": feature.get("end"),
                "price": price,
                "confidence": confidence,
                "model": "GradientBoosting",
            }
            # p10/p90 bounds from past errors, never clamped at 0 (#280)
            with_bounds(
                prediction, self.prediction_interval(price, offset, slot, bucket)
            )
            self.predictions.append(prediction)

            self.confidence_scores.append(confidence)

            # Store prediction for self-learning (with forecast weather)
            if start:
                self.store_prediction_for_learning(
                    start,
                    price,
                    confidence,
                    bias_offset=offset,
                    forecast_temp=feature.get("temperature"),
                    forecast_wind=feature.get("wind_speed_mean"),
                    forecast_cloud=feature.get("cloud_coverage"),
                )

        _LOGGER.info(
            "Generated %d predictions, price range: %.4f - %.4f",
            len(self.predictions),
            min(p["price"] for p in self.predictions) if self.predictions else 0,
            max(p["price"] for p in self.predictions) if self.predictions else 0,
        )

        # Force WAL checkpoint so predictions survive process restart
        self.storage.checkpoint()
        pred_count = self.storage.count_predictions()
        _LOGGER.info(
            "Prediction storage: %d total predictions in database after this run",
            pred_count,
        )

        # Log first 5 predictions with timestamps for debugging
        if self.predictions:
            _LOGGER.info("First 5 predictions:")
            for i, pred in enumerate(self.predictions[:5]):
                _LOGGER.info(
                    "  [%d] start=%s, price=%.4f, confidence=%.2f",
                    i,
                    pred.get("start"),
                    pred.get("price", 0),
                    pred.get("confidence", 0),
                )

    def _generate_heuristic_predictions(
        self,
        historical_prices: Sequence[float | None],
        forecast_days: int,
        interval_minutes: int,
        known_data_end_time: datetime | None = None,
    ) -> None:
        """Generate predictions using simple heuristics (fallback)."""
        self.predictions = []
        self.confidence_scores = []

        _LOGGER.info(
            "Generating heuristic predictions with %d historical prices",
            len(historical_prices),
        )
        # Slots missing in the source (None) carry no price
        known = known_prices(historical_prices)
        if not known:
            _LOGGER.warning("No historical prices for heuristic predictions")
            return

        # Use historical average with time-of-day adjustment. The pattern
        # reads the aligned series, so every slot keeps its own local hour
        avg_price = float(np.mean(known))
        hourly_pattern = self._extract_hourly_pattern(historical_prices)

        _LOGGER.info(
            "Heuristic: avg_price=%.4f, hourly_pattern_length=%d",
            avg_price,
            len(hourly_pattern),
        )

        start_time = first_prediction_slot(
            dt_util.utcnow(), known_data_end_time, interval_minutes
        )

        intervals_per_day = (24 * 60) // interval_minutes

        for day in range(forecast_days):
            for interval in range(intervals_per_day):
                dt = start_time + timedelta(
                    days=day, minutes=interval * interval_minutes
                )
                dt_local = dt_util.as_local(dt)

                hour = dt_local.hour

                # Apply hourly pattern
                if hour < len(hourly_pattern):
                    price = avg_price * hourly_pattern[hour]
                else:
                    price = avg_price

                # Reduce confidence for further predictions
                confidence = max(0.3, 1.0 - (day * 0.1))

                dt_end = dt + timedelta(minutes=interval_minutes)
                dt_end_local = dt_util.as_local(dt_end)
                start_str = dt_local.isoformat()
                end_str = dt_end_local.isoformat()

                self.predictions.append(
                    {
                        "start": start_str,
                        "end": end_str,
                        "price": price,
                        "confidence": confidence,
                        "model": "heuristic",
                    }
                )

                self.confidence_scores.append(confidence)

                # Store prediction for self-learning
                self.store_prediction_for_learning(start_str, price, confidence)

        _LOGGER.info(
            "Generated %d heuristic predictions, price range: %.4f - %.4f",
            len(self.predictions),
            min(p["price"] for p in self.predictions) if self.predictions else 0,
            max(p["price"] for p in self.predictions) if self.predictions else 0,
        )

    def _extract_hourly_pattern(
        self, prices: Sequence[float | None], first_day: date | None = None
    ) -> list[float]:
        """Return each local hour's mean price relative to the mean over hours.

        Args:
            prices: Prices on the 15-minute grid from local midnight of
                ``first_day`` on, day after day (92/96/100 slots per day),
                None for a slot missing in the source.
            first_day: Local date of the first slot; today by default.

        Returns:
            24 factors, one per local hour. Every known slot counts for its
            real local hour (``slot_start_in_day``), so a missing slot or a
            DST day never shifts the others. An hour without prices gets the
            neutral factor 1.0, and so does every hour if the mean is not
            positive.
        """
        day = first_day if first_day is not None else dt_util.now().date()
        hour_prices: list[list[float]] = [[] for _ in range(24)]
        for index, price in enumerate(prices):
            if price is not None:
                hour_prices[slot_start_in_day(day, index).hour].append(price)

        hourly_avg = {
            hour: float(np.mean(values))
            for hour, values in enumerate(hour_prices)
            if values
        }
        if not hourly_avg:
            return [1.0] * 24

        # Normalize
        overall_avg = float(np.mean(list(hourly_avg.values())))
        if not overall_avg > 0:
            return [1.0] * 24
        return [
            hourly_avg[hour] / overall_avg if hour in hourly_avg else 1.0
            for hour in range(24)
        ]

    def _estimate_confidence(self, feature: dict) -> float:
        """Estimate prediction confidence using learned error metrics.

        Uses the slot's MAE relative to its price scale, the mean absolute
        actual price, when sufficient learning data exists, then adjusts for
        volatility (per-slot EMA of MAE) and weather forecast accuracy. The
        scale is positive for negative prices too, so slots that clear at or
        below zero still get a learned confidence. Falls back to a heuristic
        based on feature quality and forecast distance.
        """
        hour = feature.get("hour", 0)
        minute = feature.get("minute", 0)
        slot = hour * 4 + minute // 15

        # Use learned metrics if we have enough data for this slot
        if slot in self.error_metrics:
            metrics = self.error_metrics[slot]
            if metrics["count"] >= 5:
                mae = float(np.mean(metrics["abs_errors"]))
                price_scale = float(np.mean(np.abs(metrics["actuals"])))
                if price_scale > 1e-9:
                    error_ratio = mae / price_scale
                    learned_confidence = max(0.1, 1.0 - error_ratio)

                    # --- Volatility adjustment ---
                    # Higher per-slot volatility → lower confidence
                    vol = self.volatility_mae.get(slot)
                    if vol is not None and vol > 0:
                        vol_ratio = vol / price_scale
                        # Reduce confidence proportional to volatility
                        # Volatility of 50% of mean → ~0.15 reduction
                        learned_confidence -= min(0.25, vol_ratio * 0.3)

                    # Penalize for inaccurate weather forecasts
                    fc_temp_errs = metrics.get("forecast_temp_errors", [])
                    fc_wind_errs = metrics.get("forecast_wind_errors", [])
                    if fc_temp_errs:
                        avg_temp_err = float(np.mean(fc_temp_errs))
                        # >2°C forecast error → reduce confidence
                        learned_confidence -= min(0.15, avg_temp_err * 0.05)
                    if fc_wind_errs:
                        avg_wind_err = float(np.mean(fc_wind_errs))
                        # >3 m/s forecast error → reduce confidence
                        learned_confidence -= min(0.15, avg_wind_err * 0.03)

                    return round(max(0.1, learned_confidence), 2)

        # Fallback: heuristic based on feature quality and forecast distance
        confidence = 0.8  # Base confidence

        # No weather forecast or market prognosis for the slot
        if feature.get("wind_speed_mean") is None:
            confidence -= 0.2
        if feature.get("solar_generation") is None:
            confidence -= 0.1
        if feature.get("is_weekend", 0) == 1:
            confidence -= 0.05

        start = feature.get("start")
        if start:
            try:
                dt = datetime.fromisoformat(start)
                # Clamp: the current slot started in the past (.days == -1)
                days_ahead = max(0, (dt - dt_util.now()).days)
                confidence -= days_ahead * 0.05
            except ValueError, TypeError:
                pass

        return max(0.3, min(1.0, confidence))
