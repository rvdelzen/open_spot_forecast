"""Machine learning predictor for spot prices."""

import logging
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from ..const import DEFAULT_TRAINING_DAYS, NEIGHBOURS
from ..price_series import is_invalid_price_series, known_prices
from ..time_slots import SLOT_MINUTES, parse_utc
from .bias import BiasMixin
from .catch_up import CatchUpMixin
from .cross_border import CrossBorderModels
from .external_forecasts import ExternalForecastMixin
from .features import FeatureMixin, optional_float
from .gas_price import GasPriceIndex
from .intervals import IntervalMixin
from .lead_time import LeadTimeMixin
from .learning import LearningMixin
from .loop_friendly import loop_friendly
from .models import ModelMixin, create_price_model
from .numpy_models import NumpyRandomForest
from .outages import OutageIndex, outage_source_kind
from .retrain_schedule import RetrainSchedule
from .retraining import RetrainMixin
from .storage import LearningStorage
from .training_info import TrainingInfoMixin
from .zone_weather import ZoneWeatherIndex, zone_points

_LOGGER = logging.getLogger(__name__)


class SpotPricePredictor(
    FeatureMixin,
    ModelMixin,
    BiasMixin,
    LearningMixin,
    CatchUpMixin,
    LeadTimeMixin,
    IntervalMixin,
    ExternalForecastMixin,
    RetrainMixin,
    TrainingInfoMixin,
):
    """ML-based spot price predictor using weather and historical price data."""

    def __init__(
        self,
        hass: HomeAssistant,
        region: str,
        tz_name: str = "Europe/Copenhagen",
        training_days: int = DEFAULT_TRAINING_DAYS,
        cross_border: bool = False,
        retrain_schedule: RetrainSchedule | None = None,
        integration_version: str | None = None,
    ):
        """Initialize the predictor.

        Args:
            hass: Home Assistant instance.
            region: Price region (bidding zone).
            tz_name: The region's time zone.
            training_days: Days of price history the model trains on (#24).
            cross_border: Use the two-stage cross-border model (#29), for a
                region with ``NEIGHBOURS``.
            retrain_schedule: When the model is retrained (default: every_run,
                the previous behaviour; see ``retrain_schedule.py``).
            integration_version: The installed version (the manifest's). A
                model saved by another version is retrained, not loaded.
        """
        self.hass = hass
        self.region = region
        self.tz = dt_util.get_time_zone(tz_name) or UTC
        self.predictions = []
        self.confidence_scores = []

        # ML models (pure numpy implementations)
        self.wind_model = NumpyRandomForest(
            n_estimators=100, max_depth=10, random_state=42
        )
        self.solar_model = NumpyRandomForest(
            n_estimators=100, max_depth=10, random_state=42
        )
        self.price_model = create_price_model()
        # Near-term model (#135): the price model's inputs plus yesterday's
        # price in the same slot, for the first NEAR_TERM_DAYS forecast days
        self.near_model = create_price_model()

        # Feature scalers (simple numpy-based scaling)
        self.wind_scaler = {"mean": 0, "std": 1}
        self.solar_scaler = {"mean": 0, "std": 1}
        self.price_scaler = {"mean": 0, "std": 1}

        # Solar scaling: learned ratio of actual_power / solcast_estimate
        self.solar_scale = 1.0
        self._solar_scale_samples = 0

        # Training status
        self.is_trained = False
        self.training_samples = 0

        # Retrain tracking (see retraining.py): retrain when training inputs
        # changed after last_trained_at
        self.last_trained_at: datetime | None = None
        self.retrain_schedule = retrain_schedule or RetrainSchedule()
        self.integration_version = integration_version
        self._prices_updated_at: datetime | None = None

        # Holdout error of the last successful training (see
        # ModelMixin._train_models), persisted in meta; None before one
        self.holdout_mae: float | None = None
        self.holdout_rmse: float | None = None
        self.holdout_trained_at: datetime | None = None
        # Its duration, and since when the model options are what they are
        # (see training_info.py), persisted in meta
        self.training_seconds: float | None = None
        self.stage1_seconds: float | None = None
        self.model_options_since: datetime | None = None
        self._model_options_stored: str | None = None

        # A retrain can take minutes and forecast runs can overlap, so
        # serialize predict() — two threads must never fit the same model
        self._predict_lock = threading.Lock()

        # Self-learning: error tracking (predictions stored in SQLite)
        self.error_metrics = {}  # Track prediction errors by hour
        # Additive bias offsets per slot and lead-time bucket (#118, bias.py)
        self.bias_correction = {}
        self.volatility_mae: dict[int, float] = {}  # Per-slot volatility (EMA of MAE)
        # The gas price band edges of the last training (#202)
        self.gas_edges = np.empty(0)
        self.price_history = []  # Store historical prices for multi-day training
        # Days of price history kept and trained on (the training window)
        self.max_history_days = training_days
        # Live MAE/RMSE per lead-time bucket (see lead_time.py)
        self.lead_time_accuracy: dict[str, dict[str, float | int]] = {}
        # Recent slots' day-ahead prediction next to the actual price (#36)
        self.evaluation: list[dict[str, Any]] = []
        # The same series per lead time in EVALUATION_LEAD_TIMES (#113)
        self.evaluation_snapshots: dict[float, list[dict[str, Any]]] = {}
        # The day-ahead prediction of the current and coming slots (#113)
        self.day_ahead_predictions: dict[str, float] = {}
        # Live accuracy of the external forecasts per source and bucket (#120)
        self.external_accuracy: dict[str, dict[str, dict[str, float | int]]] = {}
        # The p10/p90 bands' error quantiles per (bucket, local hour) (#280)
        self.interval_quantiles: dict[tuple[str, int], tuple[float, float]] = {}

        # Storage for persistence
        self.storage = LearningStorage(hass, region)
        # Two-stage cross-border model (#29): the neighbours' stage-1 models
        self.cross_border = (
            CrossBorderModels(region, self.tz, self.storage)
            if cross_border and region in NEIGHBOURS
            else None
        )

        # Note: Learning data is loaded asynchronously in __init__.py

    def predict(
        self,
        weather_data: dict,
        historical_prices: Sequence[float | None],
        forecast_days: int = 7,
        interval_minutes: int = 15,
        known_data_end_time: datetime | None = None,
    ) -> bool:
        """Generate price predictions using ML models.

        Args:
            weather_data: Dictionary containing wind and solar forecasts
            historical_prices: List of historical spot prices
            forecast_days: Number of days to forecast (1-7)
            interval_minutes: Prediction interval in minutes (default 15)
            known_data_end_time: Timestamp after which to start predicting.
                No predictions will be generated for times we already
                have actual/committed prices for. If None, starts at
                the current slot (see first_prediction_slot).

        Returns:
            Whether a new forecast was generated. Without usable prices the
            previous forecast is kept, minus its past slots (#277), and
            nothing is stored for self-learning again.
        """
        # Training, prediction and storing run here, in an executor thread: keep
        # the event loop responsive meanwhile (docs/loop_friendly_training.md)
        with loop_friendly(), self._predict_lock:
            return self._predict(
                weather_data,
                historical_prices,
                forecast_days,
                interval_minutes,
                known_data_end_time,
            )

    def _predict(
        self,
        weather_data: dict,
        historical_prices: Sequence[float | None],
        forecast_days: int,
        interval_minutes: int,
        known_data_end_time: datetime | None,
    ) -> bool:
        """Generate price predictions; the caller holds _predict_lock."""
        try:
            _LOGGER.info(
                "Starting ML prediction with %d historical prices, forecast_days=%d",
                len(historical_prices),
                forecast_days,
            )

            # Validate input data (None marks a slot missing in the source)
            # No prices from any source (#277): keep the last good forecast
            if not known_prices(historical_prices):
                _LOGGER.warning("No known prices, keeping the previous predictions")
                self._drop_past_predictions(dt_util.utcnow())
                return False

            # All-zero or non-finite prices come from a failing source: don't
            # store, train or predict on them, keep the previous predictions
            if is_invalid_price_series(historical_prices):
                _LOGGER.warning(
                    "Known prices are all zero or not finite, "
                    "keeping the previous predictions"
                )
                self._drop_past_predictions(dt_util.utcnow())
                return False

            # Learn the solar scaling factor: how does actual output compare
            # to Solcast? Not a price model input (see docs/ml_documentation.md)
            self._update_solar_scale(weather_data)

            # Generate time-based features
            time_features = self._generate_time_features(
                forecast_days, interval_minutes, known_data_end_time
            )

            # Build every slot's row with the same builder training uses
            all_features = self._combine_features(
                time_features,
                weather_data,
                self._zone_index(weather_data),
                GasPriceIndex(weather_data.get("gas_price") or []),
                self._outage_index(weather_data.get("outages")),
            )

            _LOGGER.info(
                "Generated %d feature sets, model trained: %s",
                len(all_features),
                self.is_trained,
            )

            # Train only when there is no usable model or the schedule says so;
            # every other run predicts with the saved model
            if len(known_prices(historical_prices)) > 24:
                self.record_training_prices(historical_prices)
                if (reason := self.retrain_reason()) is not None:
                    _LOGGER.info(
                        "Training ML models (%s; data updated %s, last trained %s)",
                        reason,
                        self.last_data_update,
                        self.last_trained_at,
                    )
                    self.retrain()
                else:
                    _LOGGER.debug(
                        "Predicting with the model trained %s; next retrain %s",
                        self.last_trained_at,
                        self.next_scheduled_retrain(),
                    )

            # Generate predictions
            if self.is_trained:
                _LOGGER.info("Using trained ML model for predictions")
                self._generate_predictions(
                    all_features, forecast_days, interval_minutes
                )
            else:
                # Fallback to simple heuristic if not enough training data
                _LOGGER.info("Using heuristic fallback for predictions")
                self._generate_heuristic_predictions(
                    historical_prices,
                    forecast_days,
                    interval_minutes,
                    known_data_end_time,
                )

            _LOGGER.info(
                "Generated %d predictions for %d days",
                len(self.predictions),
                forecast_days,
            )

            # Log sample predictions
            if self.predictions:
                sample = self.predictions[0]
                _LOGGER.info(
                    "Sample prediction: start=%s, price=%.4f, confidence=%.2f",
                    sample.get("start"),
                    sample.get("price", 0),
                    sample.get("confidence", 0),
                )
            return True

        except Exception as err:
            _LOGGER.error("Error generating ML predictions: %s", err, exc_info=True)
            self.predictions = []
            self.confidence_scores = []
            return False

    def _drop_past_predictions(self, now: datetime) -> None:
        """Remove the predictions of slots that ended before ``now`` (#277).

        A kept forecast is a new list, so the forecast sensor rebuilds its
        series; its predictions were stored for self-learning when they
        were made and are not stored again.
        """
        kept = []
        for prediction in self.predictions:
            start = parse_utc(prediction.get("start"))
            end = parse_utc(prediction.get("end"))
            if end is None and start is not None:
                end = start + timedelta(minutes=SLOT_MINUTES)
            if end is not None and end > now:
                kept.append(prediction)
        self.predictions = kept
        self.confidence_scores = [p.get("confidence", 0.0) for p in kept]

    def _zone_index(self, weather_data: dict) -> ZoneWeatherIndex:
        """Return the zone weather (#22) of the stored Open-Meteo rows, by slot."""
        return ZoneWeatherIndex(
            weather_data.get("zone_weather") or [], zone_points(self.region)
        )

    def _outage_index(self, rows: list[dict[str, Any]] | None) -> OutageIndex | None:
        """Return the outages (#123, #138) of stored rows; None where not used.

        Only regions with an outage source (``outage_source_kind``: Nord
        Pool's UMMs or ENTSO-E's documents, where the backtest found they
        help) have the features, in training and prediction alike, so
        elsewhere both phases leave them unknown rather than 0; so do both
        before any message is stored.
        """
        if not rows or outage_source_kind(self.region) is None:
            return None
        return OutageIndex(rows)

    def _update_solar_scale(self, weather_data: dict) -> None:
        """Update the EMA of actual solar output / Solcast's estimate for today."""
        solcast = weather_data.get("solcast_forecast") or weather_data.get(
            "solar_forecast"
        )
        estimate = (
            optional_float(solcast.get("estimate_today"))
            if isinstance(solcast, dict)
            else None
        )
        actual = optional_float(weather_data.get("solar_power"))
        if actual is None or estimate is None or actual <= 0 or estimate <= 0:
            return
        ratio = actual / estimate
        if not 0.1 < ratio < 10.0:  # Sanity check
            return
        self._solar_scale_samples += 1
        alpha = min(0.3, 1.0 / max(1, self._solar_scale_samples))
        self.solar_scale = (1 - alpha) * self.solar_scale + alpha * ratio
        _LOGGER.debug(
            "Solar scale updated: %.3f (actual=%.0f, estimate=%.0f, samples=%d)",
            self.solar_scale,
            actual,
            estimate,
            self._solar_scale_samples,
        )

    def get_predictions_for_day(self, day_offset: int = 0) -> list[dict]:
        """Get predictions for a specific day."""
        target_date = dt_util.now() + timedelta(days=day_offset)
        target_str = target_date.strftime("%Y-%m-%d")

        return [
            p for p in self.predictions if p.get("start", "").startswith(target_str)
        ]

    def get_prediction_stats(self) -> dict[str, Any]:
        """Get statistics for predictions."""
        if not self.predictions:
            return {}

        prices = [p["price"] for p in self.predictions]
        confidences = [p["confidence"] for p in self.predictions]

        return {
            "min_price": min(prices),
            "max_price": max(prices),
            "mean_price": float(np.mean(prices)),
            "mean_confidence": float(np.mean(confidences)),
            "total_predictions": len(prices),
            "is_ml_model": self.is_trained,
            "training_samples": self.training_samples,
        }
