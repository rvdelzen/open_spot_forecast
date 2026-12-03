"""Shared type declarations for the SpotPricePredictor mixins.

The predictor is composed of three cooperating mixins (FeatureMixin,
ModelMixin, LearningMixin) whose methods freely reference each other's
attributes and methods via ``self``. mypy cannot see across those class
boundaries unless the shared surface is declared once. This base class
holds those declarations only — no runtime state or behaviour — so the
mixins inherit a consistent, fully-typed ``self``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, tzinfo
from typing import TYPE_CHECKING, Any

import numpy as np

from homeassistant.core import HomeAssistant

from ..const import BIAS_FALLBACK_BUCKET
from .gbm import NumpyGradientBoosting
from .numpy_models import NumpyRandomForest
from .retrain_schedule import RetrainSchedule
from .storage import LearningStorage

if TYPE_CHECKING:
    from .cross_border import CrossBorderModels
    from .outages import OutageIndex


class PredictorBase:
    """Type-only base declaring the predictor's shared state and calls."""

    # --- Instance state, initialized in SpotPricePredictor.__init__ ---
    hass: HomeAssistant
    region: str
    tz: tzinfo
    predictions: list[dict[str, Any]]
    confidence_scores: list[float]
    wind_model: NumpyRandomForest
    solar_model: NumpyRandomForest
    price_model: NumpyGradientBoosting
    # The price model of the first forecast days, with a lagged price (#135)
    near_model: NumpyGradientBoosting
    wind_scaler: dict[str, float]
    solar_scaler: dict[str, float]
    price_scaler: dict[str, float]
    solar_scale: float
    _solar_scale_samples: int
    is_trained: bool
    training_samples: int
    last_trained_at: datetime | None
    retrain_schedule: RetrainSchedule
    # The installed integration version, kept in the saved model's header
    integration_version: str | None
    _prices_updated_at: datetime | None
    # Last successful training's holdout error (None before one)
    holdout_mae: float | None
    holdout_rmse: float | None
    holdout_trained_at: datetime | None
    # The last successful training's duration and the model options (#178)
    training_seconds: float | None
    stage1_seconds: float | None
    model_options_since: datetime | None
    _model_options_stored: str | None
    # The latest retrain whose candidate was not promoted (#275); None before
    last_retrain_rejected_at: datetime | None = None
    last_retrain_rejected_reason: str | None = None
    last_retrain_rejected_mae: float | None = None
    error_metrics: dict[int, dict[str, Any]]
    # Additive bias offsets per slot and lead-time bucket (#118)
    bias_correction: dict[int, dict[str, float]]
    volatility_mae: dict[int, float]
    # The gas price band edges of the last training (#202, gas_price.py)
    gas_edges: np.ndarray
    price_history: list[dict[str, Any]]
    max_history_days: int
    storage: LearningStorage
    # Neighbours' stage-1 price models (#29); None when the option is off
    cross_border: CrossBorderModels | None
    lead_time_accuracy: dict[str, dict[str, float | int]]
    evaluation: list[dict[str, Any]]
    # The evaluation series per lead time in EVALUATION_LEAD_TIMES (#113)
    evaluation_snapshots: dict[float, list[dict[str, Any]]]
    # The day-ahead prediction of the current and coming slots, by UTC slot key
    day_ahead_predictions: dict[str, float]
    # Live accuracy of the external forecasts per source and bucket (#120)
    external_accuracy: dict[str, dict[str, dict[str, float | int]]]
    # The p10/p90 bands' error quantiles per (bucket, local hour) (#280)
    interval_quantiles: dict[tuple[str, int], tuple[float, float]]
    _prediction_insert_counter: int = 0

    # --- Cross-mixin methods, implemented in the sibling mixins ---
    def store_daily_prices(
        self, prices: Sequence[float | None], date: str | None = None
    ) -> bool:
        raise NotImplementedError

    def get_all_historical_prices(self) -> tuple[list[float], list[dict]]:
        raise NotImplementedError

    def store_prediction_for_learning(
        self,
        timestamp: str,
        predicted_price: float,
        confidence: float,
        forecast_temp: float | None = None,
        forecast_wind: float | None = None,
        forecast_cloud: float | None = None,
        bias_offset: float = 0.0,
    ) -> None:
        raise NotImplementedError

    def catch_up_learning(self) -> int:
        raise NotImplementedError

    def _update_bias_correction(self, slot: int, today: date) -> None:
        raise NotImplementedError

    def refresh_bias_offsets(self, today: date) -> None:
        raise NotImplementedError

    def _bias_offset(self, slot: int, bucket: str) -> float | None:
        raise NotImplementedError

    def apply_bias_correction(
        self, predicted_price: float, slot: int, bucket: str = BIAS_FALLBACK_BUCKET
    ) -> float:
        raise NotImplementedError

    def record_lead_time_accuracy(
        self, predictions: list[dict[str, Any]], actual_price: float
    ) -> None:
        raise NotImplementedError

    def record_interval_errors(
        self, slot_date: str, slot: int, errors: Mapping[str, Sequence[float]]
    ) -> None:
        raise NotImplementedError

    def refresh_interval_quantiles(self, today: date) -> None:
        raise NotImplementedError

    def prediction_interval(
        self, price: float, offset: float, slot: int, bucket: str
    ) -> tuple[float, float] | None:
        raise NotImplementedError

    def record_evaluation(
        self,
        slot_start: datetime,
        predictions: list[dict[str, Any]],
        actual_price: float,
    ) -> None:
        raise NotImplementedError

    def record_external_accuracy(
        self,
        slot_start: datetime,
        predictions: list[dict[str, Any]],
        actual_price: float,
    ) -> None:
        raise NotImplementedError

    def _train_models(self) -> None:
        raise NotImplementedError

    def holdout_metrics(self) -> dict[str, Any]:
        raise NotImplementedError

    def _outage_index(self, rows: list[dict[str, Any]] | None) -> OutageIndex | None:
        raise NotImplementedError

    def _restore_holdout_metrics(self, data: dict[str, Any]) -> None:
        raise NotImplementedError

    def _store_training_info(self, seconds: float | None) -> None:
        raise NotImplementedError

    def _restore_training_info(self, data: dict[str, Any]) -> None:
        raise NotImplementedError

    def _store_rejection(self, reason: str, mae: float | None) -> None:
        raise NotImplementedError

    def training_info(self) -> dict[str, Any]:
        raise NotImplementedError

    def model_options(self) -> dict[str, Any]:
        raise NotImplementedError

    async def restore_saved_model(self, data: dict[str, Any]) -> None:
        raise NotImplementedError

    def next_scheduled_retrain(self, now: datetime | None = None) -> datetime | None:
        raise NotImplementedError
