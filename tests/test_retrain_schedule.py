"""Tests for the retrain schedule and the saved model (docs/retrain_schedule.md)."""

import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from homeassistant.util import dt as dt_util

from custom_components.open_spot_forecast.config_flow import (
    OpenSpotForecastOptionsFlow,
)
from custom_components.open_spot_forecast.const import (
    CONF_REGION,
    CONF_RETRAIN_HOUR,
    CONF_RETRAIN_INTERVAL,
    DEFAULT_RETRAIN_HOUR,
    DEFAULT_RETRAIN_INTERVAL,
    RETRAIN_EVERY_RUN,
    RETRAIN_INTERVALS,
)
from custom_components.open_spot_forecast.ml.features import FEATURE_NAMES
from custom_components.open_spot_forecast.ml.gbm import NumpyGradientBoosting
from custom_components.open_spot_forecast.ml.models import create_price_model
from custom_components.open_spot_forecast.ml.predictor import SpotPricePredictor
from custom_components.open_spot_forecast.ml.retrain_schedule import RetrainSchedule
from custom_components.open_spot_forecast.ml.retraining import (
    REASON_DATA_CHANGED,
    REASON_NO_MODEL,
    REASON_SCHEDULED,
)

TZ = ZoneInfo("Europe/Copenhagen")


def local(day: int, hour: int, minute: int = 10, month: int = 9) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=TZ)


# --- RetrainSchedule ---------------------------------------------------------


def test_defaults_are_every_run_at_three() -> None:
    schedule = RetrainSchedule.from_options({}, {})
    assert (schedule.interval, schedule.hour) == ("every_run", 3)
    assert schedule.every_run
    assert (DEFAULT_RETRAIN_INTERVAL, DEFAULT_RETRAIN_HOUR) == ("every_run", 3)


def test_scheduled_intervals_are_opt_in() -> None:
    for interval, days in (("daily", 1), ("weekly", 7), ("monthly", 30)):
        schedule = RetrainSchedule.from_options({CONF_RETRAIN_INTERVAL: interval})
        assert (schedule.interval, schedule.days) == (interval, days)


def test_options_win_over_data_and_invalid_values_fall_back() -> None:
    got = RetrainSchedule.from_options(
        {CONF_RETRAIN_INTERVAL: "weekly"}, {CONF_RETRAIN_HOUR: "5"}
    )
    assert (got.interval, got.hour) == ("weekly", 5)
    bad = RetrainSchedule.from_options(
        {CONF_RETRAIN_INTERVAL: "x", CONF_RETRAIN_HOUR: 99}
    )
    assert (bad.interval, bad.hour) == ("every_run", 3)
    junk = RetrainSchedule.from_options({CONF_RETRAIN_HOUR: "abc"})
    assert junk.hour == 3


@pytest.mark.parametrize(
    ("interval", "age_days", "due"),
    [
        ("daily", 0, False),
        ("daily", 1, True),
        ("weekly", 6, False),
        ("weekly", 7, True),
        ("monthly", 29, False),
        ("monthly", 30, True),
        ("monthly", 90, True),
    ],
)
def test_interval_elapsed_or_not(interval: str, age_days: int, due: bool) -> None:
    schedule = RetrainSchedule(interval=interval, hour=3)
    now = local(30, 3)
    # Trained at 03:10:20, i.e. a few seconds later in the hour than now
    last = (now - timedelta(days=age_days)).replace(second=20, minute=30)
    assert schedule.is_due(now, last) is due


def test_only_the_retrain_hour_is_due() -> None:
    schedule = RetrainSchedule(interval="daily", hour=3)
    last = local(1, 3)
    assert schedule.is_due(local(10, 3, 5), last)
    assert not schedule.is_due(local(10, 2, 59), last)
    assert not schedule.is_due(local(10, 4, 0), last)
    assert not schedule.is_due(local(10, 12), last)


def test_never_trained_is_due_in_the_hour_and_every_run_is_never_due() -> None:
    assert RetrainSchedule("monthly", hour=3).is_due(local(10, 3), None)
    legacy = RetrainSchedule(interval=RETRAIN_EVERY_RUN)
    assert legacy.every_run
    assert RetrainSchedule().every_run  # the default
    assert not legacy.is_due(local(10, 3), None)
    assert legacy.next_retrain(local(10, 3), None) is None


def test_last_training_is_compared_in_local_dates() -> None:
    """23:30 UTC is already the next local day in Copenhagen."""
    schedule = RetrainSchedule(interval="daily", hour=3)
    last = datetime(2026, 9, 9, 23, 30, tzinfo=UTC)  # 01:30 on the 10th, local
    assert not schedule.is_due(local(10, 3), last)
    assert schedule.is_due(local(11, 3), last)


def test_next_retrain() -> None:
    schedule = RetrainSchedule(interval="weekly", hour=3)
    assert schedule.next_retrain(local(10, 12), local(8, 3)) == local(15, 3, 0)
    # overdue: the next occurrence of the hour
    assert schedule.next_retrain(local(30, 12), local(8, 3)) == local(1, 3, 0, month=10)
    assert schedule.next_retrain(local(30, 1), local(8, 3)) == local(30, 3, 0)
    # never trained
    assert schedule.next_retrain(local(10, 2), None) == local(10, 3, 0)


# --- the predictor's decision --------------------------------------------------


def _hass(tmp_path: Path) -> Mock:
    async def run_inline(func: Callable[..., Any], *args: Any) -> Any:
        return func(*args)

    hass = Mock()
    hass.config.path.return_value = str(tmp_path / ".storage")
    hass.async_add_executor_job = run_inline
    return hass


def _predictor(tmp_path: Path, **kwargs: Any) -> SpotPricePredictor:
    return SpotPricePredictor(_hass(tmp_path), "DK1", **kwargs)


def _trained(predictor: SpotPricePredictor, when: datetime) -> None:
    """Give the predictor a fitted model trained at ``when``.

    It has the production hyperparameters: a saved model with other ones is
    not loaded again.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    predictor.price_model = create_price_model()
    predictor.price_model.fit(X, X[:, 0])
    predictor.is_trained = True
    predictor.last_trained_at = when.astimezone(UTC)


@pytest.fixture
def predictor(tmp_path: Path) -> Iterator[SpotPricePredictor]:
    predictor = _predictor(tmp_path, retrain_schedule=RetrainSchedule("monthly"))
    yield predictor
    predictor.storage.close()


def test_no_model_trains_at_any_hour(predictor: SpotPricePredictor) -> None:
    assert predictor.retrain_reason(local(10, 14)) == REASON_NO_MODEL


def test_untrained_flag_or_missing_trees_means_no_model(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(9, 3))
    predictor.is_trained = False
    assert predictor.retrain_reason(local(10, 14)) == REASON_NO_MODEL
    predictor.is_trained = True
    predictor.price_model = NumpyGradientBoosting()
    assert predictor.retrain_reason(local(10, 14)) == REASON_NO_MODEL


def test_a_model_without_a_training_time_is_retrained(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(9, 3))
    predictor.last_trained_at = None
    assert predictor.retrain_reason(local(10, 14)) == REASON_NO_MODEL


def test_monthly_model_is_kept_between_trainings(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(1, 3))
    # new data arrived since: irrelevant outside the legacy mode
    predictor._prices_updated_at = local(10, 13).astimezone(UTC)
    for hour in (0, 6, 12, 13, 18):
        assert predictor.retrain_reason(local(10, hour)) is None
    # in the retrain hour, but only 9 days old
    assert predictor.retrain_reason(local(10, 3)) is None


def test_monthly_model_is_retrained_in_the_hour_once_30_days_old(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(2, 3))
    assert predictor.retrain_reason(local(1, 3, month=10)) is None  # 29 days
    predictor.last_trained_at = local(1, 3).astimezone(UTC)
    assert predictor.retrain_reason(local(1, 4, month=10)) is None  # wrong hour
    assert predictor.retrain_reason(local(1, 3, month=10)) == REASON_SCHEDULED  # 30
    assert predictor.retrain_reason(local(1, 6, month=10)) is None


def test_legacy_every_run_retrains_when_the_data_changed(tmp_path: Path) -> None:
    predictor = _predictor(
        tmp_path, retrain_schedule=RetrainSchedule(interval=RETRAIN_EVERY_RUN)
    )
    try:
        _trained(predictor, local(10, 3))
        assert predictor.retrain_reason(local(10, 14)) is None
        predictor._prices_updated_at = local(10, 13).astimezone(UTC)
        assert predictor.retrain_reason(local(10, 14)) == REASON_DATA_CHANGED
        assert predictor.needs_retraining()
    finally:
        predictor.storage.close()


def test_diagnostics_show_last_trained_and_next_retrain(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(8, 3))
    with patch("homeassistant.util.dt.now", return_value=local(10, 12)):
        info = predictor.training_info()
    assert info["retrain_interval"] == "monthly"
    assert info["retrain_hour"] == 3
    assert info["last_trained_at"] == local(8, 3).astimezone(UTC).isoformat()
    assert info["next_scheduled_retrain"] == local(8, 3, 0, month=10).isoformat()
    other = predictor.storage.db_path.parent.parent / "other"
    other.mkdir()
    legacy = _predictor(
        other, retrain_schedule=RetrainSchedule(interval=RETRAIN_EVERY_RUN)
    )
    try:
        assert legacy.training_info()["next_scheduled_retrain"] is None
    finally:
        legacy.storage.close()


# --- predict-only runs never fit ------------------------------------------------


def _history_prices() -> list[float]:
    return [0.4 + (slot % 24) / 100 for slot in range(96)]


def test_predict_with_a_saved_model_does_not_fit(
    predictor: SpotPricePredictor,
) -> None:
    _trained(predictor, local(8, 3))
    prices = _history_prices()
    # Not the retrain hour, new data, restarts: always predict only
    for hour in (0, 6, 12, 13, 18):
        with (
            patch("homeassistant.util.dt.now", return_value=local(10, hour)),
            patch.object(predictor, "_train_models") as train,
            patch.object(NumpyGradientBoosting, "fit") as fit,
        ):
            predictor._prices_updated_at = dt_util.utcnow()
            assert predictor.predict({}, prices, 1, 60) is True
        train.assert_not_called()
        fit.assert_not_called()
        assert predictor.predictions


def test_predict_trains_in_the_scheduled_hour_and_without_a_model(
    predictor: SpotPricePredictor,
) -> None:
    prices = _history_prices() + [0.5] * 96
    with (
        patch("homeassistant.util.dt.now", return_value=local(10, 14)),
        patch.object(predictor, "_train_models") as train,
    ):
        predictor.predict({}, prices, 1, 60)
    train.assert_called_once()  # no model: at any hour

    _trained(predictor, local(1, 3) - timedelta(days=40))
    with (
        patch("homeassistant.util.dt.now", return_value=local(10, 3)),
        patch.object(predictor, "_train_models") as train,
    ):
        predictor.predict({}, prices, 1, 60)
    train.assert_called_once()


# --- the saved model --------------------------------------------------------------


def test_the_saved_model_survives_a_restart_and_predicts_identically(
    tmp_path: Path,
) -> None:
    first = _predictor(tmp_path)
    try:
        _trained(first, local(8, 3))
        first.gas_edges = np.array([1.0, 2.0])
        first.training_samples = 300
        first.save_model_file()
        n_features = first.price_model.n_features
        assert n_features is not None
        rows = np.random.default_rng(3).normal(size=(10, n_features))
        expected = first.price_model.predict(rows)
    finally:
        first.storage.close()

    second = _predictor(tmp_path)
    try:
        assert not second.has_usable_model()
        assert second.load_model_file(None) is True
        assert second.has_usable_model()
        assert second.last_trained_at == local(8, 3).astimezone(UTC)
        assert second.training_samples == 300
        np.testing.assert_array_equal(second.gas_edges, [1.0, 2.0])
        np.testing.assert_allclose(second.price_model.predict(rows), expected)
        assert second.retrain_reason(local(10, 14)) is None
    finally:
        second.storage.close()


def test_a_missing_corrupt_or_mismatching_model_is_not_used(tmp_path: Path) -> None:
    saver = _predictor(tmp_path)
    try:
        _trained(saver, local(8, 3))
        saver.save_model_file()
        path = saver.storage.model_path
    finally:
        saver.storage.close()

    # option change that changes the model: the training window
    other = _predictor(tmp_path, training_days=30)
    try:
        assert other.load_model_file(None) is False
        assert not other.has_usable_model()
        assert other.retrain_reason(local(10, 14)) == REASON_NO_MODEL
    finally:
        other.storage.close()

    # a cross-border setup does not accept a model without stage 1
    cross = _predictor(tmp_path, cross_border=True)
    try:
        assert cross.load_model_file(None) is False
    finally:
        cross.storage.close()

    path.write_bytes(b"not an npz file")
    corrupt = _predictor(tmp_path)
    try:
        assert corrupt.load_model_file(None) is False
    finally:
        corrupt.storage.close()

    path.unlink()
    missing = _predictor(tmp_path)
    try:
        assert missing.load_model_file(None) is False
    finally:
        missing.storage.close()


def test_a_feature_set_mismatch_is_not_used(tmp_path: Path) -> None:
    saver = _predictor(tmp_path)
    try:
        _trained(saver, local(8, 3))
        with patch(
            "custom_components.open_spot_forecast.ml.retraining.FEATURE_NAMES",
            ("a", "b"),
        ):
            saver.save_model_file()
        assert saver.load_model_file(None) is False
    finally:
        saver.storage.close()


def test_restoring_without_a_saved_model_clears_the_trained_flag(
    tmp_path: Path,
) -> None:
    """An upgrade: the database says trained, no model file exists yet."""
    predictor = _predictor(tmp_path)
    try:
        predictor.is_trained = True
        asyncio.run(predictor.restore_saved_model({}))
        assert predictor.is_trained is False
        assert predictor.retrain_reason(local(10, 14)) == REASON_NO_MODEL
    finally:
        predictor.storage.close()


def test_a_trained_model_is_saved_with_its_training_time(tmp_path: Path) -> None:
    predictor = _predictor(tmp_path)
    try:
        original = predictor.price_model

        def fake_train() -> None:
            predictor.price_model = NumpyGradientBoosting(n_estimators=2)
            predictor.price_model.fit(np.arange(60.0).reshape(30, 2), np.arange(30.0))
            predictor.is_trained = True

        with patch.object(predictor, "_train_models", side_effect=fake_train):
            predictor.retrain()
        assert predictor.price_model is not original
        assert predictor.storage.model_path.exists()
        meta = predictor.storage.load_all() or {}
        assert predictor.last_trained_at is not None
        assert meta["last_trained_at"] == predictor.last_trained_at.isoformat()
    finally:
        predictor.storage.close()


def test_a_rejected_retrain_keeps_the_saved_model_file(tmp_path: Path) -> None:
    predictor = _predictor(tmp_path)
    try:
        _trained(predictor, local(1, 3))
        with patch.object(predictor, "_train_models"):
            predictor.retrain()
        assert not predictor.storage.model_path.exists()  # live model unchanged
        assert predictor.last_trained_at is not None
    finally:
        predictor.storage.close()


def test_resetting_the_learning_data_removes_the_saved_model(tmp_path: Path) -> None:
    predictor = _predictor(tmp_path)
    try:
        _trained(predictor, local(8, 3))
        predictor.save_model_file()
        assert predictor.storage.model_path.exists()
        predictor.storage.clear_all()
        assert not predictor.storage.model_path.exists()
    finally:
        predictor.storage.close()


# --- options flow -----------------------------------------------------------------


def _options_flow(options: dict[str, Any] | None = None) -> Any:
    entry = MagicMock()
    entry.data = {CONF_REGION: "DK2"}
    entry.options = options or {}
    hass = Mock()
    hass.config_entries.async_get_known_entry.return_value = entry
    flow: Any = OpenSpotForecastOptionsFlow()
    flow.hass = hass
    flow.handler = "test_entry"
    flow.async_show_form = Mock(return_value={"type": "show_form"})
    flow.async_create_entry = Mock(return_value={"type": "create_entry"})
    return flow


@pytest.mark.asyncio
async def test_options_flow_defaults_are_every_run_at_three() -> None:
    """An existing entry without the options sees (and gets) the defaults."""
    flow = _options_flow()
    await flow.async_step_init()
    schema = flow.async_show_form.call_args.kwargs["data_schema"].schema
    interval = next(k for k in schema if str(k) == CONF_RETRAIN_INTERVAL)
    hour = next(k for k in schema if str(k) == CONF_RETRAIN_HOUR)
    assert interval.default() == "every_run"
    assert hour.default() == "3"
    assert schema[interval].config["options"] == list(RETRAIN_INTERVALS)
    assert "3" in schema[hour].config["options"]
    assert len(schema[hour].config["options"]) == 24


@pytest.mark.asyncio
async def test_options_flow_preselects_the_saved_schedule_and_stores_an_int() -> None:
    flow = _options_flow({CONF_RETRAIN_INTERVAL: "weekly", CONF_RETRAIN_HOUR: 5})
    await flow.async_step_init()
    form = flow.async_show_form.call_args.kwargs["data_schema"]
    schema = form.schema
    assert (
        next(k for k in schema if str(k) == CONF_RETRAIN_INTERVAL).default() == "weekly"
    )
    assert next(k for k in schema if str(k) == CONF_RETRAIN_HOUR).default() == "5"

    await flow.async_step_init(
        form({CONF_RETRAIN_HOUR: "4", CONF_RETRAIN_INTERVAL: "daily"})
    )
    saved = flow.async_create_entry.call_args.kwargs["data"]
    assert saved[CONF_RETRAIN_HOUR] == 4
    assert saved[CONF_RETRAIN_INTERVAL] == "daily"
