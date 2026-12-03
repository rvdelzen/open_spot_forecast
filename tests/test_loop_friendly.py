"""``loop_friendly()`` shortens the GIL switch interval during heavy jobs.

It must only change how threads take turns: the interval is lowered while a
heavy executor job runs and restored after it (also after an error, nested
and with overlapping jobs), and the trained model and its predictions are
bit-identical with and without it.
"""

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from homeassistant.util import dt as dt_util

from custom_components.open_spot_forecast.ml import loop_friendly as module
from custom_components.open_spot_forecast.ml.loop_friendly import (
    LOOP_FRIENDLY_SWITCH_INTERVAL,
    loop_friendly,
)
from custom_components.open_spot_forecast.ml.predictor import SpotPricePredictor
from custom_components.open_spot_forecast.price_output import PriceOutput
from custom_components.open_spot_forecast.sensor import MLPredictionSensor


@pytest.fixture(autouse=True)
def restore_switch_interval() -> Iterator[float]:
    """Give every test the default interval and put the real one back after."""
    original = sys.getswitchinterval()
    sys.setswitchinterval(0.005)
    yield 0.005
    sys.setswitchinterval(original)


def test_interval_is_lowered_inside_and_restored_after() -> None:
    assert sys.getswitchinterval() == pytest.approx(0.005)
    with loop_friendly():
        assert sys.getswitchinterval() == pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL)
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert module._SWITCH_INTERVAL.active_jobs == 0


def test_interval_is_restored_when_the_job_raises() -> None:
    with pytest.raises(RuntimeError), loop_friendly():
        raise RuntimeError("training failed")
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert module._SWITCH_INTERVAL.active_jobs == 0


def test_nested_jobs_restore_the_original_interval_once() -> None:
    with loop_friendly():
        with loop_friendly():
            assert module._SWITCH_INTERVAL.active_jobs == 2
        # The inner job ending must not restore it under the outer one
        assert sys.getswitchinterval() == pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL)
    assert sys.getswitchinterval() == pytest.approx(0.005)


def test_overlapping_threads_restore_after_the_last_one() -> None:
    first_in, second_in = threading.Event(), threading.Event()
    first_may_leave, second_may_leave = threading.Event(), threading.Event()

    def job(entered: threading.Event, leave: threading.Event) -> None:
        with loop_friendly():
            entered.set()
            leave.wait(5)

    first = threading.Thread(target=job, args=(first_in, first_may_leave))
    second = threading.Thread(target=job, args=(second_in, second_may_leave))
    first.start()
    first_in.wait(5)
    second.start()
    second_in.wait(5)
    assert module._SWITCH_INTERVAL.active_jobs == 2

    first_may_leave.set()
    first.join(5)
    # The second job is still running: the interval stays low
    assert sys.getswitchinterval() == pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL)
    second_may_leave.set()
    second.join(5)
    assert sys.getswitchinterval() == pytest.approx(0.005)


def test_an_already_lower_interval_is_left_alone_and_restored() -> None:
    sys.setswitchinterval(0.00002)
    with loop_friendly():
        assert sys.getswitchinterval() == pytest.approx(0.00002)
    assert sys.getswitchinterval() == pytest.approx(0.00002)


# --- the heavy jobs use it, and their results do not change --------------------


def _hass(tmp_path: Path) -> Mock:
    hass = Mock()
    hass.config.path.return_value = str(tmp_path / ".storage")
    hass.async_create_background_task = lambda coro, _name: coro.close()
    return hass


@pytest.fixture
def make_predictor(tmp_path: Path) -> Iterator[Callable[[str], SpotPricePredictor]]:
    """Return a factory of predictors, each with its own database."""
    created: list[SpotPricePredictor] = []

    def make(name: str) -> SpotPricePredictor:
        (tmp_path / name).mkdir()
        predictor = SpotPricePredictor(_hass(tmp_path / name), "NL")
        created.append(predictor)
        return predictor

    yield make
    for predictor in created:
        predictor.storage.close()


def _history(days: int = 12) -> list[dict[str, Any]]:
    """Return days of varied, deterministic 15-minute prices."""
    rng = np.random.default_rng(5)
    today = dt_util.now().date()
    return [
        {
            "date": (today - timedelta(days=days - n)).isoformat(),
            "prices": [
                round(
                    0.1
                    + 0.05 * np.sin(slot / 15)
                    + 0.01 * (n % 3)
                    + rng.normal(0, 0.01),
                    5,
                )
                for slot in range(96)
            ],
        }
        for n in range(days)
    ]


def _trees(predictor: SpotPricePredictor) -> list[tuple[np.ndarray, ...]]:
    return [
        (
            tree.feature,
            tree.threshold,
            tree.default_left,
            tree.left,
            tree.right,
            tree.value,
        )
        for tree in predictor.price_model.trees
    ]


def test_training_and_predictions_are_identical_with_and_without(
    make_predictor: Callable[[str], SpotPricePredictor],
) -> None:
    """The same inputs give bit-identical trees and predictions."""
    weather: dict[str, Any] = {}
    prices = [0.1 + 0.001 * slot for slot in range(96)]
    now = dt_util.now()

    def run(name: str) -> SpotPricePredictor:
        predictor = make_predictor(name)
        predictor.price_history = _history()
        # The same clock for both runs: slot times and lead times depend on it
        with patch.object(dt_util, "now", return_value=now):
            assert predictor.predict(weather, prices, forecast_days=2) is True
        return predictor

    # Without: predict() with the context manager replaced by a no-op
    with patch(
        "custom_components.open_spot_forecast.ml.predictor.loop_friendly",
        nullcontext,
    ):
        plain = run("plain")
    wrapped = run("wrapped")

    assert plain.is_trained and wrapped.is_trained
    assert plain.training_samples == wrapped.training_samples >= 12 * 96
    assert len(wrapped.price_model.trees) == len(plain.price_model.trees) > 0
    for got, want in zip(_trees(wrapped), _trees(plain), strict=True):
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g, w)
    assert len(wrapped.predictions) == len(plain.predictions) > 0
    assert [p["price"] for p in wrapped.predictions] == [
        p["price"] for p in plain.predictions
    ]
    assert [p["confidence"] for p in wrapped.predictions] == [
        p["confidence"] for p in plain.predictions
    ]
    assert wrapped.holdout_mae == plain.holdout_mae
    assert wrapped.holdout_rmse == plain.holdout_rmse


def test_predict_runs_with_the_short_interval(
    make_predictor: Callable[[str], SpotPricePredictor],
) -> None:
    predictor = make_predictor("interval")
    seen: list[float] = []

    def spy(*args: Any, **kwargs: Any) -> bool:
        seen.append(sys.getswitchinterval())
        return True

    with patch.object(SpotPricePredictor, "_predict", spy):
        predictor.predict({}, [0.1] * 96)

    assert seen == [pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL)]
    assert sys.getswitchinterval() == pytest.approx(0.005)


def test_save_all_runs_with_the_short_interval(
    make_predictor: Callable[[str], SpotPricePredictor],
) -> None:
    predictor = make_predictor("save")
    seen: list[float] = []
    real_ensure = predictor.storage._ensure_conn

    def spy() -> Any:
        seen.append(sys.getswitchinterval())
        return real_ensure()

    with patch.object(predictor.storage, "_ensure_conn", spy):
        predictor.storage.save_all({"error_metrics": {}, "bias_correction": {}})

    assert seen
    assert all(value == pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL) for value in seen)
    assert sys.getswitchinterval() == pytest.approx(0.005)


def test_build_state_runs_with_the_short_interval() -> None:
    """The forecast sensor builds its state and attributes loop-friendly."""
    predictor = MagicMock()
    predictor.predictions = []
    sensor = MLPredictionSensor(
        MagicMock(),
        MagicMock(entry_id="test"),
        {"ml_predictor": predictor, "tariffs": None},
        "DKK",
        PriceOutput(vat=0.25, surcharge=0.1, precision=4),
        168,
    )
    now = datetime(2026, 9, 24, 8, 5, tzinfo=UTC)
    seen: dict[str, float] = {}

    def value(_now: datetime) -> float | None:
        seen["value"] = sys.getswitchinterval()
        return 1.0

    def attributes(_now: datetime) -> dict[str, Any]:
        seen["attributes"] = sys.getswitchinterval()
        return {"predictions": []}

    with (
        patch.object(sensor, "_state_value", value),
        patch.object(sensor, "_state_attributes", attributes),
    ):
        state = sensor._build_state(now)

    assert state == (pytest.approx(1.0), {"predictions": []})
    assert seen == {
        "value": pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL),
        "attributes": pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL),
    }
    assert sys.getswitchinterval() == pytest.approx(0.005)
