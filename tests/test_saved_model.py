"""The saved model is only used by the code and settings that trained it.

A saved model (``ml/model_storage.py``) outlives restarts and upgrades. It
is unusable, and the next forecast run trains (``no_model``), when the
integration version, the model semantics version or the hyperparameters
differ from the running ones. A failed save leaves no temporary file and no
new training time in ``meta`` (docs/retrain_schedule.md).
"""

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from homeassistant.util import dt as dt_util

from custom_components.open_spot_forecast.ml import model_storage
from custom_components.open_spot_forecast.ml.features import FEATURE_NAMES
from custom_components.open_spot_forecast.ml.gbm import NumpyGradientBoosting
from custom_components.open_spot_forecast.ml.model_storage import (
    MODEL_SEMANTICS_VERSION,
    load_model_file,
    save_model_file,
)
from custom_components.open_spot_forecast.ml.models import (
    DEFAULT_LEARNING_RATE,
    DEFAULT_N_ESTIMATORS,
    create_price_model,
)
from custom_components.open_spot_forecast.ml.predictor import SpotPricePredictor
from custom_components.open_spot_forecast.ml.retrain_schedule import RetrainSchedule
from custom_components.open_spot_forecast.ml.retraining import REASON_NO_MODEL

TRAINED = datetime(2026, 9, 8, 1, 0, tzinfo=UTC)
ML = "custom_components.open_spot_forecast.ml"


def _hass(tmp_path: Path) -> Mock:
    hass = Mock()
    hass.config.path.return_value = str(tmp_path / ".storage")
    hass.async_create_background_task = lambda coro, _name: coro.close()
    return hass


@pytest.fixture
def make_predictor(tmp_path: Path) -> Iterator[Callable[..., SpotPricePredictor]]:
    """Return a factory of predictors that share one storage directory."""
    created: list[SpotPricePredictor] = []

    def make(**kwargs: Any) -> SpotPricePredictor:
        predictor = SpotPricePredictor(_hass(tmp_path), "DK1", **kwargs)
        created.append(predictor)
        return predictor

    yield make
    for predictor in created:
        predictor.storage.close()


def _fit(model: NumpyGradientBoosting) -> NumpyGradientBoosting:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    model.fit(X, X[:, 0])
    return model


def _trained(predictor: SpotPricePredictor) -> SpotPricePredictor:
    """Give the predictor a fitted model with the production hyperparameters."""
    predictor.price_model = _fit(create_price_model())
    predictor.is_trained = True
    predictor.last_trained_at = TRAINED
    return predictor


def _history(days: int = 6) -> list[dict[str, Any]]:
    """Return days of varied, deterministic 15-minute prices."""
    rng = np.random.default_rng(5)
    today = dt_util.now().date()
    return [
        {
            "date": (today - timedelta(days=days - n)).isoformat(),
            "prices": [
                round(0.1 + 0.05 * np.sin(slot / 15) + rng.normal(0, 0.01), 5)
                for slot in range(96)
            ],
        }
        for n in range(days)
    ]


def _header(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as arrays:
        header: dict[str, Any] = json.loads(str(arrays["header"]))
    return header


# --- hyperparameters ---------------------------------------------------------------


def test_changed_default_hyperparameters_retrain_with_the_new_ones(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    """A release that changes the defaults does not keep the saved model's.

    The repro of the review: save a model with the current defaults, change
    ``create_price_model``'s, load. The file must not be used, and the next
    training must use the new hyperparameters.
    """
    saver = _trained(make_predictor())
    assert saver.save_model_file() is True
    saved = saver.price_model.get_params()
    assert saved["n_estimators"] == DEFAULT_N_ESTIMATORS
    assert saved["learning_rate"] == pytest.approx(DEFAULT_LEARNING_RATE)

    def new_defaults() -> NumpyGradientBoosting:
        return create_price_model(n_estimators=20, learning_rate=0.03)

    with (
        patch(f"{ML}.predictor.create_price_model", new_defaults),
        patch(f"{ML}.retraining.create_price_model", new_defaults),
    ):
        upgraded = make_predictor()
        assert upgraded.load_model_file(None) is False
        assert not upgraded.has_usable_model()
        assert upgraded.retrain_reason() == REASON_NO_MODEL
        candidate = upgraded._candidate_model().get_params()
        assert candidate["n_estimators"] == 20
        assert candidate["learning_rate"] == pytest.approx(0.03)

        # The retrain uses the new defaults and replaces the file
        upgraded.price_history = _history()
        upgraded.retrain()
        assert upgraded.has_usable_model()
        for model in (upgraded.price_model, upgraded.near_model):
            assert model.n_estimators == 20
            assert model.learning_rate == pytest.approx(0.03)
        params = _header(upgraded.storage.model_path)["models"]["price"]["params"]
        assert params["n_estimators"] == 20

        restarted = make_predictor()
        assert restarted.load_model_file(None) is True
        assert restarted.price_model.n_estimators == 20
        assert restarted.retrain_reason() is None


def test_a_near_term_model_with_other_hyperparameters_is_not_used(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    saver = _trained(make_predictor())
    saver.near_model = NumpyGradientBoosting(n_estimators=3)
    assert saver.save_model_file() is True
    assert make_predictor().load_model_file(None) is False


# --- versions ----------------------------------------------------------------------


def test_another_integration_version_is_not_used(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    saver = _trained(make_predictor(integration_version="0.2.0"))
    assert saver.save_model_file() is True
    assert _header(saver.storage.model_path)["integration_version"] == "0.2.0"

    upgraded = make_predictor(
        integration_version="0.3.0", retrain_schedule=RetrainSchedule("monthly")
    )
    assert upgraded.load_model_file(TRAINED) is False
    assert not upgraded.has_usable_model()
    # Trained at once, at any hour, also with a schedule
    assert upgraded.retrain_reason() == REASON_NO_MODEL

    same = make_predictor(integration_version="0.2.0")
    assert same.load_model_file(None) is True
    assert same.last_trained_at == TRAINED
    assert same.retrain_reason() is None


def test_a_file_without_an_integration_version_is_not_used_by_a_release(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    saver = _trained(make_predictor())
    assert saver.save_model_file() is True
    assert _header(saver.storage.model_path)["integration_version"] is None
    assert make_predictor(integration_version="0.3.0").load_model_file(None) is False


def test_another_semantics_version_is_not_used(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    saver = _trained(make_predictor())
    assert saver.save_model_file() is True
    path = saver.storage.model_path
    assert _header(path)["semantics_version"] == MODEL_SEMANTICS_VERSION
    assert load_model_file(path) is not None

    with patch.object(
        model_storage, "MODEL_SEMANTICS_VERSION", MODEL_SEMANTICS_VERSION + 1
    ):
        assert load_model_file(path) is None
        changed = make_predictor()
        assert changed.load_model_file(None) is False
        assert changed.retrain_reason() == REASON_NO_MODEL


def test_a_file_from_before_the_semantics_version_is_not_used(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    """The first files had no semantics version in the header."""
    saver = _trained(make_predictor())
    assert saver.save_model_file() is True
    path = saver.storage.model_path
    with np.load(path, allow_pickle=False) as arrays:
        content = {name: arrays[name] for name in arrays.files}
    header = json.loads(str(content["header"]))
    del header["semantics_version"]
    content["header"] = np.array(json.dumps(header))
    with open(path, "wb") as handle:
        np.savez(handle, **content)

    assert load_model_file(path) is None
    assert make_predictor().load_model_file(None) is False


# --- a failed save -----------------------------------------------------------------


def test_a_failed_save_removes_the_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "model.npz"
    model = _fit(create_price_model())
    save_model_file(path, {}, {"price": model}, np.array([1.0]))
    before = path.read_bytes()

    with (
        patch.object(model_storage.os, "replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        save_model_file(path, {}, {"price": model}, np.array([2.0]))

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before  # the previous model is intact


def test_a_failed_save_does_not_store_the_new_training_time(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    """The file holds the previous model, so ``meta`` keeps its training time."""
    predictor = _trained(make_predictor())
    assert predictor.save_model_file() is True
    predictor.storage.save_meta_dict({"last_trained_at": TRAINED.isoformat()})
    path = predictor.storage.model_path
    before = path.read_bytes()

    def fake_train() -> None:
        predictor.price_model = _fit(create_price_model())

    with (
        patch.object(predictor, "_train_models", side_effect=fake_train),
        patch.object(model_storage.os, "replace", side_effect=OSError("disk full")),
    ):
        predictor.retrain()

    # The new model serves and knows when it was trained ...
    assert predictor.last_trained_at is not None
    assert predictor.last_trained_at > TRAINED
    # ... but on disk nothing changed: the old model with the old time
    assert path.read_bytes() == before
    assert not path.with_name(path.name + ".tmp").exists()
    meta = predictor.storage.load_all() or {}
    assert meta["last_trained_at"] == TRAINED.isoformat()

    restarted = make_predictor()
    assert restarted.load_model_file(TRAINED) is True
    assert restarted.last_trained_at == TRAINED


def test_the_training_time_is_stored_after_the_model_file(
    make_predictor: Callable[..., SpotPricePredictor],
) -> None:
    predictor = make_predictor()
    calls: list[str] = []
    real_meta = predictor.storage.save_meta_dict

    def fake_train() -> None:
        predictor.price_model = _fit(create_price_model())
        predictor.is_trained = True

    def save_file() -> bool:
        calls.append("file")
        return True

    def save_meta(values: dict[str, Any]) -> None:
        calls.append("meta")
        real_meta(values)

    with (
        patch.object(predictor, "_train_models", side_effect=fake_train),
        patch.object(predictor, "save_model_file", save_file),
        patch.object(predictor.storage, "save_meta_dict", save_meta),
    ):
        predictor.retrain()

    assert calls == ["file", "meta"]
