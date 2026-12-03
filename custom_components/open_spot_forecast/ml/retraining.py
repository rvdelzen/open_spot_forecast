"""Retrain scheduling: decide when the price model must be retrained.

Training runs on the configured schedule (``retrain_schedule.py``): by
default (``every_run``, the previous behaviour) when the model is missing or
its training inputs changed since ``last_trained_at``; with ``daily``,
``weekly`` or ``monthly`` at 03:xx local, or at once when there is no usable
model. Every other forecast run predicts with the saved model
(``model_storage.py``). ``last_data_update`` is the newest of two change
timestamps:

* price history — today's stored prices were added or changed (a new day,
  or tomorrow's prices arriving and extending today's entry)
* storage writes — a weather snapshot or a changed Nordpool prognosis row
  (tracked by ``LearningStorage.last_data_write``)

``predict`` asks ``retrain_reason``. The hyperparameters are the backtest-chosen
production defaults; there is no per-installation optimization (#92).
"""

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from homeassistant.util import dt as dt_util

from ..price_series import same_prices
from .base import PredictorBase
from .features import FEATURE_NAMES
from .gbm import NumpyGradientBoosting
from .model_storage import load_model_file, save_model_file
from .models import create_price_model

_LOGGER = logging.getLogger(__name__)

# Retrain reasons (``retrain_reason``)
REASON_NO_MODEL = "no_model"
REASON_DATA_CHANGED = "data_changed"
REASON_SCHEDULED = "scheduled"


class RetrainMixin(PredictorBase):
    """Data-change tracking and retrain decisions.

    Designed to be mixed into SpotPricePredictor — all attributes
    referenced via self are provided by the owning class.
    """

    @property
    def last_data_update(self) -> datetime | None:
        """Return when training inputs last changed (UTC), or None if unknown."""
        stamps = [
            stamp
            for stamp in (self._prices_updated_at, self.storage.last_data_write)
            if stamp is not None
        ]
        return max(stamps, default=None)

    def record_training_prices(
        self, prices: Sequence[float | None], date: str | None = None
    ) -> None:
        """Store the known prices for training and note whether they changed.

        A day that was not stored yet or whose prices changed marks the
        price history as updated, which triggers a retrain on this forecast
        run. Each local day of ``prices`` is compared with its own entry
        (``store_daily_prices`` keeps one per day), so re-sending today's
        and tomorrow's prices changes nothing. Invalid prices are not stored
        and change nothing either.

        Args:
            prices: Known prices from local midnight of ``date`` on (today,
                followed by tomorrow once published)
            date: Date string (YYYY-MM-DD) of the first slot, defaults to today
        """
        if date is None:
            date = dt_util.now().strftime("%Y-%m-%d")

        previous = {
            entry.get("date"): list(entry.get("prices") or [])
            for entry in self.price_history
        }
        if not self.store_daily_prices(prices, date):
            return

        if all(
            entry.get("date") in previous
            and same_prices(previous[entry.get("date")], entry.get("prices") or [])
            for entry in self.price_history
        ):
            return

        self._prices_updated_at = dt_util.utcnow()

    def has_usable_model(self) -> bool:
        """Return whether a trained price model is available to predict with."""
        return bool(self.is_trained and self.price_model.trees)

    def retrain_reason(self, now: datetime | None = None) -> str | None:
        """Return why the model must be trained on this run, or None to predict.

        * ``no_model`` — nothing trained or loaded (first install, a missing,
          corrupt or mismatching model file, another integration or model
          semantics version, changed hyperparameters, a changed training
          window or cross-border option): trained at once, at any hour.
        * ``scheduled`` — the schedule's local hour, and the last training is
          at least the interval old.
        * ``data_changed`` — only with the ``every_run`` interval (the default):
          training inputs changed since the last training.

        Args:
            now: Current local time; defaults to ``dt_util.now()``.
        """
        if not self.has_usable_model() or self.last_trained_at is None:
            return REASON_NO_MODEL
        schedule = self.retrain_schedule
        if schedule.every_run:
            last_update = self.last_data_update
            if last_update is not None and last_update > self.last_trained_at:
                return REASON_DATA_CHANGED
            return None
        now = now or dt_util.now()
        if schedule.is_due(now, self.last_trained_at):
            return REASON_SCHEDULED
        return None

    def needs_retraining(self) -> bool:
        """Return True if the model must be trained on this run."""
        return self.retrain_reason() is not None

    def next_scheduled_retrain(self, now: datetime | None = None) -> datetime | None:
        """Return the next scheduled retrain hour (local); None for ``every_run``."""
        return self.retrain_schedule.next_retrain(
            now or dt_util.now(), self.last_trained_at
        )

    def _model_file_header(self, trained_at: datetime) -> dict[str, Any]:
        """Return what a saved model must match to be used again."""
        return {
            "integration_version": self.integration_version,
            "feature_names": list(FEATURE_NAMES),
            "model_options": self.model_options(),
            "trained_at": trained_at.isoformat(),
            "training_samples": self.training_samples,
            "stage1_folds": None
            if self.cross_border is None
            else {z: len(m.models) for z, m in self.cross_border.snapshot().items()},
        }

    def save_model_file(self) -> bool:
        """Persist the live models next to the learning database (blocking).

        Returns:
            False if the file could not be written (logged); the previous
            file, if any, is then still in place.
        """
        stage1 = self.cross_border.snapshot() if self.cross_border else {}
        models: dict[str, NumpyGradientBoosting | None] = {
            "price": self.price_model,
            "near": self.near_model,
        }
        for zone, model in stage1.items():
            for fold, fold_model in enumerate(model.models):
                models[f"stage1:{zone}:{fold}"] = fold_model
        try:
            save_model_file(
                self.storage.model_path,
                self._model_file_header(self.last_trained_at or dt_util.utcnow()),
                models,
                self.gas_edges,
            )
        except Exception as err:
            _LOGGER.warning("Could not save the trained model: %s", err)
            return False
        return True

    def load_model_file(self, trained_at: datetime | None = None) -> bool:
        """Serve the saved models again after a restart (blocking).

        Args:
            trained_at: When the model was trained, from ``meta``; defaults to
                the file's own time.

        Returns:
            True if the file matches the integration version, the feature
            set, the model options, the cross-border zones and the current
            hyperparameters; the predictor is then trained and predicts
            without a retrain. False leaves it untrained: the next forecast
            run trains (reason ``no_model``).
        """
        loaded = load_model_file(self.storage.model_path)
        if loaded is None:
            return False
        header, models, gas_edges = loaded
        price, near = models.get("price"), models.get("near")
        # A retrain copies the live model's hyperparameters
        # (``_candidate_model``), so a file trained with other ones than
        # today's ``create_price_model()`` would keep them for good
        params = create_price_model().get_params()
        if (
            header.get("integration_version") != self.integration_version
            or header.get("feature_names") != list(FEATURE_NAMES)
            or header.get("model_options") != self.model_options()
            or price is None
            or near is None
            or not price.trees
            or any(m.get_params() != params for m in models.values() if m is not None)
        ):
            _LOGGER.info("Saved model does not match this setup, training a new one")
            return False
        cross = self.cross_border
        stage1: dict[str, Any] = {}
        if cross is not None:
            expected = {z: len(m.models) for z, m in cross.snapshot().items()}
            if header.get("stage1_folds") != expected:
                return False
            if price.n_features != len(FEATURE_NAMES) + len(cross.zones):
                return False
            stage1 = cross.snapshot()
            for zone, model in stage1.items():
                for fold in range(len(model.models)):
                    model.models[fold] = models.get(f"stage1:{zone}:{fold}")
        elif price.n_features != len(FEATURE_NAMES) or header.get("stage1_folds"):
            return False
        stamp = dt_util.parse_datetime(str(header.get("trained_at", "")))
        self.price_model, self.near_model = price, near
        self.gas_edges = np.asarray(gas_edges, dtype=float)
        if cross is not None:
            cross.restore(stage1, None)
        self.training_samples = int(header.get("training_samples") or 0)
        moment = trained_at or stamp
        self.last_trained_at = dt_util.as_utc(moment) if moment else None
        self.is_trained = True
        return True

    async def restore_saved_model(self, data: dict[str, Any]) -> None:
        """Serve the saved model after a restart; untrained if it is unusable.

        Args:
            data: The loaded ``meta`` data; ``last_trained_at`` is the
                training time stored by ``retrain``.
        """
        stored = dt_util.parse_datetime(str(data.get("last_trained_at", "")))
        loaded = await self.hass.async_add_executor_job(self.load_model_file, stored)
        if loaded:
            _LOGGER.info(
                "Restored the saved price model (trained %s); next retrain %s",
                self.last_trained_at,
                self.next_scheduled_retrain(),
            )
            return
        # The flag in the database says trained, but there is nothing to
        # predict with: the next forecast run trains (reason no_model)
        self.is_trained = False
        _LOGGER.info("No usable saved price model, the next forecast run trains one")

    def retrain(self) -> None:
        """Train the price model on the stored history.

        ``last_trained_at`` is the time training *started* and is set only
        when the candidate was promoted: data written while training runs is
        newer than it and triggers the next retrain with ``every_run``. A
        rejected candidate (the live model keeps serving, #275) leaves
        ``last_trained_at``, in memory and in ``meta``, untouched, so the
        next scheduled retrain hour retries it (the next night with
        ``daily``). The default ``every_run`` interval has no such slot: it
        still marks a rejected candidate as trained, so it is not retried on
        every forecast run. ``last_trained_at`` is kept in ``meta`` so the
        schedule survives a restart. A promoted model is saved to the model
        file first and its training time is written to ``meta`` only after
        that: if the save fails, the file and ``meta`` still describe the
        previous model, which a restart then loads with its own time.
        """
        started = dt_util.utcnow()
        previous = self.price_model
        self._train_models()
        promoted = self.is_trained and self.price_model is not previous
        if not promoted and not (self.is_trained and self.retrain_schedule.every_run):
            return
        self.last_trained_at = started
        if promoted and not self.save_model_file():
            return
        try:
            self.storage.save_meta_dict({"last_trained_at": started.isoformat()})
        except Exception as err:
            _LOGGER.warning("Could not store the training time: %s", err)
