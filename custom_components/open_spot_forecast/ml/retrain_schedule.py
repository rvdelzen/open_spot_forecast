"""When the price model is retrained: the configured schedule.

Training is the expensive part of a forecast run (about 100 s of CPU on a
Home Assistant Green); predicting with a saved model takes a second. So the
model is trained on a schedule, at night, and every other run predicts with
the saved model (``docs/retrain_schedule.md``):

* ``every_run`` — the default and the previous behaviour: retrain whenever the training inputs
  changed (``RetrainMixin.last_data_update``), at any hour.
* ``daily`` / ``weekly`` / ``monthly`` — retrain in the ``hour`` (local
  time) of the first day on which at least 1 / 7 / 30 calendar days have
  passed since the last training. Whole local dates are compared, not
  durations, so a training that ran at 03:10 yesterday is due again in
  today's 03:xx hour.

Independently of the schedule, a missing or unusable model is trained at
once (``RetrainMixin.retrain_reason``).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any

from ..const import (
    CONF_RETRAIN_HOUR,
    CONF_RETRAIN_INTERVAL,
    DEFAULT_RETRAIN_HOUR,
    DEFAULT_RETRAIN_INTERVAL,
    RETRAIN_EVERY_RUN,
    RETRAIN_INTERVALS,
)


@dataclass(frozen=True)
class RetrainSchedule:
    """The configured retrain interval and local hour."""

    interval: str = DEFAULT_RETRAIN_INTERVAL
    hour: int = DEFAULT_RETRAIN_HOUR

    @classmethod
    def from_options(cls, *sources: Mapping[str, Any]) -> RetrainSchedule:
        """Return the schedule of the first source that sets each option.

        Args:
            *sources: Mappings searched in order, e.g. the config entry's
                options, then its data. An entry from before the options
                existed, or an invalid value, gets the default.
        """
        interval: Any = DEFAULT_RETRAIN_INTERVAL
        hour: Any = DEFAULT_RETRAIN_HOUR
        for source in reversed(sources):
            interval = source.get(CONF_RETRAIN_INTERVAL, interval)
            hour = source.get(CONF_RETRAIN_HOUR, hour)
        if interval not in RETRAIN_INTERVALS:
            interval = DEFAULT_RETRAIN_INTERVAL
        try:
            hour = int(hour)
        except TypeError, ValueError:
            hour = DEFAULT_RETRAIN_HOUR
        if not 0 <= hour <= 23:
            hour = DEFAULT_RETRAIN_HOUR
        return cls(interval=str(interval), hour=hour)

    @property
    def every_run(self) -> bool:
        """Return whether the model is retrained whenever its inputs change."""
        return self.interval == RETRAIN_EVERY_RUN

    @property
    def days(self) -> int | None:
        """Return the calendar days between trainings; None for ``every_run``."""
        return RETRAIN_INTERVALS[self.interval]

    def is_due(self, now: datetime, last_trained_at: datetime | None) -> bool:
        """Return whether ``now`` is a scheduled retrain time.

        Args:
            now: The current time, timezone-aware, in the schedule's local zone.
            last_trained_at: When the model was last trained, or None.

        Returns:
            True in the retrain hour when the last training is at least
            ``days`` local dates old (or unknown). Always False for
            ``every_run``, which is data driven.
        """
        days = self.days
        if days is None or now.hour != self.hour:
            return False
        if last_trained_at is None:
            return True
        last_day = last_trained_at.astimezone(now.tzinfo).date()
        return (now.date() - last_day).days >= days

    def next_retrain(
        self, now: datetime, last_trained_at: datetime | None
    ) -> datetime | None:
        """Return the start of the next scheduled retrain hour (local time).

        None for ``every_run``. The hour in progress counts when a retrain is
        due in it. A model that was never trained is due at the next
        occurrence of the hour (it is also trained at once, see the module
        docstring).
        """
        days = self.days
        if days is None or now.tzinfo is None:
            return None
        day = now.date()
        if last_trained_at is not None:
            day = max(
                day,
                last_trained_at.astimezone(now.tzinfo).date() + timedelta(days=days),
            )
        if day == now.date() and now.hour > self.hour:
            day += timedelta(days=1)
        return datetime.combine(day, time(self.hour), tzinfo=now.tzinfo)
