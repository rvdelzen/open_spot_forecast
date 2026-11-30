"""Every executor job runs loop-friendly (the 16.9 s post-reload freeze)."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from custom_components.open_spot_forecast.ml.loop_friendly import (
    LOOP_FRIENDLY_SWITCH_INTERVAL,
    async_add_loop_friendly_job,
)

PACKAGE = Path(__file__).parent.parent / "custom_components" / "open_spot_forecast"


def _hass() -> MagicMock:
    """Return a hass whose executor runs the job inline."""
    hass = MagicMock()

    async def run(job, *args):
        return job(*args)

    hass.async_add_executor_job = run
    return hass


@pytest.mark.asyncio
async def test_interval_lowered_while_running_and_restored() -> None:
    """The target runs with the short interval; the old one is back after."""
    before = sys.getswitchinterval()
    seen: list[float] = []

    def target(a: int, b: int) -> int:
        seen.append(sys.getswitchinterval())
        return a + b

    assert await async_add_loop_friendly_job(_hass(), target, 2, 3) == 5
    assert seen == [pytest.approx(LOOP_FRIENDLY_SWITCH_INTERVAL)]
    assert sys.getswitchinterval() == pytest.approx(before)


@pytest.mark.asyncio
async def test_interval_restored_when_target_raises() -> None:
    """A failing job still restores the interval and propagates the error."""
    before = sys.getswitchinterval()

    def target() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await async_add_loop_friendly_job(_hass(), target)
    assert sys.getswitchinterval() == pytest.approx(before)


def test_no_plain_executor_jobs_left() -> None:
    """Only the helper may call ``async_add_executor_job``."""
    offenders = [
        str(path.relative_to(PACKAGE))
        for path in PACKAGE.rglob("*.py")
        if path.name != "loop_friendly.py"
        and "async_add_executor_job(" in path.read_text()
    ]
    assert offenders == []
