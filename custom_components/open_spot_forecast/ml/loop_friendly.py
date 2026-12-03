"""Keep Home Assistant's event loop responsive while a heavy executor job runs.

Training, prediction and saving run in executor threads, but they share the
interpreter's GIL with the event loop. A thread running Python bytecode
keeps the GIL until another thread has asked for it for a whole *switch
interval* (``sys.getswitchinterval()``, 5 ms by default). The event loop
asks after every syscall: each ``send``/``recv``/``stat``/``read`` releases
the GIL, and getting it back waits for the busy thread's interval to run
out. A loop callback that makes a thousand syscalls then takes seconds
instead of milliseconds (the "convoy effect"), which starves the whole of
Home Assistant: on the development machine the loop's worst round trip
during a retrain was 106-896 ms and the worst 1000-syscall callback took
3.0-4.1 s (12-14 ms and 0.05-0.08 s with this module).
``docs/loop_friendly_training.md`` has the measurements. A separate ~17 s
freeze after a forecast has another cause (the InfluxDB integration's regex
on the large ``predictions`` attribute, issue #304) and is not addressed
here.

``loop_friendly()`` shortens the switch interval for the duration of a heavy
job, so the loop waits at most ``LOOP_FRIENDLY_SWITCH_INTERVAL`` for the GIL
after each syscall. It changes how the threads take turns, not what they
compute, so results are identical; it costs the job nothing measurable.

Limitation: the last job to exit restores the interval saved when the first
one entered, even if other code changed the interval in the meantime.
Nothing in Home Assistant does that today.
"""

import logging
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_LOGGER = logging.getLogger(__name__)

# Longest a thread waits for the GIL before the running one is asked to
# drop it, while a heavy job runs (CPython's default is 5 ms). 0.1 ms cut the
# loop's worst stall during a retrain 10x and a 1000-syscall callback 75x at
# no cost in training time; 0.5 ms only helped a fraction as much.
LOOP_FRIENDLY_SWITCH_INTERVAL = 0.0001


class _SwitchInterval:
    """Reference-counted lowering of the process-wide GIL switch interval.

    Heavy jobs overlap (a retrain, a state build and a save), so the original
    interval is saved by the first job and restored by the last.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs = 0
        self._saved: float = sys.getswitchinterval()

    def enter(self) -> None:
        """Lower the interval for one more heavy job."""
        with self._lock:
            if self._jobs == 0:
                self._saved = sys.getswitchinterval()
                if self._saved > LOOP_FRIENDLY_SWITCH_INTERVAL:
                    sys.setswitchinterval(LOOP_FRIENDLY_SWITCH_INTERVAL)
            self._jobs += 1

    def exit(self) -> None:
        """Restore the original interval once the last heavy job is done."""
        with self._lock:
            self._jobs -= 1
            if self._jobs == 0:
                sys.setswitchinterval(self._saved)

    @property
    def active_jobs(self) -> int:
        """Return how many heavy jobs currently hold the interval down."""
        with self._lock:
            return self._jobs


_SWITCH_INTERVAL = _SwitchInterval()


@contextmanager
def loop_friendly() -> Iterator[None]:
    """Run a heavy, CPU-bound executor job without starving the event loop.

    Use it around the body of a function that runs in an executor thread and
    spends seconds in Python code (training, building a week of forecast
    attributes, saving). Safe to nest and to run from several threads at
    once; the previous switch interval is back after the last one exits,
    also when the job raises.
    """
    _SWITCH_INTERVAL.enter()
    try:
        yield
    finally:
        _SWITCH_INTERVAL.exit()
