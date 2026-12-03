#!/usr/bin/env python3
"""Measure how much a training run starves an I/O-heavy asyncio loop.

Dev tool, not shipped in the integration. It runs the real training and
prediction code path (``SpotPricePredictor.predict`` -> ``retrain`` ->
``_train_models`` -> ``_generate_predictions``, region NL, 180 days x 96 slots
= 17280 samples, 672 prediction slots) in a ``ThreadPoolExecutor`` thread,
like Home Assistant's ``async_add_executor_job``, while the main thread's
asyncio loop runs an I/O-heavy workload that resembles HA's: several
socketpair connections ping-ponging small messages (every round trip is a
handful of syscalls, each of which releases and re-acquires the GIL), plus a
10 ms and a 1 s tick.

Reported per phase (taken from the predictor's own log lines): wall time of
the phase and, for loop events inside it, the round-trip latency (p50/p99/max),
the biggest gap between two consecutive completed round trips (the loop's
"freeze") and the tick lag.

    python scripts/loop_starvation_bench.py                 # train + predict
    python scripts/loop_starvation_bench.py --idle          # loop only
    python scripts/loop_starvation_bench.py --days 30       # quick smoke run
    python scripts/loop_starvation_bench.py --switch 0.0005 # try GIL interval

Run it with HA's dependencies installed (the repo's ``requirements_test.txt``).
It aborts when ``MemAvailable`` drops below ``--min-free-mb``. Linux only: it
reads ``/proc/meminfo``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from homeassistant.util import dt as dt_util  # noqa: E402

from custom_components.open_spot_forecast.ml.predictor import (  # noqa: E402
    SpotPricePredictor,
)
from custom_components.open_spot_forecast.ml.series_storage import (  # noqa: E402
    OPENMETEO_WEATHER,
)
from custom_components.open_spot_forecast.ml.zone_weather import (  # noqa: E402
    zone_points,
)

REGION = "NL"
TZ = "Europe/Amsterdam"


def mem_available_mb() -> float:
    """Return MemAvailable in MB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024
    return float("inf")


def start_memory_guard(min_free_mb: float) -> None:
    """Kill the process when the box runs low on memory."""

    def guard() -> None:
        while True:
            if mem_available_mb() < min_free_mb:
                print(f"ABORT: MemAvailable below {min_free_mb} MB", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=guard, daemon=True).start()


# --- synthetic data ----------------------------------------------------------


def make_history(days: int, today) -> list[dict]:
    """Return ``days`` days of 96 plausible 15-minute prices (EUR/kWh)."""
    rng = np.random.default_rng(7)
    slots = np.arange(96)
    history = []
    for n in range(days):
        day = today - timedelta(days=days - n)
        weekend = day.weekday() >= 5
        base = 0.09 + 0.03 * np.sin(2 * np.pi * n / 90) + (-0.02 if weekend else 0.0)
        shape = (
            0.05 * np.exp(-(((slots - 34) / 8.0) ** 2))
            + 0.09 * np.exp(-(((slots - 76) / 7.0) ** 2))
            - 0.07 * np.exp(-(((slots - 52) / 10.0) ** 2)) * rng.random()
        )
        prices = base + shape + rng.normal(0, 0.012, 96)
        history.append(
            {"date": day.isoformat(), "prices": [round(float(p), 5) for p in prices]}
        )
    return history


def fill_weather(predictor: SpotPricePredictor, days: int, today) -> None:
    """Store Open-Meteo zone weather for the history span and the forecast."""
    rng = np.random.default_rng(11)
    tz = ZoneInfo(TZ)
    start = dt_util.start_of_local_day(today - timedelta(days=days)).astimezone(tz)
    n = (days + 8) * 96
    rows = []
    for point in zone_points(REGION):
        wind = np.abs(7 + np.cumsum(rng.normal(0, 0.15, n)) % 9)
        for i in range(n):
            moment = (start + timedelta(minutes=15 * i)).astimezone(ZoneInfo("UTC"))
            rows.append(
                {
                    "timestamp": moment.isoformat(),
                    "point": point,
                    "wind_80m": float(wind[i]),
                    "temperature": 10.0 + 8 * np.sin(i / 96 / 5),
                    "irradiance": max(0.0, 400 * np.sin(2 * np.pi * (i % 96) / 96)),
                    "pressure": 1013.0 + 8 * np.sin(i / 400),
                    "humidity": 70.0 + 10 * np.sin(i / 50),
                }
            )
    predictor.storage.upsert_series(OPENMETEO_WEATHER, rows)


def make_predictor(workdir: Path, days: int) -> tuple[SpotPricePredictor, list[float]]:
    """Return a NL predictor with ``days`` of history, plus today's prices."""
    dt_util.set_default_time_zone(ZoneInfo(TZ))
    hass = Mock()
    hass.config.path.return_value = str(workdir / ".storage")
    hass.async_create_background_task = lambda coro, _name: coro.close()
    predictor = SpotPricePredictor(hass, REGION, TZ, training_days=days)
    today = dt_util.now().date()
    predictor.price_history = make_history(days, today)
    fill_weather(predictor, days, today)
    rng = np.random.default_rng(3)
    todays = [
        round(0.1 + 0.05 * float(np.sin(i / 15)) + rng.normal(0, 0.01), 5)
        for i in range(96)
    ]
    return predictor, todays


# --- the I/O-heavy loop ------------------------------------------------------


BUSY_MS = [0.0]  # --busy: ms of pure-Python work the loop does every 10 ms
BURST_CALLS = 200  # os.stat calls per burst callback


class Monitor:
    """Collects (timestamp, latency) events of the loop's workload."""

    def __init__(self) -> None:
        self.rtt: list[tuple[float, float]] = []  # (end time, round trip seconds)
        self.tick10: list[tuple[float, float]] = []  # (time, lag seconds)
        self.tick1s: list[tuple[float, float]] = []
        self.burst: list[tuple[float, float]] = []  # (end time, seconds per call)

    def window(self, series: list[tuple[float, float]], a: float, b: float):
        return [v for t, v in series if a <= t <= b]


class PingPong(asyncio.Protocol):
    """One end of a socketpair connection (client or echo server)."""

    pause = 0.002  # seconds between a reply and the next ping of a connection

    def __init__(self, monitor: Monitor | None, rounds: asyncio.Event | None) -> None:
        self.monitor = monitor
        self.sent_at = 0.0
        self.transport: asyncio.Transport | None = None
        self.stop = rounds

    def connection_made(self, transport) -> None:  # type: ignore[override]
        self.transport = transport
        if self.monitor is not None:
            self.sent_at = time.perf_counter()
            transport.write(b"x" * 48)

    def data_received(self, data: bytes) -> None:
        assert self.transport is not None
        if self.monitor is None:
            self.transport.write(data)  # echo
            return
        now = time.perf_counter()
        self.monitor.rtt.append((now, now - self.sent_at))
        if self.stop is not None and self.stop.is_set():
            return
        # Bursty like HA: the loop sleeps in epoll between pings, so it has to
        # win the GIL back after every wake-up
        asyncio.get_running_loop().call_later(self.pause, self._ping)

    def _ping(self) -> None:
        if self.transport is not None and not self.transport.is_closing():
            self.sent_at = time.perf_counter()
            self.transport.write(b"x" * 48)


async def run_loop_workload(
    monitor: Monitor, done: threading.Event, connections: int
) -> None:
    """Run the ping-pong connections and ticks until ``done`` is set."""
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    transports = []
    for _ in range(connections):
        a, b = socket.socketpair()
        a.setblocking(False)
        b.setblocking(False)
        t1, _ = await loop.create_connection(lambda: PingPong(monitor, stop), sock=a)
        t2, _ = await loop.create_connection(lambda: PingPong(None, None), sock=b)
        transports += [t1, t2]

    async def tick(interval: float, sink: list[tuple[float, float]]) -> None:
        while not stop.is_set():
            began = time.perf_counter()
            await asyncio.sleep(interval)
            now = time.perf_counter()
            sink.append((now, now - began - interval))
            if interval < 0.1 and now - began - interval > 0.06:
                STALLS.append((now, now - began - interval, site_probe._site()))

    async def bursts() -> None:
        """A loop callback that makes many syscalls, like an HA polling update.

        Every os.stat releases and re-takes the GIL, so each one waits for a
        busy worker thread; the callback's duration is HA's "callback took X s".
        """
        while not stop.is_set():
            began = time.perf_counter()
            for _ in range(BURST_CALLS):
                os.stat("/proc/self")
            now = time.perf_counter()
            monitor.burst.append((now, (now - began) / BURST_CALLS))
            await asyncio.sleep(0.2)

    async def busy() -> None:
        """Python work in the loop (HA's own callbacks): spin ``BUSY_MS`` per 10 ms."""
        while not stop.is_set():
            until = time.perf_counter() + BUSY_MS[0] / 1e3
            while time.perf_counter() < until:
                pass
            await asyncio.sleep(0.01)

    ticks = [
        asyncio.create_task(bursts()),
        *([asyncio.create_task(busy())] if BUSY_MS[0] else []),
        asyncio.create_task(tick(0.01, monitor.tick10)),
        asyncio.create_task(tick(1.0, monitor.tick1s)),
    ]
    while not done.is_set():
        await asyncio.sleep(0.05)
    stop.set()
    for task in ticks:
        task.cancel()
    for transport in transports:
        transport.close()
    await asyncio.sleep(0.05)


# --- GIL-gap profiler --------------------------------------------------------


class GapProfiler:
    """Find the code that holds the GIL for long stretches.

    A sampler thread sleeps 1 ms in a loop. It can only run when it holds the
    GIL, so a gap between two of its wake-ups much longer than 1 ms is a
    stretch where another thread kept the GIL. At the end of such a gap the
    worker thread's stack tells which code held it (it was running right up
    to the gap's end, or was the one that released it).
    """

    def __init__(self, threshold: float, worker_prefix: str = "exec") -> None:
        self.threshold = threshold
        self.prefix = worker_prefix
        self.gaps: list[tuple[float, float, str]] = []  # (start, length, site)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _site(self) -> str:
        worker = next(
            (t for t in threading.enumerate() if t.name.startswith(self.prefix)), None
        )
        frame = sys._current_frames().get(worker.ident) if worker else None
        names = []
        while frame is not None and len(names) < 40:
            names.append(frame)
            frame = frame.f_back
        site = []
        for f in names:  # innermost first: the first project frames
            path = f.f_code.co_filename
            if "open_spot_forecast" in path or "loop_starvation" in path:
                site.append(f"{Path(path).name}:{f.f_lineno} {f.f_code.co_name}")
                if len(site) == 2:
                    break
        leaf = names[0] if names else None
        tail = f" <{leaf.f_code.co_name}>" if leaf else ""
        return " <- ".join(site) + tail

    def _run(self) -> None:
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            if now - last > self.threshold:
                self.gaps.append((last, now - last, self._site()))
            last = now

    def report(self, top: int = 12) -> None:
        by_site: dict[str, list[float]] = {}
        for _, length, site in self.gaps:
            by_site.setdefault(site, []).append(length)
        print(
            f"\nGIL gaps > {self.threshold * 1e3:.0f} ms: {len(self.gaps)}, "
            f"total {sum(g[1] for g in self.gaps):.2f} s"
        )
        rows = sorted(by_site.items(), key=lambda kv: -sum(kv[1]))[:top]
        print(
            f"{'n':>4} {'total ms':>9} {'max ms':>8}  site (worker stack at the end of the gap)"
        )
        for site, lengths in rows:
            print(
                f"{len(lengths):4d} {sum(lengths) * 1e3:9.0f} {max(lengths) * 1e3:8.0f}  {site}"
            )


site_probe = GapProfiler(0.0)

# --- reporting ---------------------------------------------------------------


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(values, q))


def summarize(monitor: Monitor, a: float, b: float) -> dict[str, float]:
    """Return the loop's latency figures for events between ``a`` and ``b``."""
    rtt = monitor.window(monitor.rtt, a, b)
    ends = sorted(t for t, _ in monitor.rtt if a <= t <= b)
    gaps = [y - x for x, y in zip(ends, ends[1:])]
    tick10 = monitor.window(monitor.tick10, a, b)
    tick1s = monitor.window(monitor.tick1s, a, b)
    return {
        "seconds": b - a,
        "roundtrips": len(rtt),
        "rtt_p50_ms": pct(rtt, 50) * 1e3,
        "rtt_p99_ms": pct(rtt, 99) * 1e3,
        "rtt_max_ms": max(rtt, default=float("nan")) * 1e3,
        "freeze_max_ms": max(gaps, default=float("nan")) * 1e3,
        "tick10_p99_ms": pct(tick10, 99) * 1e3,
        "tick10_max_ms": max(tick10, default=float("nan")) * 1e3,
        "tick1s_max_ms": max(tick1s, default=float("nan")) * 1e3,
        # a 1000-syscall callback would take this long (seconds)
        "burst_max_s": max(monitor.window(monitor.burst, a, b), default=float("nan"))
        * 1000,
        "burst_p50_s": pct(monitor.window(monitor.burst, a, b), 50) * 1000,
    }


SPANS: list[tuple[str, float, float]] = []
# loop stalls seen by the 10 ms tick: (when, lag, worker's code when the loop woke)
STALLS: list[tuple[float, float, str]] = []
GC_PAUSES: list[tuple[int, float, float]] = []  # (generation, start, end)
_GC_STARTED = [0.0]


def _gc_callback(phase: str, info: dict) -> None:
    if phase == "start":
        _GC_STARTED[0] = time.perf_counter()
    else:
        GC_PAUSES.append((info["generation"], _GC_STARTED[0], time.perf_counter()))


def make_ballast(count: int) -> list:
    """Return ``count`` long-lived container objects, like HA's own heap.

    A real HA process holds millions of tracked objects (states, registries,
    entities, imported modules); every garbage collection pass that reaches
    the old generation walks them all with the GIL held.
    """
    return [[i, str(i), {"a": i}] for i in range(count // 3)]


def instrument(cls: type, name: str, label: str | None = None) -> None:
    """Wrap ``cls.name`` so every call is recorded in ``SPANS`` (bench only)."""
    original = getattr(cls, name)
    label = label or f"{getattr(cls, '__name__', 'module')}.{name}"

    def wrapper(*args, **kwargs):
        began = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            SPANS.append((label, began, time.perf_counter()))

    wrapper.__name__ = original.__name__
    setattr(cls, name, wrapper)


def instrument_all() -> None:
    """Time the phases of a training run and of prediction generation."""
    from custom_components.open_spot_forecast.ml import (
        learning,
        models,
        series_storage,
    )
    from custom_components.open_spot_forecast.ml.gbm import NumpyGradientBoosting

    instrument(learning.LearningMixin, "get_all_historical_prices")
    instrument(series_storage.SeriesStorageMixin, "load_series")
    instrument(models.ModelMixin, "_model_inputs")
    instrument(NumpyGradientBoosting, "fit")
    instrument(models.ModelMixin, "_generate_predictions")
    instrument(models, "gas_band_edges")
    instrument(models, "gas_bands")
    instrument(models, "with_masked_nordpool")
    instrument(models, "build_feature_vector")
    instrument(learning.LearningMixin, "store_prediction_for_learning")


class PhaseMarks(logging.Handler):
    """Record when the predictor logs the lines that start/end each phase."""

    MARKS = (
        ("training_start", "Training ML models"),
        ("history_built", "Retrieved"),
        ("fit_start", "Training on"),
        ("trained", "ML model trained"),
        ("predicted", "Generated 672 ML predictions"),
    )

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.marks: dict[str, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        for name, needle in self.MARKS:
            if name not in self.marks and message.startswith(needle):
                self.marks[name] = time.perf_counter()


def report_gc(t0: float, t1: float) -> None:
    pauses = [(g, b - a) for g, a, b in GC_PAUSES if t0 <= a <= t1]
    total = sum(p for _, p in pauses)
    print(f"\nGC during the run: {len(pauses)} collections, {total:.2f} s paused")
    for gen in (0, 1, 2):
        sel = [p for g, p in pauses if g == gen]
        if sel:
            print(
                f"  gen {gen}: {len(sel):4d} collections, total {sum(sel) * 1e3:7.0f} ms, "
                f"max {max(sel) * 1e3:7.0f} ms"
            )


def report(label: str, monitor: Monitor, marks: dict[str, float], t0: float, t1: float):
    phases = [("whole run", t0, t1)]
    order = ["training_start", "history_built", "fit_start", "trained", "predicted"]
    names = {
        ("training_start", "history_built"): "build 17k feature dicts",
        ("history_built", "fit_start"): "log -> fit start",
        ("fit_start", "trained"): "model fits (holdout + full)",
        ("trained", "predicted"): "predict 672 slots + store",
    }
    for (a, b), name in names.items():
        if a in marks and b in marks:
            phases.append((name, marks[a], marks[b]))
    if "predicted" in marks:
        phases.append(("after predict", marks["predicted"], t1))
    # Every instrumented function: all its calls, as one row
    by_label: dict[str, list[tuple[float, float]]] = {}
    for name, a, b in SPANS:
        by_label.setdefault(name, []).append((a, b))
    for name, spans in by_label.items():
        if len(spans) <= 3:
            for number, span in enumerate(spans, 1):
                phases.append((f"{name} #{number}", *span))
        else:
            phases.append((f"{name} x{len(spans)}", spans[0][0], spans[-1][1]))
    out = {}
    print(f"\n=== {label} ===")
    head = (
        f"{'phase':44} {'sec':>6} {'rtt p50 ms':>10} {'rtt p99':>8} {'rtt max':>8} "
        f"{'freeze':>8} {'tick p99':>9} {'tick max':>9} {'1000-syscall cb p50/max (s)':>28}"
    )
    print(head)
    for name, a, b in phases:
        s = summarize(monitor, a, b)
        out[name] = s
        print(
            f"{name[:44]:44} {s['seconds']:6.1f} {s['rtt_p50_ms']:8.2f} "
            f"{s['rtt_p99_ms']:8.1f} {s['rtt_max_ms']:8.1f} {s['freeze_max_ms']:8.1f} "
            f"{s['tick10_p99_ms']:9.1f} {s['tick10_max_ms']:9.1f} "
            f"{s['burst_p50_s']:14.3f} /{s['burst_max_s']:7.3f}"
        )
    del order
    return out


def digest(predictor: SpotPricePredictor) -> list[tuple[str, float]]:
    """Return the predictions as (start, price) for before/after comparison."""
    return [(p["start"], p["price"]) for p in predictor.predictions]


async def main_async(args: argparse.Namespace) -> dict:
    monitor = Monitor()
    done = threading.Event()
    marks = PhaseMarks()
    instrument_all()
    for name in ("custom_components.open_spot_forecast.ml",):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        lg.addHandler(marks)
    result: dict = {}
    gap_profiler = GapProfiler(args.gaps / 1e3 if args.gaps else 0.02)

    if args.idle:
        loop_task = asyncio.create_task(
            run_loop_workload(monitor, done, args.connections)
        )
        t0 = time.perf_counter()
        await asyncio.sleep(args.idle_seconds)
        t1 = time.perf_counter()
        done.set()
        await loop_task
        return report("idle loop (no training)", monitor, {}, t0, t1)

    with tempfile.TemporaryDirectory(prefix="osf-bench-") as tmp:
        t_setup = time.perf_counter()
        ballast = make_ballast(args.ballast)  # noqa: F841 (kept alive on purpose)
        predictor, todays = make_predictor(Path(tmp), args.days)
        import gc

        gc.collect()
        print(f"gc-tracked objects: {len(gc.get_objects())}", flush=True)
        gc.callbacks.append(_gc_callback)
        print(f"setup {time.perf_counter() - t_setup:.1f} s", flush=True)
        weather_data: dict = {}
        # predict() needs >24 known prices to record the history and retrain
        prices = todays

        loop_task = asyncio.create_task(
            run_loop_workload(monitor, done, args.connections)
        )
        await asyncio.sleep(1.0)  # loop baseline before the work starts
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exec")
        if args.gaps:
            gap_profiler.start()
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        ok = await loop.run_in_executor(
            pool,
            lambda: predictor.predict(
                weather_data, prices, forecast_days=7, interval_minutes=15
            ),
        )
        t1 = time.perf_counter()
        if args.gaps:
            gap_profiler.stop()
        await asyncio.sleep(0.5)
        done.set()
        await loop_task
        pool.shutdown()
        print(
            f"predict() -> {ok}; trained={predictor.is_trained}, "
            f"{len(predictor.predictions)} predictions, "
            f"{predictor.training_samples} samples, "
            f"wall {t1 - t0:.1f} s, MemAvailable {mem_available_mb():.0f} MB"
        )
        result = report(args.label, monitor, marks.marks, t0, t1)
        report_gc(t0, t1)
        print(
            "\nloop stalls > 60 ms (10 ms tick) and where the worker was when the loop woke:"
        )
        for when, lag, site in STALLS:
            print(f"  t+{when - t0:5.2f}s  lag {lag * 1e3:6.0f} ms  {site}")
        if args.gaps:
            gap_profiler.report()
        if args.dump:
            Path(args.dump).write_text(json.dumps(digest(predictor)))
            print(f"predictions written to {args.dump}")
        predictor.storage.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--connections", type=int, default=6)
    parser.add_argument(
        "--no-fix",
        action="store_true",
        help="disable loop_friendly() (the 'before' measurement)",
    )
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--idle-seconds", type=float, default=5.0)
    parser.add_argument(
        "--busy",
        type=float,
        default=0.0,
        metavar="MS",
        help="loop callback spinning MS ms of Python per 10 ms (a busy HA loop)",
    )
    parser.add_argument("--switch", type=float, help="sys.setswitchinterval seconds")
    parser.add_argument("--label", default="train + predict in executor thread")
    parser.add_argument(
        "--gaps",
        type=float,
        default=0,
        metavar="MS",
        help="report GIL holds longer than MS milliseconds and who held them",
    )
    parser.add_argument("--dump", help="write the predictions here (json)")
    parser.add_argument(
        "--ballast",
        type=int,
        default=0,
        help="long-lived container objects to hold, to mimic HA's heap (e.g. 2000000)",
    )
    parser.add_argument("--min-free-mb", type=float, default=3500)
    args = parser.parse_args()
    start_memory_guard(args.min_free_mb)
    BUSY_MS[0] = args.busy
    if args.no_fix:
        from contextlib import nullcontext

        for module in (
            "custom_components.open_spot_forecast.ml.predictor",
            "custom_components.open_spot_forecast.ml.state_storage",
        ):
            setattr(sys.modules[module], "loop_friendly", nullcontext)
    if args.switch:
        sys.setswitchinterval(args.switch)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
