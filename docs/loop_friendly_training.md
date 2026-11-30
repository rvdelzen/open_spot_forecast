# Loop-friendly training

A retrain or a forecast run used to freeze Home Assistant's event loop for
seconds (17.4 s measured on a Home Assistant Green; the Zigbee NCP watchdog
failed). All OSF heavy work already runs in executor threads, so the loop was
not blocked by OSF's own code: it was starved of the GIL.

## Cause: the GIL switch interval ("convoy effect")

A thread running Python bytecode keeps the GIL until another thread has
waited for it a whole _switch interval_ (`sys.getswitchinterval()`, 5 ms by
default). The event loop releases the GIL at every syscall (`send`, `recv`,
`stat`, `read`, `epoll_wait`, …) and has to wait for it again afterwards. With
a busy Python thread next to it, **every syscall of the loop costs up to 5 ms**.
A loop callback that makes 1000 syscalls (an entity poll that reads files, an
MQTT or websocket handler, …) takes seconds instead of milliseconds. HA's own
debug output then names an unrelated callback ("took 17.898 s"), because
the loop is what is starved, not the callback.

The phases that are pure Python (per-sample dict building, `build_feature_row`,
`build_feature_vector`, the sensor's attribute build, the saves) cause it. The
gradient-boosting fit itself is mostly numpy calls that release the GIL and
did not starve the loop on the development machine.

It needs two or more cores (pinned to one core the effect disappears), as on
every real Home Assistant machine.

## Measurements

`scripts/loop_starvation_bench.py` runs the real `SpotPricePredictor.predict`
(region NL, 180 days × 96 slots = 17 280 training samples, 672 predictions,
Open-Meteo zone weather stored) in a `ThreadPoolExecutor` thread while the
asyncio loop runs six socketpair ping-pong connections (bursty, like HA), a
10 ms and a 1 s tick, and a callback that makes 200 `os.stat` calls (reported
per 1000 syscalls, "callback took X s"). Dev box (8 cores, glibc, Python 3.14);
the Green is roughly 10× slower, so scale the absolute numbers up.

| (3 runs each)                           | before (5 ms) | after (0.1 ms) |
| --------------------------------------- | ------------- | -------------- |
| loop round trip max                     | 106–896 ms    | 12–14 ms       |
| loop freeze (gap between two events)    | 601–897 ms    | 75–102 ms      |
| 10 ms tick lag max                      | 591–809 ms    | 64–82 ms       |
| 1000-syscall callback, worst            | 3.0–4.1 s     | 0.05–0.08 s    |
| 1000-syscall callback, during feature build, mean | 0.1–0.6 s | 0.05 s |
| training + prediction wall time         | 2.6–3.0 s     | 2.5–2.6 s      |

Where the time went (before), per function: `get_all_historical_prices`
(building the 17k feature rows, 1.1 s) and the start of `_model_inputs` made
the loop's round trips 70–340 ms and a 1000-syscall callback 0.5–1.8 s;
`gc` was ruled out (with 2.2 M long-lived objects, young collections took at
most 4 ms, one gen-2 collection 88 ms); the single longest GIL hold of a C call
was `SeriesStorageMixin.load_series` (`fetchall` of the weather rows, 70–90 ms).

## Fix

`ml/loop_friendly.py`: `loop_friendly()`, a context manager that lowers the
process-wide switch interval to 0.1 ms while a heavy executor job runs and
restores it afterwards (reference counted, so overlapping jobs and nesting are
safe; an already lower interval is never raised). It changes only how threads
take turns, not what they compute: trees, predictions and holdout metrics are
bit-identical (`tests/test_loop_friendly.py`, and 670 compared slots of the
benchmark with a maximum difference of 0.0).

It wraps the three executor jobs that spend seconds in Python:

- `SpotPricePredictor.predict` (training, prediction, storing for self-learning),
- `LearningStorage.save_all` (saving the learning data),
- `PricePredictionSensor._build_state` (the week of forecast attributes).

Why not the alternatives: cooperative `time.sleep()` yields in the hot loops
would slow training by the sleep and still leave the loop waiting up to the
chunk length per syscall; a separate process would remove the GIL entirely but
costs a spawn, a pickle of the training matrix and HA discourages `fork` in a
threaded process. 0.5 ms only helped a fraction as much as 0.1 ms
(worst 1000-syscall callback 0.31 s vs 0.06 s); 0.1 ms cost no measurable
training time.

## Expected effect, and what is not covered

Per-syscall waits of the loop during a retrain go from up to 5 ms to about
0.1 ms, so a callback that took 17.9 s should take well under a second, and
the multi-second stalls should end. Single long C calls (a `fetchall`, one
numpy call, a garbage collection) still hold the GIL until they return; on the
benchmark the longest is 60–100 ms, so a few hundred ms on a Green.

Not reproduced on the development machine, and therefore unverified: the
Green's 95 s fit phase (about 70× this machine's, more than the CPU ratio) and
the stalls it showed while the fit ran. A busy loop (4 ms of Python per 10 ms)
did not slow the fit here (0.8 s either way). If the loop is still starved on
the Green after this change, measure again with `loop_starvation_bench.py` and
`py-spy dump`, and consider running the fit in a separate process.

The 16.6 s stall after the state write is outside OSF's code: it happens in the
recorder/MQTT while the state with its large attributes is stored. The
smaller the attributes (e.g. fewer hours in the compact format), the smaller it
is.

## Reproduce

```bash
python scripts/loop_starvation_bench.py --no-fix   # before
python scripts/loop_starvation_bench.py            # after
python scripts/loop_starvation_bench.py --gaps 25  # who holds the GIL > 25 ms
python scripts/loop_starvation_bench.py --switch 0.0005 --no-fix  # try an interval
```

## Every executor job

Measured on a Home Assistant Green with asyncio debug (2026-11-30, 19:33-19:34
CET): after a config-entry reload all 23 entities had written their state
(the last at 19:33:50.110), and then the event loop froze for 16.9 s
(`Executing <Task finished ... EntityPlatform._async_add_entity() ...> took
16.919 seconds`). Right after it the background task
`open_spot_forecast_history_backfill` resumed in `_backfill_prices` →
`PriceHistory.async_history` → the time-series source's `async_update`,
`_stored` and `async_load` executor jobs, and one later backfill step took
1.193 s *on* the loop. The blamed task is a victim: it is the GIL convoy
described above. Only `_build_state`, the state-storage save and
`predict()` used `loop_friendly()`; the other ~34 executor jobs (storage reads
and upserts, series timestamps, source state, outage storage, learning, the
evaluation window, external forecasts, retraining, the setup loads) ran Python
with the default 5 ms switch interval, so each syscall of the loop waited up to
5 ms.

Since this change every `hass.async_add_executor_job` in the integration goes
through `async_add_loop_friendly_job(hass, target, *args)` in
`ml/loop_friendly.py`, which runs the target inside `loop_friendly()` (it is
reference-counted, so overlapping jobs are fine). `tests/test_loop_friendly_jobs.py`
fails if a plain `async_add_executor_job(` call is added elsewhere.

The CPU work the backfill did on the loop moved into the executor too:
`PriceHistory.async_history` and `async_read` convert the stored rows
(`dayahead_prices_by_day`, `dayahead_spot_data`) in an executor job. What
remains on the loop in `history_updater` (`known`, `_first_price_day`) walks
the in-memory daily price list only (at most the training window's days).
