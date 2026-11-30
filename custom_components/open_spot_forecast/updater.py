"""The update cycle: price reads, the forecast pipeline and the timed updates.

``async_setup_entry`` builds one ``ForecastUpdater`` per config entry, runs
its initial fetch and registers its callbacks: ``new_quarter`` every 15
minutes, ``update_forecasts`` every 6 hours, ``new_day`` at midnight and
``check_tomorrow_prices`` through ``TomorrowPriceChecker``. The forecast
pipeline (weather → Nordpool prognoses → known-data end → predict → save)
exists once, in ``run_forecast``.

Prices come from Stromligning's sensors or, with the day-ahead source
(#27), from energy-charts / ENTSO-E through ``DayAheadPrices``. Stored
history is kept by gap-aware sources (``api/time_series_source.py``, #32):
the forecast refreshes today's and tomorrow's prognoses, and the history the
model trains on is backfilled and pruned by ``HistoryUpdaterMixin``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.util import dt as dt_util, slugify as util_slugify

from .api import NordpoolPrognosisSource, forecast_prognoses
from .api.entsoe_load import EntsoeLoadSource
from .api.gas_prices import GasPriceSource
from .api.openmeteo_weather import OpenMeteoWeatherSource
from .api.tariff_changes import TariffChangeSource
from .api.time_series_source import TimeSeriesSource
from .const import (
    ENTSOE_LOAD_REGIONS,
    GAS_PRICE_REGIONS,
    PRICE_SOURCE_DAYAHEAD,
    STROMLIGNING_REGIONS,
    UPDATE_SIGNAL,
    UPDATE_SIGNAL_FORECAST,
    WEATHER_POINTS,
)
from .external_forecasts import async_record_external_forecasts
from .history_updater import HistoryUpdaterMixin, neighbour_sources, outage_source
from .ml.loop_friendly import async_add_loop_friendly_job
from .ml.predictor import SpotPricePredictor
from .ml.storage import LearningStorage
from .price_series import carry_over_day_prices
from .price_source import DayAheadPrices, PriceSettings
from .sensor_entities import SensorEntities
from .sensor_reader import SensorReader, async_read_weather_forecast
from .source_health import SPOT_SENSOR_SOURCE, STROMLIGNING_SOURCE, SourceHealth
from .spot_prices import dayahead_spot_data, fill_missing_days, ml_price_inputs
from .tariffs import TariffSchedule
from .time_slots import (
    floor_to_slot,
    local_midnight,
    slot_index_in_day,
    tomorrow_prices_complete,
    utc_slot_key,
)

_LOGGER = logging.getLogger(__name__)

# How far ahead the model predicts, and its slot length
FORECAST_DAYS = 7
INTERVAL_MINUTES = 15


class ForecastUpdater(HistoryUpdaterMixin):
    """Keeps a config entry's ``api_data`` current and runs the forecast."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        api_data: dict[str, Any],
        sensors: SensorEntities,
        sensor_reader: SensorReader,
        ml_predictor: SpotPricePredictor | None,
        settings: PriceSettings | None = None,
        storage: LearningStorage | None = None,
    ) -> None:
        """Initialize the updater; nothing is read until a method is called.

        Args:
            hass: Home Assistant instance.
            entry: The config entry being updated.
            api_data: The entry's shared data (``hass.data[DOMAIN][entry_id]``).
            sensors: The entities to read.
            sensor_reader: Reads every external entity.
            ml_predictor: The price model, or None with ML prediction disabled.
            settings: The price source; Stromligning's sensors if None.
            storage: The learning database the day-ahead prices are stored
                in (the model's, or a separate one without ML).
        """
        self.hass = hass
        self.entry = entry
        self.api_data = api_data
        self.sensors = sensors
        self.sensor_reader = sensor_reader
        self.ml_predictor = ml_predictor
        self.region: str = api_data["region"]
        # Each source's last attempt, success and error (#276)
        self.health = api_data["source_health"] = SourceHealth()
        # Only the ML model uses the prognoses and the zone weather (#22), and
        # they live in its database
        self.nordpool = (
            NordpoolPrognosisSource(hass, ml_predictor.storage, self.region)
            if ml_predictor
            else None
        )
        self.weather = (
            OpenMeteoWeatherSource(hass, ml_predictor.storage, self.region)
            if ml_predictor and self.region in WEATHER_POINTS
            else None
        )
        self.settings = settings or PriceSettings.from_entry(entry)
        # ENTSO-E's week-ahead load forecast (#30): with a key, where it helps
        key = self.settings.entsoe_api_key
        self.load = (
            EntsoeLoadSource(hass, ml_predictor.storage, self.region, key)
            if ml_predictor and key and self.region in ENTSOE_LOAD_REGIONS
            else None
        )
        # The natural-gas price (#28), in the regions where it helps
        self.gas = (
            GasPriceSource(hass, ml_predictor.storage)
            if ml_predictor and self.region in GAS_PRICE_REGIONS
            else None
        )
        # Outage messages (#123, #138), in the regions where they help
        self.outages = outage_source(hass, ml_predictor, self.region, key)
        # The neighbours' prices and zone weather: the cross-border model's
        # stage 1 (#29), only when the option is on
        self.neighbour_prices, self.neighbour_weather = neighbour_sources(
            hass, ml_predictor, key
        )
        self.dayahead = (
            DayAheadPrices(hass, storage, self.region, self.settings)
            if self.settings.dayahead and storage is not None
            else None
        )
        # Dated national charges for the forecast's tariffs (#278): only
        # where Stromligning's consumer prices give the tariffs (DKK)
        self.tariff_changes = (
            TariffChangeSource(hass)
            if ml_predictor
            and not self.settings.dayahead
            and self.region in STROMLIGNING_REGIONS
            and self.settings.currency == "DKK"
            else None
        )
        # The training window's price history comes from the day-ahead APIs
        # whatever the displayed source: their spot price is the same series
        # as Stromligning's spot sensor, so a new install trains at once (#24)
        self.history_prices = self.dayahead or (
            DayAheadPrices(hass, ml_predictor.storage, self.region, self.settings)
            if ml_predictor
            else None
        )
        # The active sources, for the entities' attribution (#41)
        api_data["entsoe_fallback"] = bool(
            self.history_prices and self.settings.entsoe_api_key
        )
        api_data["history_prices"] = self.history_prices is not None
        # The last fallback-sensor message (#270), so it is logged once
        self._fallback_note = ""
        api_data["zone_weather"] = self.weather is not None
        api_data["entsoe_load"] = self.load is not None
        api_data["cross_border"] = bool(self.neighbour_prices)
        api_data["gas_price"] = self.gas is not None
        api_data["outages"] = self.outages.attribution if self.outages else None

    def _notify(self, signal: str) -> None:
        """Tell the entities that ``api_data`` changed."""
        async_dispatcher_send(self.hass, util_slugify(signal))

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------

    def read_spot_prices(self) -> None:
        """Read the raw spot price (the ML model's prices) into api_data.

        With the day-ahead source they are read with the prices
        (``async_read_prices``).
        """
        if self.ml_predictor and self.dayahead is None:
            read = self.sensor_reader.read_spot_prices(
                self.sensors.spot_price, self.sensors.spot_price_tomorrow
            )
            self.health.record_prices(SPOT_SENSOR_SOURCE, read)
            self._carry_over_spot(read)
            self._build_tariffs()

    def _carry_over_spot(self, read: dict[str, Any]) -> dict[str, Any]:
        """Store a spot read with today's prices of the last one it lacks (#277)."""
        spot_data = carry_over_day_prices(
            self.api_data.get("spot_data"), read, dt_util.now().date()
        )
        self.api_data["spot_data"] = spot_data
        return spot_data

    def _build_tariffs(self) -> None:
        """Consumer − spot per slot (#107, #278); kept without today's spot (#277)."""
        spot_data = self.api_data.get("spot_data") or {}
        if not spot_data.get("today") and "tariffs" in self.api_data:
            return
        changes = self.tariff_changes.charges if self.tariff_changes else None
        self.api_data["tariffs"] = TariffSchedule.from_prices(
            self.api_data.get("stromligning_data"), spot_data, changes
        )

    def _update_tariff_changes(self) -> None:
        """Fetch the dated national charges (daily) in the background (#291)."""
        if self.tariff_changes:
            self.tariff_changes.start_update(
                self.entry, dt_util.now().date(), self._tariffs_changed
            )

    def _tariffs_changed(self) -> None:
        """Rebuild the tariffs with new national charges; update the forecast."""
        self._build_tariffs()
        self._notify(UPDATE_SIGNAL_FORECAST)

    def read_consumer_prices(self) -> bool:
        """Read Stromligning's consumer prices (displayed) into api_data.

        The one place they are stored: the full read, the 15-minute update
        and midnight all go through it, so the entities never show an older
        read than the model learned from (#201). The tomorrow sensor's list
        is merged in, and a price that was read stays known when a later
        read lacks it (``carry_over_day_prices``): at midnight yesterday's
        ``tomorrow`` becomes ``today``.

        Returns:
            Whether today's prices are known. A sensor that is missing or
            reports invalid (all-zero) prices, e.g. after a restart, leaves
            the prices already read for today in place. ``last_update`` is
            the time of the last read that knew them (#207).
        """
        if not self.sensors.stromligning:
            return False
        api_data = self.api_data
        data = self.sensor_reader.read_stromligning_sensor(self.sensors.stromligning)
        self.health.record_prices(STROMLIGNING_SOURCE, data)
        _LOGGER.debug("Stromligning data: %s", data)
        if self.sensors.stromligning_tomorrow:
            tomorrow_data = self.sensor_reader.read_stromligning_tomorrow_sensor(
                self.sensors.stromligning_tomorrow
            )
            if tomorrow_data["available"] and tomorrow_data["tomorrow"]:
                data["tomorrow"] = tomorrow_data["tomorrow"]
                data["raw_tomorrow"] = tomorrow_data["raw_tomorrow"]
        previous = api_data.get("stromligning_data")
        data = carry_over_day_prices(previous, data, dt_util.now().date())
        if not data["today"] and not previous:
            return False
        # Stored without prices for today too: an earlier day's are not today's
        api_data["stromligning_data"] = data
        api_data["prices_today"] = data["today"]
        api_data["prices_tomorrow"] = data["tomorrow"]
        api_data["price_source"] = "stromligning"
        if not data["today"]:
            return False
        api_data["last_update"] = dt_util.now()
        return True

    def read_prices(self) -> bool:
        """Read today's and tomorrow's prices into api_data.

        Reads Stromligning's consumer prices (displayed) and the raw spot
        prices (the model's).

        Returns:
            Whether today's Stromligning prices are known (see
            ``read_consumer_prices``).
        """
        _LOGGER.debug("Reading today's and tomorrow's prices")
        loaded = self.read_consumer_prices()
        self.read_spot_prices()
        return loaded

    async def async_read_prices(self) -> bool:
        """Read today's and tomorrow's prices from the configured source.

        The day-ahead source fetches what is missing and converts the prices
        into the configured currency; its raw spot prices are the model's, and
        the sensors show them with the surcharge and VAT. Without today's
        prices the previous ones are kept.

        Returns:
            Whether today's prices were read.
        """
        if self.dayahead is None:
            return self.read_prices()
        today = dt_util.now().date()
        source = self.dayahead.source
        try:
            spot_data = await self.dayahead.async_read(today)
        except Exception as err:
            _LOGGER.warning("Could not read the day-ahead prices: %s", err)
            self.health.record_failure(source.source_name, err)
            spot_data = dayahead_spot_data((), lambda _day: None, today)
        else:
            self.health.record_source_prices(source, spot_data)
        self._fill_from_price_sensor(spot_data)
        spot_data = self._carry_over_spot(spot_data)
        if not spot_data["today"]:
            return False
        # Raw spot prices: the sensors add the surcharge and VAT (#39)
        self.api_data["prices_today"] = spot_data["today"]
        self.api_data["prices_tomorrow"] = spot_data["tomorrow"]
        self.api_data["price_source"] = PRICE_SOURCE_DAYAHEAD
        self.api_data["price_license"] = self.dayahead.license_info
        self.api_data["last_update"] = dt_util.now()
        return True

    def _fill_from_price_sensor(self, spot_data: dict[str, Any]) -> None:
        """Take the days the day-ahead APIs lack from the fallback sensor (#270).

        Its prices are used only in the configured currency (they must be
        the spot price excl. VAT); each change in its use is logged once.
        """
        entity_id = self.sensors.fallback_price
        if not entity_id or (spot_data["today"] and spot_data["tomorrow"]):
            return
        fallback = self.sensor_reader.read_price_sensor(entity_id)
        currency = fallback.get("currency")
        level, note = logging.INFO, ""
        if currency and currency != self.settings.currency:
            level = logging.WARNING
            note = (
                f"ignored: its prices are in {currency}, not {self.settings.currency}"
            )
        elif filled := fill_missing_days(spot_data, fallback):
            note = f"used for {' and '.join(filled)}: the day-ahead APIs have none"
        if note and note != self._fallback_note:
            _LOGGER.log(level, "Fallback price sensor %s %s", entity_id, note)
        self._fallback_note = note

    def update_tomorrow_available(self) -> bool:
        """Recompute tomorrow_available; return True if tomorrow just became complete."""
        was_complete = self.api_data["tomorrow_available"]
        self.api_data["tomorrow_available"] = tomorrow_prices_complete(
            self.api_data["prices_tomorrow"]
        )
        arrived = bool(self.api_data["tomorrow_available"] and not was_complete)
        if arrived:
            _LOGGER.info(
                "Tomorrow's prices are complete (%d intervals)",
                len(self.api_data["prices_tomorrow"]),
            )
        return arrived

    # ------------------------------------------------------------------
    # Forecast pipeline
    # ------------------------------------------------------------------

    async def _read_weather(self) -> dict[str, Any]:
        """Read the weather sensors, Solcast and the hourly weather forecast."""
        weather_data: dict[str, Any] = {}
        solar_forecast = self.sensors.solar_forecast
        if self.sensors.has_weather:
            weather_data = self.sensor_reader.read_weather_sensors(
                self.api_data["sensor_config"]
            )
            _LOGGER.debug("Weather data from sensors: %s", weather_data)

            if solar_forecast and "solcast" in solar_forecast.lower():
                weather_data["solcast_forecast"] = (
                    self.sensor_reader.read_solcast_sensor(solar_forecast)
                )

        # Hourly weather forecast for time-varying per-slot features
        wind_speed = self.sensors.wind_speed
        if wind_speed and wind_speed.startswith("weather."):
            forecast = await async_read_weather_forecast(self.hass, wind_speed)
            if forecast:
                weather_data["weather_forecast"] = forecast
        return weather_data

    async def run_forecast(self) -> None:
        """Run the forecast pipeline once.

        Reads the weather and today's and tomorrow's Nordpool prognoses
        (refreshed from Nordpool), then predicts from the known raw
        spot prices onwards and saves the learning data. Without an ML
        predictor only the weather is read.
        """
        weather_data = await self._read_weather()
        self.api_data["weather_data"] = weather_data
        await self._update_prognoses(weather_data)
        self._update_tariff_changes()
        await self._update_ahead(
            self.weather, weather_data, "zone_weather", "Open-Meteo weather"
        )
        await self._update_ahead(
            self.load, weather_data, "load_forecast", "ENTSO-E load forecast"
        )
        await self.update_gas_price(weather_data)
        forecast_end = local_midnight(
            dt_util.now().date() + timedelta(days=FORECAST_DAYS + 1)
        )
        await self.update_outages(weather_data, forecast_end)
        await self.update_neighbours(forecast_end)

        ml_predictor = self.ml_predictor
        if ml_predictor and weather_data:
            # The model's prices: raw spot excl. VAT, today then tomorrow, and
            # where they end (predictions start there)
            all_known_prices, known_data_end_time = ml_price_inputs(
                self.api_data.get("spot_data")
            )
            _LOGGER.info(
                "Running ML predictions with %d price samples (known data ends at %s)",
                len(all_known_prices),
                known_data_end_time,
            )
            generated = await async_add_loop_friendly_job(
                self.hass,
                ml_predictor.predict,
                weather_data,
                all_known_prices,
                FORECAST_DAYS,
                INTERVAL_MINUTES,
                known_data_end_time,
            )
            # Without prices the last good forecast is kept, flagged stale (#277)
            if generated:
                self.api_data["forecast_generated_at"] = dt_util.now()
            self.api_data["forecast_stale"] = not generated
            self.api_data["ml_predictions"] = ml_predictor.predictions
            _LOGGER.info("Generated %d ML predictions", len(ml_predictor.predictions))
            # The stored predictions changed: so may a slot's day-ahead one (#113)
            await async_add_loop_friendly_job(
                self.hass, ml_predictor.refresh_day_ahead_predictions
            )
            # What the other forecasts show for the same slots, right now (#120)
            await async_record_external_forecasts(
                self.hass,
                self.sensor_reader,
                ml_predictor,
                self.sensors.external_forecasts,
                self.settings.output,
                self.api_data.get("tariffs"),
                known_data_end_time,
            )

            # Save learning data after prediction (includes stored predictions)
            await ml_predictor.save_learning_data()

    async def _update_prognoses(self, weather_data: dict[str, Any]) -> None:
        """Refresh today's and tomorrow's prognoses; attach the stored ones.

        Nordpool revises the current days, so they are re-fetched (an
        unpublished tomorrow waits for its retry time).
        """
        if self.nordpool is None:
            return
        today = dt_util.now().date()
        rows = await self._refresh(
            self.nordpool,
            local_midnight(today),
            local_midnight(today + timedelta(days=2)),
            "Nordpool prognoses",
        )
        if rows is not None:
            weather_data.update(forecast_prognoses(rows))

    async def _update_ahead(
        self,
        source: TimeSeriesSource | None,
        weather_data: dict[str, Any],
        key: str,
        label: str,
    ) -> None:
        """Refresh a revised forecast from yesterday to the forecast's end.

        Open-Meteo (``zone_weather``, #22) and ENTSO-E (``load_forecast``,
        #30) revise their forecasts, so yesterday and every day ahead are
        re-fetched; the stored rows from today on are attached for the
        prediction as ``weather_data[key]``.
        """
        if source is None:
            return
        today = dt_util.now().date()
        start = local_midnight(today)
        end = local_midnight(today + timedelta(days=FORECAST_DAYS + 1))
        rows = await self._refresh(source, start - timedelta(days=1), end, label)
        ahead = [
            row
            for row in rows or []
            if datetime.fromisoformat(row["timestamp"]) >= start
        ]
        if ahead:
            weather_data[key] = ahead

    async def async_initial_fetch(self) -> None:
        """Read the prices and weather and run the first forecast at setup."""
        _LOGGER.info("Starting initial data fetch for Open Spot Forecast")
        api_data = self.api_data

        if self.dayahead is not None:
            if not await self.async_read_prices():
                _LOGGER.warning("No day-ahead prices for today yet")
        elif self.sensors.stromligning:
            _LOGGER.info(
                "Reading prices from Stromligning sensor: %s",
                self.sensors.stromligning,
            )
            if not self.read_prices():
                _LOGGER.warning("Stromligning sensor has no valid prices yet")
        else:
            self.read_prices()
            _LOGGER.warning("No price sensor configured (Stromligning recommended)")

        _LOGGER.info(
            "Price data loaded: source=%s, today=%d prices, tomorrow=%d prices",
            api_data.get("price_source", "unknown"),
            len(api_data["prices_today"]),
            len(api_data["prices_tomorrow"]),
        )
        self.update_tomorrow_available()

        if (
            self.ml_predictor
            and self.dayahead is None
            and not api_data["spot_data"]["today"]
        ):
            _LOGGER.warning(
                "Spot price sensor %s has no prices: the ML forecast needs the raw "
                "spot price excl. VAT (Stromligning's spotprice_ex_vat sensor)",
                self.sensors.spot_price,
            )

        await self.run_forecast()
        weather_data = api_data["weather_data"]
        _LOGGER.info(
            "Weather data loaded: wind_speed=%s, temperature=%s, solar_power=%s",
            weather_data.get("wind_speed"),
            weather_data.get("temperature"),
            weather_data.get("solar_power"),
        )

        self.start_history_backfill()
        _LOGGER.info("Initial data fetch completed successfully")

    # ------------------------------------------------------------------
    # Tomorrow's prices
    # ------------------------------------------------------------------

    async def refresh_forecast(self) -> None:
        """Re-read the prices and re-run the forecast (the model retrains on new data)."""
        await self.async_read_prices()
        self.update_tomorrow_available()
        if self.ml_predictor:
            await self.run_forecast()
        self._notify(UPDATE_SIGNAL)

    def start_forecast_refresh(self) -> None:
        """Refresh the forecast in the background once tomorrow is complete."""
        self.entry.async_create_background_task(
            self.hass, self.refresh_forecast(), "open_spot_forecast_tomorrow_prices"
        )

    async def check_tomorrow_prices(self) -> bool:
        """Re-read the prices; refresh the forecast when tomorrow completes.

        Called by TomorrowPriceChecker from 13:00 local until tomorrow's
        prices are complete. Returns whether they are.
        """
        await self.async_read_prices()
        if self.update_tomorrow_available() and self.ml_predictor:
            self.start_forecast_refresh()
        self._notify(UPDATE_SIGNAL)
        return bool(self.api_data["tomorrow_available"])

    # ------------------------------------------------------------------
    # Timed updates
    # ------------------------------------------------------------------

    async def update_forecasts(self, _now: datetime) -> None:
        """Update ML forecasts (every 6 hours)."""
        _LOGGER.info("6-hour forecast update triggered")
        if self.ml_predictor:
            await self.run_forecast()
        self._notify(UPDATE_SIGNAL_FORECAST)
        _LOGGER.debug("6-hour forecast update completed")

    async def new_day(self, _now: datetime) -> None:
        """Handle new day - rotate tomorrow to today."""
        _LOGGER.debug("New day - rotating prices")
        api_data = self.api_data

        # Today's prices are known since yesterday (the day-ahead source
        # stored them, Stromligning's were its "tomorrow" list, which
        # read_consumer_prices carries over); tomorrow's come later
        api_data["prices_tomorrow"] = []
        if self.dayahead is not None:
            await self.async_read_prices()
        else:
            self.read_consumer_prices()
        api_data["tomorrow_available"] = False

        self.read_spot_prices()
        self._notify(UPDATE_SIGNAL)

        # Keep the stored history to the training window, and fill it in
        await self.prune_history()
        self.start_history_backfill()

    async def new_quarter(self, _now: datetime) -> None:
        """Update every 15 minutes and perform self-learning."""
        _LOGGER.info("15-minute update triggered for self-learning")
        api_data = self.api_data

        # Read the prices (displayed; also the tomorrow check). The day-ahead
        # source only requests missing prices, when they are due
        if self.dayahead is not None:
            await self.async_read_prices()
        else:
            # Stored whole: the current price follows the slots (#201)
            self.read_consumer_prices()

        tomorrow_arrived = self.update_tomorrow_available()

        # The model learns from the raw spot price, never the consumer price
        self.read_spot_prices()
        spot_today: list[float | None] = (api_data.get("spot_data") or {}).get(
            "today", []
        )

        if self.ml_predictor and self.sensors.wind_speed:
            await self._store_weather_snapshot(self.ml_predictor)
        if self.ml_predictor and spot_today:
            await self._learn_current_slot(self.ml_predictor, spot_today)

        # Tomorrow's prices extend the training data: refresh the forecast now
        # (the model retrains on them) instead of waiting for the next run
        if tomorrow_arrived and self.ml_predictor:
            self.start_forecast_refresh()

        self._notify(UPDATE_SIGNAL)
        _LOGGER.debug("15-minute update completed, sensors notified")

    async def _store_weather_snapshot(self, ml_predictor: SpotPricePredictor) -> None:
        """Store the current weather for historical training."""
        try:
            # Keyed by the UTC slot start, the one stored timestamp format
            now_ts = utc_slot_key(dt_util.utcnow())
            weather_now = self.sensor_reader.read_weather_sensors(
                self.api_data["sensor_config"]
            )
            await async_add_loop_friendly_job(
                self.hass,
                ml_predictor.storage.insert_weather_snapshot,
                now_ts,
                weather_now.get("temperature"),
                weather_now.get("wind_speed"),
                weather_now.get("wind_direction"),
                weather_now.get("cloud_coverage"),
                weather_now.get("humidity"),
                weather_now.get("solar_power"),
            )
        except Exception as err:
            _LOGGER.debug("Failed to store weather snapshot: %s", err)

    async def _learn_current_slot(
        self, ml_predictor: SpotPricePredictor, spot_today: list[float | None]
    ) -> None:
        """Compare the stored predictions for the current slot with its price."""
        try:
            # Today's confirmed prices include the current slot, so match
            # every stored prediction for it, whatever its lead time. The
            # lookup date must be today's: it is paired with today's price.
            slot_time = dt_util.now()

            # Today's spot prices are one value per 15-minute slot from local
            # midnight (the reader aligns them by timestamp), so the
            # current slot's price is at its position on that grid
            learn_dt = floor_to_slot(slot_time)
            price_index = slot_index_in_day(slot_time)
            actual_price = (
                spot_today[price_index] if price_index < len(spot_today) else None
            )

            # A missing slot (a gap in the source) is not learned from
            if actual_price is None:
                return
            learn_timestamp = learn_dt.isoformat()

            _LOGGER.info(
                "Self-learning: looking up prediction for %s (index %d, price %.2f)",
                learn_timestamp,
                price_index,
                actual_price,
            )

            # Feed actual price to learning loop
            learning_did_update = await async_add_loop_friendly_job(
                self.hass,
                ml_predictor.learn_from_actual_price,
                learn_timestamp,
                actual_price,
            )

            if learning_did_update:
                _LOGGER.debug(
                    "Self-learning: compared prediction for %s with actual price %.2f",
                    learn_timestamp,
                    actual_price,
                )
                # Only persist if learning actually found a match
                await ml_predictor.save_learning_data()
        except Exception as err:
            _LOGGER.error("Self-learning update error: %s", err, exc_info=True)
