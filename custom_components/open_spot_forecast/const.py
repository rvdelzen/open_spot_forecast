"""Constants for Open Spot Forecast integration."""

DOMAIN = "open_spot_forecast"

# Configuration keys
CONF_REGION = "region"
CONF_CURRENCY = "currency"
CONF_ENABLE_ML_PREDICTION = "enable_ml_prediction"
CONF_VAT = "vat"
CONF_PRICE_TYPE = "price_type"
CONF_PRECISION = "precision"
CONF_PREDICTION_HOURS = "prediction_hours"
# Days of price history the model trains on (#24); history older than this
# (plus a margin) is pruned, and missing days are backfilled
CONF_TRAINING_DAYS = "training_days"
# Price output (#39): a fixed surcharge per unit added to the spot price before
# VAT, and the mean of each local hour's four 15-min prices for contracts
# billed by the hour
CONF_SURCHARGE = "surcharge"
CONF_HOURLY_AVERAGE = "hourly_average"

# Weather sensor configuration keys
CONF_WIND_SPEED_SENSOR = "wind_speed_sensor"
CONF_WIND_DIRECTION_SENSOR = "wind_direction_sensor"
CONF_SOLAR_POWER_SENSOR = "solar_power_sensor"
CONF_SOLAR_FORECAST_SENSOR = "solar_forecast_sensor"
CONF_TEMPERATURE_SENSOR = "temperature_sensor"

# Stromligning's consumer price excl. VAT (#107): spot price plus surcharge,
# electricity tax and tariffs. Displayed with OSF's VAT; minus the spot price it
# is each slot's tariff, added to the forecast. New keys: a stored incl.-VAT
# entity must never be read as excl. VAT
CONF_CONSUMER_PRICE_SENSOR = "consumer_price_sensor"
CONF_CONSUMER_PRICE_TOMORROW_SENSOR = "consumer_price_tomorrow_sensor"
DEFAULT_CONSUMER_PRICE_SENSOR = "sensor.stromligning_current_price_ex_vat"
DEFAULT_CONSUMER_PRICE_TOMORROW_SENSOR = (
    "binary_sensor.stromligning_tomorrow_available_ex_vat"
)

# Where prices come from (#27): Stromligning's sensors (DK1/DK2 only), or the
# day-ahead auction prices from energy-charts.info, with the ENTSO-E
# Transparency Platform as fallback when an API key is configured
CONF_PRICE_SOURCE = "price_source"
CONF_ENTSOE_API_KEY = "entsoe_api_key"
PRICE_SOURCE_STROMLIGNING = "stromligning"
PRICE_SOURCE_DAYAHEAD = "dayahead"
PRICE_SOURCES = (PRICE_SOURCE_STROMLIGNING, PRICE_SOURCE_DAYAHEAD)
DEFAULT_PRICE_SOURCE = PRICE_SOURCE_STROMLIGNING
STROMLIGNING_REGIONS = ("DK1", "DK2")

# Raw day-ahead spot price, excl. VAT and tariffs: the ML model's training and
# prediction target (#16). VAT is applied once, in the sensor layer.
CONF_SPOT_PRICE_SENSOR = "spot_price_sensor"
CONF_SPOT_PRICE_TOMORROW_SENSOR = "spot_price_tomorrow_sensor"
DEFAULT_SPOT_PRICE_SENSOR = "sensor.stromligning_spotprice_ex_vat"
DEFAULT_SPOT_PRICE_TOMORROW_SENSOR = (
    "binary_sensor.stromligning_tomorrow_spotprice_ex_vat"
)

# Another integration's spot price sensor, read only when the day-ahead APIs
# have no prices for today or tomorrow (#270): Nordpool's raw_today and
# raw_tomorrow (start, value), or a list of prices (start, price)
CONF_FALLBACK_PRICE_SENSOR = "fallback_price_sensor"
FALLBACK_PRICE_ATTRIBUTES = (("raw_today", "raw_tomorrow"), ("prices",))

# Defaults
DEFAULT_NAME = "Open Spot Forecast"
DEFAULT_REGION = "DK1"
DEFAULT_CURRENCY = "DKK"
DEFAULT_VAT = 0.25
DEFAULT_PRECISION = 3
DEFAULT_PRICE_TYPE = "kWh"
PRICE_TYPES = ("kWh", "MWh", "Wh")
DEFAULT_SURCHARGE = 0.0
DEFAULT_HOURLY_AVERAGE = False
DEFAULT_PREDICTION_HOURS = 48
# The backtest's best window with the zone weather (docs/ml_documentation.md)
DEFAULT_TRAINING_DAYS = 180
TRAINING_DAYS_OPTIONS = [30, 60, 90, 120, 180]

# Retrain schedule (docs/retrain_schedule.md): the price model is trained at
# night, every RETRAIN_INTERVALS[interval] days; every other forecast run
# predicts with the saved model. "every_run" (the default) is the previous
# behaviour: retrain whenever the training inputs changed; the other intervals
# are opt-in.
CONF_RETRAIN_INTERVAL = "retrain_interval"
CONF_RETRAIN_HOUR = "retrain_hour"
RETRAIN_EVERY_RUN = "every_run"
RETRAIN_INTERVALS: dict[str, int | None] = {
    RETRAIN_EVERY_RUN: None,
    "daily": 1,
    "weekly": 7,
    "monthly": 30,
}
DEFAULT_RETRAIN_INTERVAL = RETRAIN_EVERY_RUN
DEFAULT_RETRAIN_HOUR = 3

# Platforms
PLATFORMS = ["sensor", "binary_sensor"]

# Update signals
UPDATE_SIGNAL = f"{DOMAIN}_signal_update"
UPDATE_SIGNAL_FORECAST = f"{DOMAIN}_signal_forecast_update"

# Nordpool API - REMOVED (replaced by Stromligning + weather entity)
# DMI API - REMOVED (replaced by weather entity via weather.get_forecasts)

# Supported regions. ``energy_charts`` is the bidding zone on energy-charts.info,
# ``entsoe`` its EIC code on the ENTSO-E Transparency Platform (#27),
# ``holidays`` its country in the ``holidays`` package (public-holiday feature, #26)
REGIONS: dict[str, dict[str, str | float]] = {
    "DK1": {
        "currency": "DKK",
        "country": "Denmark",
        "vat": 0.25,
        "tz": "Europe/Copenhagen",
        "energy_charts": "DK1",
        "entsoe": "10YDK-1--------W",
        "holidays": "DK",
    },
    "DK2": {
        "currency": "DKK",
        "country": "Denmark",
        "vat": 0.25,
        "tz": "Europe/Copenhagen",
        "energy_charts": "DK2",
        "entsoe": "10YDK-2--------M",
        "holidays": "DK",
    },
    "SE3": {
        "currency": "SEK",
        "country": "Sweden",
        "vat": 0.25,
        "tz": "Europe/Stockholm",
        "energy_charts": "SE3",
        "entsoe": "10Y1001A1001A46L",
        "holidays": "SE",
    },
    "SE4": {
        "currency": "SEK",
        "country": "Sweden",
        "vat": 0.25,
        "tz": "Europe/Stockholm",
        "energy_charts": "SE4",
        "entsoe": "10Y1001A1001A47J",
        "holidays": "SE",
    },
    "NO2": {
        "currency": "NOK",
        "country": "Norway",
        "vat": 0.25,
        "tz": "Europe/Oslo",
        "energy_charts": "NO2",
        "entsoe": "10YNO-2--------T",
        "holidays": "NO",
    },
    "FI": {
        "currency": "EUR",
        "country": "Finland",
        "vat": 0.255,
        "tz": "Europe/Helsinki",
        "energy_charts": "FI",
        "entsoe": "10YFI-1--------U",
        "holidays": "FI",
    },
    "EE": {
        "currency": "EUR",
        "country": "Estonia",
        "vat": 0.24,
        "tz": "Europe/Tallinn",
        "energy_charts": "EE",
        "entsoe": "10Y1001A1001A39I",
        "holidays": "EE",
    },
    "LT": {
        "currency": "EUR",
        "country": "Lithuania",
        "vat": 0.21,
        "tz": "Europe/Vilnius",
        "energy_charts": "LT",
        "entsoe": "10YLT-1001A0008Q",
        "holidays": "LT",
    },
    "LV": {
        "currency": "EUR",
        "country": "Latvia",
        "vat": 0.21,
        "tz": "Europe/Riga",
        "energy_charts": "LV",
        "entsoe": "10YLV-1001A00074",
        "holidays": "LV",
    },
    "NL": {
        "currency": "EUR",
        "country": "Netherlands",
        "vat": 0.21,
        "tz": "Europe/Amsterdam",
        "energy_charts": "NL",
        "entsoe": "10YNL----------L",
        "holidays": "NL",
    },
    "BE": {
        "currency": "EUR",
        "country": "Belgium",
        "vat": 0.06,
        "tz": "Europe/Brussels",
        "energy_charts": "BE",
        "entsoe": "10YBE----------2",
        "holidays": "BE",
    },
    "FR": {
        "currency": "EUR",
        "country": "France",
        "vat": 0.055,
        "tz": "Europe/Paris",
        "energy_charts": "FR",
        "entsoe": "10YFR-RTE------C",
        "holidays": "FR",
    },
    "DE": {
        "currency": "EUR",
        "country": "Germany",
        "vat": 0.19,
        "tz": "Europe/Berlin",
        "energy_charts": "DE-LU",
        "entsoe": "10Y1001A1001A82H",
        "holidays": "DE",
    },
}

# Countries whose public holidays differ by subdivision, and the subdivisions
# of their bidding zone: the holiday feature is the share of them observing a
# holiday (#26). Germany's 16 states; the package's "Augsburg" is a city.
# Other regions use the national calendar (France's subdivisions in the
# package are overseas territories, outside the bidding zone)
HOLIDAY_SUBDIVISIONS: dict[str, tuple[str, ...]] = {
    "DE": (
        "BB",
        "BE",
        "BW",
        "BY",
        "HB",
        "HE",
        "HH",
        "MV",
        "NI",
        "NW",
        "RP",
        "SH",
        "SL",
        "SN",
        "ST",
        "TH",
    ),
}

# Two-stage cross-border model (#29): day-ahead markets are coupled, so a
# region's model can take the price forecasts of the zones its interconnectors
# reach (DK1: Germany, the Netherlands (COBRA), NO2 (Skagerrak), SE3
# (Konti-Skan) and DK2 (Great Belt); DK2: DK1, Germany (Kontek) and SE4
# (Øresund)). On by default since #122: it trains extra models for every
# neighbour (about 20 s per training on a live DK1 instance) for 14-18 % lower
# MAE in the backtest
CONF_CROSS_BORDER = "cross_border"
DEFAULT_CROSS_BORDER = True
NEIGHBOURS: dict[str, tuple[str, ...]] = {
    "DK1": ("DE", "NL", "NO2", "SE3", "DK2"),
    "DK2": ("DK1", "DE", "SE4"),
}

# Regions whose model uses ENTSO-E's week-ahead load forecast (#30) when an
# ENTSO-E API key is configured. EpexPredictor's backtests found it hurts in
# Germany and the Netherlands, so it stays off there
ENTSOE_LOAD_REGIONS = frozenset(REGIONS) - {"DE", "NL"}

# Regions whose model uses the natural-gas price (#28): gas plants often set
# the marginal price. On where the backtest found a lower error at every
# horizon; off in SE3 and the Baltics, where it did not, and in FI, where it
# does not with the price as a band (#202; docs/ml_documentation.md)
GAS_PRICE_REGIONS = frozenset(REGIONS) - {"SE3", "FI", "EE", "LT", "LV"}

# Nord Pool publishes urgent market messages (UMMs, #123: planned and
# unplanned outages of production units and interconnectors) for its own
# delivery areas, the Nordics and the Baltics; DE, NL, BE and FR publish on
# the ENTSO-E platform instead (ENTSOE_OUTAGE_BORDERS, #138). The backtest
# can measure every area (UMM_AREAS); the model uses the features only in
# UMM_REGIONS, where the day-1 error drops and no later day's rises: SE3 and
# NO2 (#137: lower at every forecast day over the year to 2026-10-20, NO2 on
# the recent origins too). DK1 met it on the year to 2026-09-29 but not with
# the near-term model (#175), DK2, SE4, FI, EE, LT and LV never did
# (docs/ml_documentation.md → Nord Pool UMM outages)
UMM_AREAS = frozenset({"DK1", "DK2", "SE3", "SE4", "NO2", "FI", "EE", "LT", "LV"})
UMM_REGIONS: frozenset[str] = frozenset({"SE3", "NO2"})
# Regions with the near-term price model (#135): a second model with
# yesterday's same-slot price for the first forecast days (ml/price_lags.py).
# Only where the backtest measured it: in DK1 and DK2 the day-1 MAE drops by
# 3-5 % and no forecast day's MAE rises, with and without the cross-border
# model (docs/ml_documentation.md → Near-Term Model). Other regions are not
# measured and keep one model
NEAR_TERM_REGIONS = frozenset({"DK1", "DK2"})

# The ENTSO-E Transparency Platform's outage documents (#138): production and
# generation unit unavailability (A77/A80) are requested per bidding zone,
# transmission unavailability (A78) per border, in both directions. The
# borders of the zones that publish there (the neighbouring zones' EICs;
# zones outside REGIONS are given by EIC only). With an ENTSO-E key the
# backtest can measure every zone listed here; the model uses the documents
# only in ENTSOE_OUTAGE_REGIONS (docs/ml_documentation.md)
ENTSOE_OUTAGE_BORDERS: dict[str, tuple[str, ...]] = {
    "DE": (
        "10YDK-1--------W",  # DK1
        "10YDK-2--------M",  # DK2
        "10Y1001A1001A47J",  # SE4
        "10YNO-2--------T",  # NO2
        "10YNL----------L",  # NL
        "10YBE----------2",  # BE
        "10YFR-RTE------C",  # FR
        "10YCH-SWISSGRIDZ",  # CH
        "10YAT-APG------L",  # AT
        "10YCZ-CEPS-----N",  # CZ
        "10YPL-AREA-----S",  # PL
    ),
    "NL": (
        "10Y1001A1001A82H",  # DE-LU
        "10YBE----------2",  # BE
        "10YGB----------A",  # GB
        "10YNO-2--------T",  # NO2
        "10YDK-1--------W",  # DK1
    ),
    "BE": (
        "10YNL----------L",  # NL
        "10YFR-RTE------C",  # FR
        "10YGB----------A",  # GB
        "10Y1001A1001A82H",  # DE-LU
    ),
    "FR": (
        "10YBE----------2",  # BE
        "10Y1001A1001A82H",  # DE-LU
        "10YCH-SWISSGRIDZ",  # CH
        "10Y1001A1001A73I",  # IT-North
        "10YES-REE------0",  # ES
        "10YGB----------A",  # GB
    ),
}
ENTSOE_OUTAGE_REGIONS: frozenset[str] = frozenset()

# Prediction attribute window. The full 7-day forecast (672 slots) blows past
# Home Assistant's 16 KB attribute limit, so only the next N hours of predictions
# are surfaced as entity attributes: up to 72 hours in the detailed format, up
# to 168 in the compact one (#38). The get_forecast action returns them all.
PREDICTION_HOURS_OPTIONS = [12, 24, 36, 48, 60, 72, 96, 120, 144, 168]
DETAILED_MAX_PREDICTION_HOURS = 72

# Forecast attribute layout (#38): one dict per interval (detailed), or
# parallel arrays of start times, prices and confidences (compact, ~6x smaller)
CONF_ATTRIBUTE_FORMAT = "attribute_format"
ATTRIBUTE_FORMAT_DETAILED = "detailed"
ATTRIBUTE_FORMAT_COMPACT = "compact"
ATTRIBUTE_FORMATS = (ATTRIBUTE_FORMAT_DETAILED, ATTRIBUTE_FORMAT_COMPACT)
DEFAULT_ATTRIBUTE_FORMAT = ATTRIBUTE_FORMAT_DETAILED
# The recorder does not store a state's attributes above this size (JSON bytes)
RECORDER_MAX_ATTRIBUTES_BYTES = 16384

# Confirmed prices before the forecast (#40): the forecast attribute starts at
# the current slot with the known spot prices, each entry marked by its source
CONF_INCLUDE_KNOWN_PRICES = "include_known_prices"
DEFAULT_INCLUDE_KNOWN_PRICES = False
SOURCE_ACTUAL = "actual"
SOURCE_PREDICTED = "predicted"
# A prediction's p10/p90 bounds (#280): next to ``price``, in the same terms
PRICE_LOW = "price_low"
PRICE_HIGH = "price_high"
PRICE_BOUNDS = (PRICE_LOW, PRICE_HIGH)
SLOTS_PER_HOUR = 4  # 96 slots per day / 24 hours

# Predbat rate entities (#124): four sensors in the shape of Stromligning's
# (attributes prices_today / prices_tomorrow of {start, end, price}), so
# Predbat's apps.yaml can take OSF's forecast as its import and export rates.
# Import is what the user pays (spot + tariff + surcharge, incl. VAT), export
# the raw spot price excl. VAT. Off by default
CONF_PREDBAT_SENSORS = "predbat_sensors"
DEFAULT_PREDBAT_SENSORS = False
# Grid tariff per kWh excl. VAT added to the import price when the slot
# tariffs are unknown (the day-ahead source has none)
CONF_PREDBAT_TARIFF = "predbat_tariff"
DEFAULT_PREDBAT_TARIFF = 0.0
# Predbat multiplies a price by 100 (to øre) only if its unit contains "kr/";
# other currencies are exposed in cents with a unit that does not
PREDBAT_KRONE_CURRENCIES = frozenset({"DKK", "NOK", "SEK"})
PREDBAT_UNIT_KRONE = "kr/kWh"
PREDBAT_UNIT_CENT = "ct/kWh"

# Live forecast accuracy per lead time (slot start - time the prediction was
# stored). Each bucket holds lead times below its upper bound in hours and above
# the previous bucket's bound. The last bucket is open-ended because forecasts
# reach 7 days past the end of the known prices.
LEAD_TIME_BUCKETS: tuple[tuple[str, float], ...] = (
    ("day_1", 24.0),
    ("day_2", 48.0),
    ("day_3", 72.0),
    ("day_4_plus", float("inf")),
)
# Rolling window (days of slots) the per-bucket MAE/RMSE are computed over.
LEAD_TIME_WINDOW_DAYS = 30
# The bias offsets are learned per (slot, lead-time bucket) (#118). A
# prediction without a readable lead time, or for the slot already under way,
# counts as this bucket's. No bucket uses another's offset (#203).
BIAS_FALLBACK_BUCKET = LEAD_TIME_BUCKETS[0][0]

# External price forecasts recorded next to the model's own and scored per
# lead time (#120): sensors with a forecast in their attributes (Stromligning's
# forecast sensor, Energi Data Service). None by default
CONF_EXTERNAL_FORECAST_SENSORS = "external_forecast_sensors"
# The attributes an external forecast is read from, in this order:
# Stromligning's forecast sensor (``prices``: start, price) and Energi Data
# Service (``forecast``: hour, price)
EXTERNAL_FORECAST_ATTRIBUTES = ("prices", "forecast")
# The model's own rows among the per-slot errors kept next to the sources'
# (#157). A source is named by its entity id, which always has a dot
EXTERNAL_MODEL_SOURCE = "model"

# Predicted vs actual (#36): per slot, the prediction made closest to this
# long ahead is kept next to the actual price, for EVALUATION_KEEP_DAYS; the
# evaluation sensor shows the last EVALUATION_WINDOW_HOURS
EVALUATION_LEAD_HOURS = 24.0
EVALUATION_WINDOW_HOURS = 48
EVALUATION_KEEP_DAYS = 7
# The lead times a snapshot of the prediction is kept for (#113). The one at
# EVALUATION_LEAD_HOURS is always kept (the prediction closest to it, however
# far off); another one only if a prediction was made within half the gap to
# its nearest neighbour (12 h: 6-18 h ahead, 48 h: 36-60 h ahead)
EVALUATION_LEAD_TIMES: tuple[float, ...] = (12.0, EVALUATION_LEAD_HOURS, 48.0)
# How far ahead the day-ahead prediction of each coming slot is cached for the
# day-ahead prediction sensor (#113); every forecast run reloads it
DAY_AHEAD_PREDICTION_HOURS = 48
# A forecast kept without new prices is flagged stale (#277), and so is one
# older than two of the 6-hourly forecast runs
FORECAST_STALE_AFTER_HOURS = 12

# Open-Meteo weather (#22): no key, 15-minute data, 16 days ahead. Each region
# is sampled at a few fixed points across its bidding zone (wind and demand
# centres, plus an offshore wind area where there is one), as lat/lon
OPEN_METEO_API = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo's archive of past forecasts (#23): days before yesterday come
# from here, so training sees forecasts like the ones it predicts from
OPEN_METEO_ARCHIVE_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_POINTS: dict[str, tuple[tuple[float, float], ...]] = {
    "DK1": ((57.40, 10.24), (56.20, 8.42), (55.38, 9.60), (55.53, 7.91)),
    "DK2": ((55.98, 12.39), (54.91, 11.89), (55.12, 14.73), (55.05, 12.95)),
    "SE3": ((59.33, 18.06), (57.71, 11.97), (59.38, 13.50), (60.67, 17.14)),
    "SE4": ((55.60, 13.00), (56.66, 16.36), (56.03, 14.15), (56.67, 12.86)),
    "NO2": ((58.15, 8.00), (58.97, 5.73), (59.41, 5.27), (59.21, 9.61)),
    "FI": ((60.17, 24.94), (61.50, 23.76), (63.10, 21.62), (65.01, 25.47)),
    "EE": ((59.44, 24.75), (58.38, 26.72), (58.39, 24.50), (58.25, 22.50)),
    "LT": ((54.69, 25.28), (54.90, 23.90), (55.70, 21.13)),
    "LV": ((56.95, 24.11), (56.51, 21.01), (55.87, 26.54)),
    "NL": ((52.52, 6.08), (52.37, 4.90), (51.44, 5.48), (53.22, 6.57), (52.60, 4.10)),
    "BE": ((50.85, 4.35), (51.05, 3.72), (50.63, 5.57), (51.60, 2.90)),
    "FR": ((48.86, 2.35), (45.76, 4.84), (43.60, 1.44), (47.22, -1.55), (50.63, 3.06)),
    "DE": (
        (53.55, 9.99),
        (52.52, 13.40),
        (48.14, 11.58),
        (50.11, 8.68),
        (52.37, 9.73),
        (54.30, 6.60),
    ),
}

# Day-ahead price APIs (#27): energy-charts.info (no key; the licence is per
# zone and comes with each response) and ENTSO-E (API key, fallback)
ENERGY_CHARTS_API = "https://api.energy-charts.info/price"
ENTSOE_API = "https://web-api.tp.entsoe.eu/api"
# ECB euro reference rates, to convert EUR/MWh into the configured currency
ECB_RATES_API = "https://data-api.ecb.europa.eu/service/data/EXR"
# Day-ahead natural-gas price (#28): Instrat's daily TGE gas day-ahead index
# (PLN/MWh, energy.instrat.pl, CC BY-NC 4.0), a machine-readable proxy for the
# European gas price level; it scores like THE Day Ahead in the backtest
INSTRAT_GAS_API = "https://energy-api.instrat.pl/api/prices/gas_price_rdn_daily"
# Instrat's Cloudflare protection answers 403 to Home Assistant's default
# ``HomeAssistant/... aiohttp/...`` User-Agent, so requests identify the
# integration instead (verified 2026-09-30)
INSTRAT_USER_AGENT = (
    "OpenSpotForecast (+https://github.com/woopstar/open_spot_forecast)"
)

# Energi Data Service's DataHub price list (#278): dated tariffs, no key. The
# national charges, all owned by Energinet (GLN 5790000432752), ChargeType D03:
# 40000 Transmissions nettarif, 41000 Systemtarif, EA-001 Elafgift. DKK/kWh
# excl. VAT; ValidFrom/ValidTo and Price1..Price24 (hour 00-01 first, only
# Price1 for a flat rate) are Danish local time (verified 2026-11-23)
DATAHUB_PRICELIST_API = "https://api.energidataservice.dk/dataset/DatahubPricelist"
ENERGINET_GLN = "5790000432752"
NATIONAL_CHARGE_CODES = ("40000", "41000", "EA-001")
DATAHUB_TZ = "Europe/Copenhagen"

# Nordpool dataportal API (consumption and production prognoses)
NORDPOOL_API = "https://dataportal-api.nordpoolgroup.com/api"
# Nord Pool's UMM (urgent market messages) public API (#123): outages of
# production units and interconnectors, JSON, no key, every message version
# back to 2015 (verified 2026-10-02; Home Assistant's User-Agent is accepted)
NORDPOOL_UMM_API = "https://ummapi.nordpoolgroup.com/messages"
# Nordpool's delivery day (the API's ``date``) is the CET/CEST calendar day,
# for every delivery area
NORDPOOL_MARKET_TZ = "Europe/Berlin"
# Without a login the dataportal only serves the last 7 delivery days; older
# days answer 401 (verified 2026-09-30). Prognosis history is requested this
# many days back, a day inside the window because its roll-over time is unknown
NORDPOOL_HISTORY_DAYS = 6

# Nordpool's dataportal API sits behind Cloudflare bot protection. A browser-like
# User-Agent avoids being flagged as a script, which surfaces as HTTP 403. A 401
# is a delivery day older than NORDPOOL_HISTORY_DAYS, not a bot block.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

# Status codes that indicate a transient failure worth retrying with backoff.
# 429 (rate limit) and 5xx (server errors) may resolve on retry. 401/403 are
# deliberately excluded: they signal an auth/permission/bot-block failure that
# will not succeed on retry, and retrying them with backoff previously stalled
# startup for minutes when the Nordpool API refused our requests.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# Maximum retry attempts (in addition to the initial request).
MAX_RETRIES = 3

# Initial backoff delay in seconds; doubles on each retry (1s, 2s, 4s).
RETRY_BASE_DELAY = 1.0

# Price conversion
PRICE_IN = {"kWh": 1000, "MWh": 1, "Wh": 1000000}

# Startup message
STARTUP = """
-------------------------------------------------------------------
Open Spot Forecast
Version: %s
This is a custom integration
If you have any issues, open an issue here:
https://github.com/woopstar/open_spot_forecast/issues
-------------------------------------------------------------------
"""
