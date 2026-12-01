# Open Spot Forecast for Home Assistant

[![GitHub Release][releases-shield]][releases]
[![GitHub Downloads][downloads-shield]][downloads]
[![License][license-shield]][license]
[![BuyMeCoffee][buymecoffeebadge]][buymecoffee]
[![codecov][codecov-shield]][codecov]

## Introduction

**Open Spot Forecast** is a Home Assistant integration that predicts electricity
spot prices using machine learning, weather forecasts, and confirmed market data.
It runs a self-learning loop that compares its predictions against actual prices
and retrains on them, and measures its accuracy per lead time.

---

## Features

### Price Forecasting

- **ML-based spot price prediction** — a Gradient Boosting regressor (200 trees)
  predicts the price up to 7 days ahead at 15-minute resolution (96 slots/day)
- **26-feature model** — 15-minute time of day, public holidays, sun
  position over the bidding zone, ENTSO-E's week-ahead load forecast (with
  an API key), the natural-gas price (in regions where it helps), planned
  and unplanned outages of plants and interconnectors (Nord Pool's urgent
  market messages, used in SE3 and NO2, the regions where they lower the
  error at every forecast day), zone weather
  from Open-Meteo (wind at 80 m,
  temperature, irradiance, pressure, humidity across the bidding zone;
  trained on archived forecasts, like the forecasts it predicts from) and
  market-demand features, implemented in pure NumPy (no scikit-learn
  dependency)
- **Trains from day one** — the training window (default 180 days,
  configurable down to 30) of day-ahead prices and archived zone weather is
  backfilled in the background at setup (Nordpool prognoses only for the
  last 6 days, all Nordpool serves without a login), so the ML model is
  trained within minutes instead of weeks
- **Optional night-time retraining** — by default the model is retrained
  as before, when its training data changed (option "Retrain interval":
  every forecast run). Choose daily, weekly or monthly to retrain only at
  the "Retrain hour" (03:00 local time by default); every other forecast
  run (6-hourly, new tomorrow prices, restarts) then predicts with the
  saved model, so a Home Assistant Green is not busy for ~2 minutes
  several times a day.
  See [docs/retrain_schedule.md](docs/retrain_schedule.md)
- **Real consumer prices** — Stromligning integration provides prices with
  tariffs, fees, and VAT (what you actually pay) for display
- **Forecast of what you pay** — the model learns the raw day-ahead spot
  price (Stromligning's spot price sensors); the forecast adds each slot's
  tariffs (Stromligning's consumer minus spot price: grid tariffs, tax and
  fees, time of day included), your surcharge and VAT once:
  `(spot + tariff + surcharge) × (1 + VAT)`. With the day-ahead source there
  are no tariffs
- **Hourly prices** — optionally averages each hour's four 15-minute prices,
  for contracts billed by the hour

### Self-Learning

- **Measured bias** — the model's error with and without a per-slot bias
  correction is recorded per lead time; no correction is applied since it added
  error on live data (#206). Negative prices are forecast as negative
- **Solar scaling factor** — a learned EMA ratio between Solcast's estimate and
  actual inverter output
- **Adaptive confidence** — heuristic confidence early on, switching to a
  learned confidence score once enough samples accumulate
- **Live accuracy per lead time** — rolling 30-day MAE and RMSE of the
  forecast 1, 2, 3 and 4+ days ahead, so you can see how far to trust it

### Sensors

- Current price, today/tomorrow min/max/mean
- ML prediction (7-day forecast) with per-slot confidence and a p10/p90
  band (`price_low`/`price_high`) once enough errors are measured; the
  forecast attribute can use a compact layout (parallel arrays) that fits up
  to 168 hours in Home Assistant's attribute limit
- Prediction confidence and learning metrics
- Diagnostic forecast MAE/RMSE sensors per lead time (day 1/2/3/4+)
- Diagnostic forecast evaluation sensor: the day-ahead prediction next to
  the actual price for the last 48 hours, to chart predicted against actual
  (and the predictions made 12 and 48 hours ahead)
- Diagnostic day-ahead prediction sensor: what was predicted a day ago for
  the current slot, recorded in Home Assistant's history, so a history graph
  shows predicted against actual over weeks
- Diagnostic data sources sensor: how many sources are healthy, and per
  source the minutes since its last success and its last error. The config
  entry's diagnostics download holds the full record (API key redacted)
- Binary sensors for tomorrow's price availability and ML model training status
- Optional comparison with other forecasts: pick Stromligning's forecast
  sensor or an Energi Data Service sensor as an external forecast sensor and
  the forecast MAE/RMSE sensors show its error next to the ML forecast's, per
  lead time (it never changes the ML forecast). Pick the variant in the same
  terms as this integration's prices: with VAT set (the default 25 %) that is
  `sensor.stromligning_forecasts_vat`, not `sensor.stromligning_forecasts_ex_vat`
- Optional Predbat rate entities (import/export, today/tomorrow) in the
  shape of the Stromligning entities Predbat reads, with the 7-day forecast:
  see [QUICKSTART.md → Predbat](QUICKSTART.md#predbat)

### Actions

`open_spot_forecast.get_forecast` returns the whole forecast (up to 7 days,
beyond the sensor's attribute window) as response data, with the same unit,
tariffs, surcharge and VAT as the forecast sensor:

```yaml
action: open_spot_forecast.get_forecast
data:
  hours: 48 # optional; default: the whole forecast
  hourly: true # optional; default: the entry's hourly-average option
  include_known: true # optional; confirmed prices first, then the forecast
  # raw: true                   # optional; raw spot price per kWh, no tariffs, surcharge or VAT
  # start: "2026-09-25 00:00"  # optional; default: now
  # config_entry_id: ...        # optional with one entry
response_variable: forecast
```

The response has `known_until` (end of the confirmed prices), `unit`,
`interval_minutes` and `forecast`, a list of `start`, `end`, `price` and
`confidence` (and `source`, `actual` or `predicted`, with `include_known`).
A predicted interval also has `price_low` and `price_high`, its p10/p90 band:
about 1 in 10 actual prices is below `price_low` and 1 in 10 above
`price_high`. The band comes from the forecast's own errors of the last 30
days per lead time and hour, so it appears after about a week.
The forecast sensor can show the same continuous series (option "Include
confirmed prices in the forecast attribute"). With `raw: true` the prices are
the raw spot price per kWh without tariffs, surcharge or VAT (the same as the
Predbat export entities), e.g. for a feed-in tariff.

`open_spot_forecast.reset_learning` deletes an entry's learning database —
the learned corrections, accuracy metrics, stored predictions and the price
history the model trains on — so the self-learning starts over. The entities
refresh at once and the model retrains on the data collected afterwards:

```yaml
action: open_spot_forecast.reset_learning
# data:
#   config_entry_id: ...  # optional with one entry
```

### Dashboards, evcc and Predbat

[QUICKSTART.md → Dashboard](QUICKSTART.md#dashboard) has tested
ApexCharts and Plotly Graph Card examples for the forecast (detailed and
compact format) and for predicted vs actual, plus a script that finds the
cheapest window with `get_forecast`.
[evcc](https://evcc.io/) can use the forecast as a grid tariff through a
user-defined tariff over Home Assistant's REST API (no built-in template):
see [QUICKSTART.md → evcc](QUICKSTART.md#evcc).
[Predbat](https://springfall2008.github.io/batpred/) can plan a battery
against the forecast through the optional Predbat rate entities, a drop-in
for the Stromligning entities in its `apps.yaml`: see
[QUICKSTART.md → Predbat](QUICKSTART.md#predbat).

### Data Sources

- **Stromligning** — confirmed consumer prices (96/day) and the raw spot price
- **Day-ahead prices** — [energy-charts.info](https://energy-charts.info/)
  for every region without an extra integration, with the
  [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) as
  fallback (API key) and ECB exchange rates for DKK/SEK/NOK
- **ENTSO-E load forecast** (optional, API key) — the week-ahead load
  forecast of the bidding zone, the model's demand input for days 3-7
- **Gas price** — [Instrat](https://energy.instrat.pl/)'s daily gas
  day-ahead index (CC BY-NC 4.0), in the regions where it improves the
  forecast
- **Outages** — [Nord Pool's urgent market messages](https://umm.nordpoolgroup.com/)
  (no key) or, for DE, NL, BE and FR, the
  [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)'s outage
  documents (API key): unavailable plant and interconnector capacity per
  slot, as known when each price was set. Only SE3 and NO2 fetch them (Nord
  Pool's messages): the backtest found no other region where they lower the
  error at every forecast day
- **Neighbouring zones** (DK1/DK2, on by default, can be turned off) — the
  cross-border model learns the neighbours' day-ahead prices from their
  weather and feeds the forecasts to the region's model (more CPU per
  training: about 20 s instead of a few seconds)
- **Met.no weather** — current weather + 48h hourly forecast (built into HA)
- **Open-Meteo** — 15-minute weather at several points across the bidding
  zone, 8 days ahead (no key; weather data by Open-Meteo.com, CC BY 4.0)
- **Solcast** — solar generation forecast
- **Nordpool prognoses** — market demand and generation forecasts

---

## Quick Start

1. **Install** Open Spot Forecast via the Marketplace (Home Assistant 2026.11+), HACS or manually.
2. **Configure** your region (DK1, DK2, SE3, SE4, NO2, FI, EE, LT, LV, NL, BE, FR, DE).
3. **Choose a price source** — Stromligning's sensors (DK1/DK2, consumer
   prices with tariffs) or the day-ahead price (all regions, spot price +
   VAT; optionally an ENTSO-E API key as fallback, which also adds ENTSO-E's
   week-ahead load forecast to the model; it can be added later in the
   options). A Nordpool sensor can be set as **Fallback Price Sensor** for
   days the day-ahead APIs have no prices for.
4. **Add weather sensors** (optional) to score the local weather forecast in
   the confidence; the model's weather comes from Open-Meteo.
5. **Let it learn** — accuracy improves as it accumulates history and self-corrects.

For detailed documentation, see the [`docs/`](docs/) directory.

---

## Requirements

To use this package, you need the following integrations:

- [Stromligning](https://github.com/MTrab/stromligning) — real consumer prices
  (DK1/DK2; not needed with the day-ahead price source)
- A weather entity (Met.no is built into Home Assistant and free)
- [Solcast](https://github.com/BJReplay/ha-solcast-solar) — solar forecast (optional)

---

## Installation

Open Spot Forecast needs Home Assistant 2026.10 or newer.

### Method 1: Marketplace (Home Assistant 2026.11 and newer)

Home Assistant 2026.11 ships HACS in core as the **Marketplace**. Open Spot
Forecast is not in its catalog, so add it from its link:

1. Go to **Settings** -> **Marketplace**.
2. Select **Add from link** and enter
   `https://github.com/woopstar/open_spot_forecast`.
3. Select **Install**.
4. Restart Home Assistant.

An install made with HACS moves to the Marketplace by itself on the first
start of 2026.11. Nothing needs to be done.

### Method 2: HACS (Home Assistant 2026.10)

1. In HACS, go to **Integrations**.
2. Click the three dots in the top-right corner, and select **Custom repositories**.
3. Add this repository URL and select **Integration** as the category:
   `https://github.com/woopstar/open_spot_forecast`
4. Click **Add**.
5. The integration will now appear in HACS under the **Integrations** section. Click **Install**.
6. Restart Home Assistant.

### Method 3: Manual Installation

1. Copy the `open_spot_forecast` folder to your `custom_components` folder in your Home Assistant configuration.
2. Restart Home Assistant.
3. Add the integration via the Home Assistant integrations page and configure your settings.

---

## Removal

1. In Home Assistant, go to **Settings** -> **Devices & Services**.
2. Find the **Open Spot Forecast** integration, click the menu icon (three dots), and select **Delete**.
3. Restart Home Assistant.

### If installed via the Marketplace

4. Go to **Settings** -> **Marketplace**, find Open Spot Forecast, click the menu icon (three dots), and select **Remove**.
5. Restart Home Assistant again.

### If installed via HACS (Home Assistant 2026.10)

4. In HACS, go to **Integrations**, find Open Spot Forecast, click the menu icon (three dots), and select **Remove**.
5. Restart Home Assistant again.

### If installed manually

4. Delete the `custom_components/open_spot_forecast` folder from your Home Assistant configuration directory.
5. Restart Home Assistant.

---

## Documentation

Full documentation is available in the [`docs/`](docs/) directory:

- **[Architecture](docs/architecture.md)** — System overview, data sources, data flow
- **[ML Documentation](docs/ml_documentation.md)** — Model, 26-feature vector, confidence
- **[Self-Learning](docs/self_learning.md)** — Self-learning loop, bias correction
- **[Persistence](docs/persistence.md)** — SQLite storage schema and migrations
- **[Stromligning Integration](docs/stromligning_integration.md)** — Price sources (Stromligning, day-ahead)
- **[Using Existing Sensors](docs/using_existing_sensors.md)** — Sensor wiring reference

---

## Data Sources and Attribution

| Source                                                                       | Used for                                                                          | Licence / terms                                                                                                                                                                                                                            |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Stromligning](https://github.com/MTrab/stromligning)                        | Consumer and spot prices (DK1/DK2, `stromligning` source)                         | The Stromligning integration's terms                                                                                                                                                                                                       |
| [energy-charts.info](https://energy-charts.info/) (Fraunhofer ISE)           | Day-ahead prices (`dayahead` source), the backtest's prices                       | Per zone, as the API reports it: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Bundesnetzagentur \| SMARD.de (e.g. DK1, DK2, NO2, NL, FR, DE-LU); EPEX SPOT data for private and internal use only (e.g. SE3, FI, EE, LT, LV) |
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)             | Day-ahead price fallback, week-ahead load forecast and outage documents (API key) | [ENTSO-E terms and conditions](https://transparency.entsoe.eu/content/static_content/Static%20content/terms%20and%20conditions/terms%20and%20conditions.html)                                                                              |
| [European Central Bank](https://data.ecb.europa.eu/)                         | EUR reference exchange rates (day-ahead prices in DKK/SEK/NOK)                    | ECB data, reusable with the source acknowledged                                                                                                                                                                                            |
| [Open-Meteo.com](https://open-meteo.com/)                                    | Zone weather forecasts; archived forecasts for the backtest                       | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)                                                                                                                                                                                  |
| [Nord Pool](https://data.nordpoolgroup.com/)                                 | Consumption and production prognoses                                              | Nord Pool's data portal terms                                                                                                                                                                                                              |
| [Nord Pool UMM](https://umm.nordpoolgroup.com/)                              | Outage messages (planned and unplanned unavailability)                            | Nord Pool's UMM terms (REMIT transparency data, public API)                                                                                                                                                                                |
| [Energi Data Service](https://www.energidataservice.dk/) (Energinet)         | Dated national charges (net and system tariff, electricity tax) in the forecast   | Energi Data Service's terms (public API, no key)                                                                                                                                                                                           |
| Met.no (HA weather), [Solcast](https://github.com/BJReplay/ha-solcast-solar) | Local weather, solar forecast                                                     | Their integrations' terms                                                                                                                                                                                                                  |

Every entity credits the sources its value comes from in Home Assistant's
**attribution** (the entity's more-info dialog): the price sensors the price
sources (energy-charts.info with the zone's licence, and ENTSO-E when its
fallback is configured), and the forecast, confidence, learning and accuracy
sensors everything the model learns from, e.g. _Prices: energy-charts.info
(CC BY 4.0, Bundesnetzagentur | SMARD.de) · Weather: Open-Meteo.com (CC BY
4.0) · Prognoses: Nord Pool_, plus _Load forecast: ENTSO-E Transparency
Platform_ with an ENTSO-E key and _Outages: Nord Pool UMM_ or _Outages:
ENTSO-E Transparency Platform_ in the regions that use them. Stromligning's prices are credited by the
Stromligning integration.

**Credit: [EpexPredictor](https://github.com/b3nn0/EpexPredictor)** (BSD-3-Clause)
inspired much of OSF's data and model design: gap-aware incremental data
stores, day-ahead prices from energy-charts.info with ENTSO-E as fallback,
ENTSO-E's week-ahead load forecast as a daily min/max curve,
weather from Open-Meteo at several points per bidding zone, training on
archived forecasts, and the rolling backtest with a LightGBM reference. OSF
(MIT) reimplements these ideas; no EpexPredictor code is copied, so no BSD-3
notice is needed. Code ported from it in the future must keep its copyright
notice and licence text (e.g. in a `NOTICE` file).

---

[releases-shield]: https://img.shields.io/github/v/release/woopstar/open_spot_forecast?style=for-the-badge
[releases]: https://github.com/woopstar/open_spot_forecast/releases
[downloads-shield]: https://img.shields.io/github/downloads/woopstar/open_spot_forecast/total.svg?style=for-the-badge
[downloads]: https://github.com/woopstar/open_spot_forecast/releases
[license-shield]: https://img.shields.io/github/license/woopstar/open_spot_forecast?style=for-the-badge
[license]: https://github.com/woopstar/open_spot_forecast/blob/main/LICENSE
[buymecoffeebadge]: https://img.shields.io/badge/buy%20me%20a%20coffee-donate-FFDD00.svg?style=for-the-badge&logo=buymeacoffee
[buymecoffee]: https://www.buymeacoffee.com/woopstar
[codecov-shield]: https://codecov.io/github/woopstar/open_spot_forecast/graph/badge.svg
[codecov]: https://codecov.io/github/woopstar/open_spot_forecast
