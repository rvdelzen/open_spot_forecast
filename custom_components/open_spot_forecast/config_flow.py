"""Config flow for Open Spot Forecast."""

import logging
from typing import Any

from homeassistant import config_entries
from homeassistant.config_entries import ConfigFlowResult
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
    selector,
)

from .const import (
    ATTRIBUTE_FORMATS,
    CONF_ATTRIBUTE_FORMAT,
    CONF_CONSUMER_PRICE_SENSOR,
    CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
    CONF_CROSS_BORDER,
    CONF_CURRENCY,
    CONF_ENABLE_ML_PREDICTION,
    CONF_ENTSOE_API_KEY,
    CONF_EXTERNAL_FORECAST_SENSORS,
    CONF_FALLBACK_PRICE_SENSOR,
    CONF_HOURLY_AVERAGE,
    CONF_INCLUDE_KNOWN_PRICES,
    CONF_PRECISION,
    CONF_PREDBAT_SENSORS,
    CONF_PREDBAT_TARIFF,
    CONF_PREDICTION_HOURS,
    CONF_PRICE_SOURCE,
    CONF_PRICE_TYPE,
    CONF_REGION,
    CONF_RETRAIN_HOUR,
    CONF_RETRAIN_INTERVAL,
    CONF_SOLAR_FORECAST_SENSOR,
    CONF_SOLAR_POWER_SENSOR,
    CONF_SPOT_PRICE_SENSOR,
    CONF_SPOT_PRICE_TOMORROW_SENSOR,
    CONF_SURCHARGE,
    CONF_TEMPERATURE_SENSOR,
    CONF_TRAINING_DAYS,
    CONF_VAT,
    CONF_WIND_DIRECTION_SENSOR,
    CONF_WIND_SPEED_SENSOR,
    DEFAULT_ATTRIBUTE_FORMAT,
    DEFAULT_CONSUMER_PRICE_SENSOR,
    DEFAULT_CONSUMER_PRICE_TOMORROW_SENSOR,
    DEFAULT_CROSS_BORDER,
    DEFAULT_CURRENCY,
    DEFAULT_HOURLY_AVERAGE,
    DEFAULT_INCLUDE_KNOWN_PRICES,
    DEFAULT_PRECISION,
    DEFAULT_PREDBAT_SENSORS,
    DEFAULT_PREDBAT_TARIFF,
    DEFAULT_PREDICTION_HOURS,
    DEFAULT_PRICE_SOURCE,
    DEFAULT_PRICE_TYPE,
    DEFAULT_REGION,
    DEFAULT_RETRAIN_HOUR,
    DEFAULT_RETRAIN_INTERVAL,
    DEFAULT_SPOT_PRICE_SENSOR,
    DEFAULT_SPOT_PRICE_TOMORROW_SENSOR,
    DEFAULT_SURCHARGE,
    DEFAULT_TRAINING_DAYS,
    DEFAULT_VAT,
    DOMAIN,
    NEIGHBOURS,
    PREDICTION_HOURS_OPTIONS,
    PRICE_SOURCE_STROMLIGNING,
    PRICE_SOURCES,
    PRICE_TYPES,
    REGIONS,
    RETRAIN_INTERVALS,
    STROMLIGNING_REGIONS,
    TRAINING_DAYS_OPTIONS,
)
from .sensor_entities import configured_option, external_forecast_sensors
from .validation import vol

_LOGGER = logging.getLogger(__name__)


def price_regions() -> list[str]:
    """Return the regions a price source covers (energy-charts or ENTSO-E)."""
    return sorted(
        region
        for region, zone in REGIONS.items()
        if zone.get("energy_charts") or zone.get("entsoe")
    )


def validate_price_source(user_input: dict[str, Any]) -> str | None:
    """Return the error key for an unusable region/price source, or None."""
    region = user_input.get(CONF_REGION)
    if region not in price_regions():
        return "invalid_region"
    source = user_input.get(CONF_PRICE_SOURCE, DEFAULT_PRICE_SOURCE)
    if source == PRICE_SOURCE_STROMLIGNING and region not in STROMLIGNING_REGIONS:
        return "stromligning_region"
    if not REGIONS[region].get("energy_charts") and not user_input.get(
        CONF_ENTSOE_API_KEY
    ):
        return "entsoe_key_required"
    return None


def training_days_selector() -> SelectSelector:
    """Return the training-window picker, with string options.

    ``vol.In`` over ints renders as a radio list below six options, and the
    frontend's radio group compares its (string) value to the (int) option
    values, so the saved choice was never shown as selected.
    """
    return SelectSelector(
        SelectSelectorConfig(
            options=[str(days) for days in TRAINING_DAYS_OPTIONS],
            mode=SelectSelectorMode.LIST,
        )
    )


def normalize_training_days(user_input: dict[str, Any]) -> dict[str, Any]:
    """Store the picked training window as an int, as before the selector."""
    if CONF_TRAINING_DAYS in user_input:
        user_input[CONF_TRAINING_DAYS] = int(user_input[CONF_TRAINING_DAYS])
    return user_input


def retrain_interval_selector() -> SelectSelector:
    """Return the retrain-interval picker (see docs/retrain_schedule.md)."""
    return SelectSelector(
        SelectSelectorConfig(
            options=list(RETRAIN_INTERVALS),
            mode=SelectSelectorMode.LIST,
            translation_key=CONF_RETRAIN_INTERVAL,
        )
    )


def retrain_hour_selector() -> SelectSelector:
    """Return the retrain-hour picker: the local hours 0-23, as strings."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[str(hour) for hour in range(24)],
            mode=SelectSelectorMode.DROPDOWN,
        )
    )


def normalize_retrain_hour(user_input: dict[str, Any]) -> dict[str, Any]:
    """Store the picked retrain hour as an int."""
    if CONF_RETRAIN_HOUR in user_input:
        user_input[CONF_RETRAIN_HOUR] = int(user_input[CONF_RETRAIN_HOUR])
    return user_input


def external_forecast_selector() -> Any:
    """Return the picker of the sensors whose forecasts are recorded (#120)."""
    return selector({"entity": {"domain": "sensor", "multiple": True}})


# The optional weather, solar and fallback price sensors (#270). No entity is
# suggested for them: a default would be saved when the field is left or
# cleared (#239, #245)
OPTIONAL_SENSOR_KEYS = (
    CONF_FALLBACK_PRICE_SENSOR,
    CONF_WIND_SPEED_SENSOR,
    CONF_WIND_DIRECTION_SENSOR,
    CONF_SOLAR_POWER_SENSOR,
    CONF_SOLAR_FORECAST_SENSOR,
    CONF_TEMPERATURE_SENSOR,
)


class OpenSpotForecastConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Config flow for Open Spot Forecast."""

    VERSION = 1

    def __init__(self):
        """Initialize the config flow."""
        self._errors = {}
        self._data = {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step - basic settings."""
        self._errors = {}

        if user_input is not None:
            error = validate_price_source(user_input)
            if error:
                self._errors["base"] = error
            else:
                # Store data and move to step 2
                self._data.update(user_input)
                return await self.async_step_sensors()

        # Build the form for step 1: only regions with a price source
        regions_list = price_regions()
        currencies = sorted({str(r["currency"]) for r in REGIONS.values()})

        data_schema = vol.Schema(
            {
                vol.Required(CONF_REGION, default=DEFAULT_REGION): vol.In(regions_list),
                vol.Required(CONF_CURRENCY, default=DEFAULT_CURRENCY): vol.In(
                    currencies
                ),
                vol.Required(CONF_VAT, default=DEFAULT_VAT): vol.Coerce(float),
                vol.Required(CONF_PRECISION, default=DEFAULT_PRECISION): vol.Coerce(
                    int
                ),
                vol.Required(CONF_PRICE_TYPE, default=DEFAULT_PRICE_TYPE): vol.In(
                    list(PRICE_TYPES)
                ),
                vol.Required(
                    CONF_PRICE_SOURCE, default=DEFAULT_PRICE_SOURCE
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=list(PRICE_SOURCES),
                        mode=SelectSelectorMode.LIST,
                        translation_key=CONF_PRICE_SOURCE,
                    )
                ),
                vol.Optional(CONF_ENTSOE_API_KEY): TextSelector(
                    TextSelectorConfig(type=TextSelectorType.PASSWORD)
                ),
            }
        )

        return self.async_show_form(
            step_id="user",
            data_schema=data_schema,
            errors=self._errors,
        )

    async def async_step_sensors(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the second step - sensor configuration."""
        self._errors = {}

        if user_input is not None:
            # Merge with data from step 1
            self._data.update(normalize_training_days(user_input))

            # Create the entry
            return self.async_create_entry(
                title=f"Open Spot Forecast {self._data.get(CONF_REGION)}",
                data=self._data,
            )

        # Build the form for step 2 with entity selectors
        data_schema = vol.Schema(
            {
                vol.Optional(
                    CONF_CONSUMER_PRICE_SENSOR,
                    default=self._data.get(
                        CONF_CONSUMER_PRICE_SENSOR, DEFAULT_CONSUMER_PRICE_SENSOR
                    ),
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
                    default=self._data.get(
                        CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
                        DEFAULT_CONSUMER_PRICE_TOMORROW_SENSOR,
                    ),
                ): selector({"entity": {"domain": "binary_sensor"}}),
                vol.Optional(
                    CONF_SPOT_PRICE_SENSOR,
                    default=self._data.get(
                        CONF_SPOT_PRICE_SENSOR, DEFAULT_SPOT_PRICE_SENSOR
                    ),
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_SPOT_PRICE_TOMORROW_SENSOR,
                    default=self._data.get(
                        CONF_SPOT_PRICE_TOMORROW_SENSOR,
                        DEFAULT_SPOT_PRICE_TOMORROW_SENSOR,
                    ),
                ): selector({"entity": {"domain": "binary_sensor"}}),
                vol.Optional(
                    CONF_FALLBACK_PRICE_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_FALLBACK_PRICE_SENSOR)
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_WIND_SPEED_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_WIND_SPEED_SENSOR)
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                vol.Optional(
                    CONF_WIND_DIRECTION_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_WIND_DIRECTION_SENSOR)
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                vol.Optional(
                    CONF_SOLAR_POWER_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_SOLAR_POWER_SENSOR)
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_SOLAR_FORECAST_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_SOLAR_FORECAST_SENSOR)
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_TEMPERATURE_SENSOR,
                    description={
                        "suggested_value": self._data.get(CONF_TEMPERATURE_SENSOR)
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                # Other forecasts to record and score (#120); none by default
                vol.Optional(
                    CONF_EXTERNAL_FORECAST_SENSORS
                ): external_forecast_selector(),
                vol.Optional(
                    CONF_ENABLE_ML_PREDICTION,
                    default=self._data.get(CONF_ENABLE_ML_PREDICTION, True),
                ): bool,
                vol.Optional(
                    CONF_PREDICTION_HOURS,
                    default=self._data.get(
                        CONF_PREDICTION_HOURS, DEFAULT_PREDICTION_HOURS
                    ),
                ): vol.In(PREDICTION_HOURS_OPTIONS),
                vol.Optional(
                    CONF_TRAINING_DAYS,
                    default=str(
                        self._data.get(CONF_TRAINING_DAYS, DEFAULT_TRAINING_DAYS)
                    ),
                ): training_days_selector(),
            }
        )

        return self.async_show_form(
            step_id="sensors",
            data_schema=data_schema,
            errors=self._errors,
            description_placeholders={
                "stromligning_info": "Consumer prices excl. VAT, with tariffs (recommended)",
                "weather_info": "Improves ML prediction accuracy",
            },
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry):
        """Get the options flow."""
        return OpenSpotForecastOptionsFlow()


class OpenSpotForecastOptionsFlow(config_entries.OptionsFlow):
    """Options flow for Open Spot Forecast."""

    def __init__(self):
        """Initialize the options flow."""
        self._errors = {}

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle options step."""
        self._errors = {}

        if user_input is not None:
            # An emptied picker is left out of the input: store the empty
            # list, or the sensors configured before would come back
            if external_forecast_sensors(self.config_entry):
                user_input.setdefault(CONF_EXTERNAL_FORECAST_SENSORS, [])
            # The same for an optional sensor: store None, or the one saved
            # at setup would be read again (#239, #245)
            for key in OPTIONAL_SENSOR_KEYS:
                if configured_option(self.config_entry, key):
                    user_input.setdefault(key, None)
            return self.async_create_entry(
                title=self.config_entry.data.get(CONF_REGION, DEFAULT_REGION),
                data=normalize_retrain_hour(normalize_training_days(user_input)),
            )

        # Build the form with entity selectors
        data_schema = vol.Schema(
            {
                vol.Optional(
                    CONF_ENABLE_ML_PREDICTION,
                    default=self.config_entry.options.get(
                        CONF_ENABLE_ML_PREDICTION, True
                    ),
                ): bool,
                vol.Optional(
                    CONF_PREDICTION_HOURS,
                    default=self.config_entry.options.get(
                        CONF_PREDICTION_HOURS,
                        self.config_entry.data.get(
                            CONF_PREDICTION_HOURS, DEFAULT_PREDICTION_HOURS
                        ),
                    ),
                ): vol.In(PREDICTION_HOURS_OPTIONS),
                # Compact attributes fit up to 168 hours (#38)
                vol.Optional(
                    CONF_ATTRIBUTE_FORMAT,
                    default=self.config_entry.options.get(
                        CONF_ATTRIBUTE_FORMAT, DEFAULT_ATTRIBUTE_FORMAT
                    ),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=list(ATTRIBUTE_FORMATS),
                        mode=SelectSelectorMode.LIST,
                        translation_key=CONF_ATTRIBUTE_FORMAT,
                    )
                ),
                # Confirmed prices before the forecast (#40)
                vol.Optional(
                    CONF_INCLUDE_KNOWN_PRICES,
                    default=self.config_entry.options.get(
                        CONF_INCLUDE_KNOWN_PRICES, DEFAULT_INCLUDE_KNOWN_PRICES
                    ),
                ): bool,
                # Predbat's rate entities and their tariff fallback (#124)
                vol.Optional(
                    CONF_PREDBAT_SENSORS,
                    default=self.config_entry.options.get(
                        CONF_PREDBAT_SENSORS, DEFAULT_PREDBAT_SENSORS
                    ),
                ): bool,
                vol.Optional(
                    CONF_PREDBAT_TARIFF,
                    default=self.config_entry.options.get(
                        CONF_PREDBAT_TARIFF, DEFAULT_PREDBAT_TARIFF
                    ),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_TRAINING_DAYS,
                    default=str(
                        self.config_entry.options.get(
                            CONF_TRAINING_DAYS,
                            self.config_entry.data.get(
                                CONF_TRAINING_DAYS, DEFAULT_TRAINING_DAYS
                            ),
                        )
                    ),
                ): training_days_selector(),
                # When the price model is retrained; otherwise forecasts only
                # predict with the saved model (docs/retrain_schedule.md)
                vol.Optional(
                    CONF_RETRAIN_INTERVAL,
                    default=self.config_entry.options.get(
                        CONF_RETRAIN_INTERVAL, DEFAULT_RETRAIN_INTERVAL
                    ),
                ): retrain_interval_selector(),
                vol.Optional(
                    CONF_RETRAIN_HOUR,
                    default=str(
                        self.config_entry.options.get(
                            CONF_RETRAIN_HOUR, DEFAULT_RETRAIN_HOUR
                        )
                    ),
                ): retrain_hour_selector(),
                # Two-stage cross-border model (#29), for regions with neighbours
                **(
                    {
                        vol.Optional(
                            CONF_CROSS_BORDER,
                            default=self.config_entry.options.get(
                                CONF_CROSS_BORDER, DEFAULT_CROSS_BORDER
                            ),
                        ): bool
                    }
                    if self.config_entry.data.get(CONF_REGION) in NEIGHBOURS
                    else {}
                ),
                # Added after setup too: enables ENTSO-E's load forecast (#30)
                vol.Optional(
                    CONF_ENTSOE_API_KEY,
                    description={
                        "suggested_value": self.config_entry.options.get(
                            CONF_ENTSOE_API_KEY,
                            self.config_entry.data.get(CONF_ENTSOE_API_KEY),
                        )
                    },
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD)),
                vol.Optional(
                    CONF_CONSUMER_PRICE_SENSOR,
                    default=self.config_entry.options.get(
                        CONF_CONSUMER_PRICE_SENSOR,
                        self.config_entry.data.get(
                            CONF_CONSUMER_PRICE_SENSOR, DEFAULT_CONSUMER_PRICE_SENSOR
                        ),
                    ),
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
                    default=self.config_entry.options.get(
                        CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
                        self.config_entry.data.get(
                            CONF_CONSUMER_PRICE_TOMORROW_SENSOR,
                            DEFAULT_CONSUMER_PRICE_TOMORROW_SENSOR,
                        ),
                    ),
                ): selector({"entity": {"domain": "binary_sensor"}}),
                vol.Optional(
                    CONF_SPOT_PRICE_SENSOR,
                    default=self.config_entry.options.get(
                        CONF_SPOT_PRICE_SENSOR,
                        self.config_entry.data.get(
                            CONF_SPOT_PRICE_SENSOR, DEFAULT_SPOT_PRICE_SENSOR
                        ),
                    ),
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_SPOT_PRICE_TOMORROW_SENSOR,
                    default=self.config_entry.options.get(
                        CONF_SPOT_PRICE_TOMORROW_SENSOR,
                        self.config_entry.data.get(
                            CONF_SPOT_PRICE_TOMORROW_SENSOR,
                            DEFAULT_SPOT_PRICE_TOMORROW_SENSOR,
                        ),
                    ),
                ): selector({"entity": {"domain": "binary_sensor"}}),
                vol.Optional(
                    CONF_FALLBACK_PRICE_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_FALLBACK_PRICE_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_WIND_SPEED_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_WIND_SPEED_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                vol.Optional(
                    CONF_WIND_DIRECTION_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_WIND_DIRECTION_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                vol.Optional(
                    CONF_SOLAR_POWER_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_SOLAR_POWER_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_SOLAR_FORECAST_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_SOLAR_FORECAST_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": "sensor"}}),
                vol.Optional(
                    CONF_TEMPERATURE_SENSOR,
                    description={
                        "suggested_value": configured_option(
                            self.config_entry, CONF_TEMPERATURE_SENSOR
                        )
                    },
                ): selector({"entity": {"domain": ["sensor", "weather"]}}),
                # Other forecasts to record and score (#120)
                vol.Optional(
                    CONF_EXTERNAL_FORECAST_SENSORS,
                    description={
                        "suggested_value": list(
                            external_forecast_sensors(self.config_entry)
                        )
                    },
                ): external_forecast_selector(),
                vol.Optional(
                    CONF_VAT,
                    default=self.config_entry.options.get(
                        CONF_VAT, self.config_entry.data.get(CONF_VAT, DEFAULT_VAT)
                    ),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_PRECISION,
                    default=self.config_entry.options.get(
                        CONF_PRECISION,
                        self.config_entry.data.get(CONF_PRECISION, DEFAULT_PRECISION),
                    ),
                ): vol.Coerce(int),
                # Price output (#39): total = (spot + surcharge) × (1 + VAT)
                vol.Optional(
                    CONF_SURCHARGE,
                    default=self.config_entry.options.get(
                        CONF_SURCHARGE, DEFAULT_SURCHARGE
                    ),
                ): vol.Coerce(float),
                vol.Optional(
                    CONF_HOURLY_AVERAGE,
                    default=self.config_entry.options.get(
                        CONF_HOURLY_AVERAGE, DEFAULT_HOURLY_AVERAGE
                    ),
                ): bool,
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=data_schema,
            errors=self._errors,
        )
