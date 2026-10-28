# observation features
LOAD = "load"
PRICE_CURRENT = "price_current"

SOLAR = "solar"
WIND = "wind"

LOAD_FORECAST = "load_forecast"
PRICE_DAY_AHEAD = "price_day_ahead"

RENEWABLE = "renewable"
VALID_RENEWABLE_SOURCES = {SOLAR, WIND}
VALID_OPTIONAL_OBS = {LOAD_FORECAST, PRICE_DAY_AHEAD}

SOC = "soc"

HOUR_SIN = "hour_sin"
HOUR_COS = "hour_cos"
MONTH_SIN = "month_sin"
MONTH_COS = "month_cos"

BATTERY = "battery"
RENEWABLE_SOURCES = "renewable_sources"
OPTIONAL_OBS = "optional_obs"

# mapping to dataset columns
COLUMN_MAP = {
    LOAD: "load_kw",
    LOAD_FORECAST: "load_forecast_kw",
    SOLAR: "solar_generation_kw",
    WIND: "wind_generation_kw",
    PRICE_CURRENT: "price_current_per_kwh",
    PRICE_DAY_AHEAD: "price_day_ahead_per_kwh",
}

# action states
DISCRETE = "discrete"
CONTINUOUS = "continuous"

ACTION_MODES = (DISCRETE, CONTINUOUS)