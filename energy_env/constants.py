# dataset paths
DEFAULT_DATA_PATH = "data/gb_household.csv"

# config paths
SHARED_PATH = "configs/shared.json"
DQN_PATH = "configs/algorithms/dqn.json"
DDQN_PATH = "configs/algorithms/ddqn.json"
BASELINES_PATH = "configs/algorithms/baselines.json"
PPO_PATH = "configs/algorithms/ppo.json"
SAC_PATH = "configs/algorithms/sac.json" 

# observation features
TIMESTAMP = "timestamp"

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

RULE_BASED_DISCRETE = "rule_based_discrete"
RULE_BASED_CONTINUOUS = "rule_based_continuous"
IDLE = "idle"
RANDOM = "random"

ACTION_MODES = (DISCRETE, CONTINUOUS)

# battery modes
MODE_CHARGE = "charge"
MODE_IDLE = "idle"
MODE_DISCHARGE = "discharge"

# discrete battery actions
ACTION_CHARGE = 0
ACTION_IDLE = 1
ACTION_DISCHARGE = 2

# map battery modes to discrete actions
MODE_TO_ACTION = {
    MODE_CHARGE: ACTION_CHARGE,
    MODE_IDLE: ACTION_IDLE,
    MODE_DISCHARGE: ACTION_DISCHARGE,
}

TRAIN = "train"
VAL = "val"
TEST = "test"

DATA_SPLITS = (TRAIN, VAL, TEST)

# algorithm names
BASELINES = "baselines"
DQN = "dqn"
DDQN = "ddqn"
PPO = "ppo"
SAC = "sac"

ALGORITHMS = (BASELINES, DQN, DDQN, PPO, SAC)

