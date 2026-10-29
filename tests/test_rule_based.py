import numpy as np

from agents.rule_based import select_battery_mode
from agents.rule_based_disc import RuleBasedDiscrete
from agents.rule_based_cont import RuleBasedContinuous

from energy_env.constants import (
    MODE_CHARGE,
    MODE_DISCHARGE,
    MODE_IDLE,
    ACTION_CHARGE,
    ACTION_DISCHARGE,
    ACTION_IDLE,
)


def test_rule_based_modes():
    assert select_battery_mode(
        1.0, 2.0, 0.20, 0.5, 0.10, 0.30
    ) == MODE_CHARGE

    assert select_battery_mode(
        2.0, 0.5, 0.40, 0.5, 0.10, 0.30
    ) == MODE_DISCHARGE

    assert select_battery_mode(
        1.0, 0.5, 0.20, 0.5, 0.10, 0.30
    ) == MODE_IDLE


def test_discrete_actions():
    agent = RuleBasedDiscrete(
        low_price=0.10,
        high_price=0.30,
    )

    assert agent.predict(1.0, 2.0, 0.20, 0.5) == ACTION_CHARGE
    assert agent.predict(2.0, 0.5, 0.40, 0.5) == ACTION_DISCHARGE
    assert agent.predict(1.0, 0.5, 0.20, 0.5) == ACTION_IDLE


def test_continuous_actions():
    agent = RuleBasedContinuous(
        low_price=0.10,
        high_price=0.30,
        max_power_kw=2.5,
    )

    action = agent.predict(1.0, 2.0, 0.20, 0.5)
    np.testing.assert_allclose(action, [0.4])

    action = agent.predict(2.0, 0.5, 0.40, 0.5)
    np.testing.assert_allclose(action, [-0.6])

    action = agent.predict(1.0, 0.5, 0.20, 0.5)
    np.testing.assert_allclose(action, [0.0])