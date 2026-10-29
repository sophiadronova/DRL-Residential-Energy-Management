
import numpy as np

from agents.rule_based import select_battery_mode
from energy_env.constants import (
    MODE_CHARGE,
    MODE_DISCHARGE,
)

class RuleBasedContinuous:
    def __init__(
        self,
        low_price,
        high_price,
        max_power_kw=2.5,
        min_soc=0.10,
        max_soc=0.95,
        min_surplus_kw=0.5,
    ):
        self.low_price = low_price
        self.high_price = high_price
        self.max_power_kw = max_power_kw
        self.min_soc = min_soc
        self.max_soc = max_soc
        self.min_surplus_kw = min_surplus_kw

    def predict(self, load, renewable, price, soc):
        mode = select_battery_mode(
            load=load,
            renewable=renewable,
            price=price,
            soc=soc,
            low_price=self.low_price,
            high_price=self.high_price,
            min_soc=self.min_soc,
            max_soc=self.max_soc,
            min_surplus_kw=self.min_surplus_kw,
        )

        if mode == MODE_CHARGE:
            if renewable > load:
                power = min(
                    renewable - load,
                    self.max_power_kw,
                )
            else:
                power = self.max_power_kw

        elif mode == MODE_DISCHARGE:
            power = -min(
                max(load - renewable, 0.0),
                self.max_power_kw,
            )

        else:
            power = 0.0

        action = power / self.max_power_kw

        return np.array(
            [np.clip(action, -1.0, 1.0)],
            dtype=np.float32,
        )
