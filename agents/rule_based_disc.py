from agents.rule_based import select_battery_mode
from energy_env.constants import MODE_TO_ACTION


class RuleBasedDiscrete:
    def __init__(self, low_price, high_price):
        self.low_price = low_price
        self.high_price = high_price

    def predict(self, load, renewable, price, soc):
        mode = select_battery_mode(
            load=load,
            renewable=renewable,
            price=price,
            soc=soc,
            low_price=self.low_price,
            high_price=self.high_price,
        )

        return MODE_TO_ACTION[mode]
