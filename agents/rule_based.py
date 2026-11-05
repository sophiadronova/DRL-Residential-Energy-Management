from energy_env.constants import (
    MODE_CHARGE,
    MODE_IDLE,
    MODE_DISCHARGE,
)

def select_battery_mode(
    load,
    renewable,
    price,
    soc,
    low_price,
    high_price,
    min_soc=0.10,
    max_soc=0.95,
    min_surplus_kw=0.5,
):
    # # charge when renewable generation exceeds demand
    # if renewable > load and soc < max_soc:
    #     return MODE_CHARGE

    # charge from renewable surplus when surplus sufficiently large
    if (
        renewable - load >= min_surplus_kw
        and soc < max_soc
    ):
        return MODE_CHARGE

    # charge from the grid when electricity is cheap
    if price <= low_price and soc < max_soc:
        return MODE_CHARGE

    # discharge when electricity is expensive
    if price >= high_price and soc > min_soc:
        return MODE_DISCHARGE

    return MODE_IDLE
