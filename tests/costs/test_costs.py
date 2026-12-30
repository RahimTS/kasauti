from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from kasauti.config import Settings, load_toml
from kasauti.costs import CostConfig, Side, Trade, costs_for_trades, trade_costs

CONFIG = load_toml(Settings().config_dir / "costs.toml", CostConfig)
TODAY = date(2026, 12, 30)


def make_trade(
    side: Side,
    *,
    day: date = TODAY,
    security_id: str = "INE002A01018",
    quantity: int = 2,
    price: str = "1000",
) -> Trade:
    return Trade(day, security_id, side, quantity, Decimal(price))


def config_data() -> dict:
    data = CONFIG.model_dump()
    return data | {"rates": list(data["rates"])}


def test_spec_reference_buy():
    costs = trade_costs(make_trade(Side.BUY), CONFIG)
    assert costs.charges == Decimal("2.374812")
    assert costs.dp_charge == 0


def test_spec_reference_sell():
    costs = trade_costs(make_trade(Side.SELL), CONFIG)
    assert costs.charges == Decimal("17.414812")
    assert costs.stamp_duty == 0


def test_buy_components():
    costs = trade_costs(make_trade(Side.BUY), CONFIG)
    assert costs.brokerage == 0
    assert costs.stt == Decimal(2)
    assert costs.exchange == Decimal("0.0614")
    assert costs.sebi == Decimal("0.002")
    assert costs.stamp_duty == Decimal("0.3")
    assert costs.gst == Decimal("0.011412")


def test_slippage_is_separate_from_charges():
    costs = trade_costs(make_trade(Side.BUY), CONFIG)
    assert costs.slippage == Decimal(2)
    assert costs.total == costs.charges + Decimal(2)


def test_gst_applies_to_brokerage():
    data = config_data()
    data["rates"][-1]["brokerage_pct"] = Decimal("0.5")
    costs = trade_costs(make_trade(Side.BUY), CostConfig.model_validate(data))
    assert costs.brokerage == Decimal(10)
    assert costs.gst == Decimal("1.811412")


def test_one_dp_charge_per_stock_per_day():
    trades = [
        make_trade(Side.SELL),
        make_trade(Side.SELL),
        make_trade(Side.SELL, security_id="INE009A01021"),
        make_trade(Side.SELL, day=date(2026, 12, 31)),
    ]
    dp = [costs.dp_charge for costs in costs_for_trades(trades, CONFIG)]
    assert dp == [Decimal("15.34"), 0, Decimal("15.34"), Decimal("15.34")]


@pytest.mark.parametrize("sides", [(Side.BUY, Side.SELL), (Side.SELL, Side.BUY)])
def test_same_day_buy_and_sell_is_refused(sides: tuple[Side, Side]):
    with pytest.raises(ValueError, match="only delivery"):
        costs_for_trades([make_trade(side) for side in sides], CONFIG)


@pytest.mark.parametrize(
    ("day", "exchange_pct", "sebi_per_crore"),
    [
        (date(2020, 7, 1), "0.00325", 5),
        (date(2020, 12, 31), "0.00325", 5),
        (date(2021, 1, 1), "0.00345", 5),
        (date(2021, 3, 31), "0.00345", 5),
        (date(2021, 4, 1), "0.00345", 10),
        (date(2023, 3, 31), "0.00345", 10),
        (date(2023, 4, 1), "0.00335", 10),
        (date(2024, 4, 1), "0.00332", 10),
        (date(2024, 9, 30), "0.00332", 10),
        (date(2024, 10, 1), "0.00307", 10),
        (date(2026, 3, 1), "0.00307", 10),
    ],
)
def test_rates_switch_on_their_effective_date(
    day: date, exchange_pct: str, sebi_per_crore: int
):
    rates = CONFIG.rates_on(day)
    assert rates.exchange_pct == Decimal(exchange_pct)
    assert rates.sebi_per_crore == sebi_per_crore


def test_dates_before_the_first_rates_are_refused():
    with pytest.raises(LookupError, match="2011-12-31"):
        trade_costs(make_trade(Side.BUY, day=date(2011, 12, 31)), CONFIG)


def test_current_rates_are_fully_confirmed():
    assert CONFIG.rates_on(TODAY).unconfirmed == ()


def test_config_rejects_unordered_dates():
    data = config_data()
    data["rates"] = data["rates"][::-1]
    with pytest.raises(ValidationError, match="date order"):
        CostConfig.model_validate(data)


@pytest.mark.parametrize(
    "change",
    [{"stt_pct": Decimal("-0.1")}, {"stt": 1}, {"unconfirmed": ("typo",)}],
)
def test_config_rejects_bad_rates(change: dict):
    data = config_data()
    data["rates"][0] |= change
    with pytest.raises(ValidationError):
        CostConfig.model_validate(data)


@pytest.mark.parametrize("price", ["0", "-1", "NaN", "Infinity"])
def test_trade_rejects_bad_prices(price: str):
    with pytest.raises(ValueError, match="price"):
        make_trade(Side.BUY, price=price)


def test_trade_rejects_float_price():
    with pytest.raises(TypeError, match="Decimal"):
        Trade(TODAY, "X", Side.BUY, 1, 100.0)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("quantity", [0, -1])
def test_trade_rejects_bad_quantity(quantity: int):
    with pytest.raises(ValueError, match="quantity"):
        make_trade(Side.BUY, quantity=quantity)


prices = st.decimals("0.01", "200000", places=2)
quantities = st.integers(1, 100_000)
days = st.dates(CONFIG.rates[0].effective_from, date(2030, 12, 31))


@given(st.sampled_from(Side), days, quantities, prices)
def test_no_cost_is_negative(side: Side, day: date, quantity: int, price: Decimal):
    costs = trade_costs(Trade(day, "X", side, quantity, price), CONFIG)
    parts = [getattr(costs, name) for name in costs.__slots__]
    assert all(part >= 0 for part in parts)
    assert costs.total == sum(parts)


@given(days, prices, quantities, quantities)
def test_splitting_a_sale_does_not_change_its_cost(
    day: date, price: Decimal, first: int, second: int
):
    whole = [Trade(day, "X", Side.SELL, first + second, price)]
    parts = [
        Trade(day, "X", Side.SELL, quantity, price) for quantity in (first, second)
    ]
    assert sum(c.total for c in costs_for_trades(whole, CONFIG)) == sum(
        c.total for c in costs_for_trades(parts, CONFIG)
    )


@pytest.mark.parametrize(
    ("day", "stt", "tax_pct", "sebi"),
    [
        (date(2012, 3, 30), "0.125", "10.3", 20),
        (date(2012, 6, 29), "0.125", "12.36", 20),
        (date(2012, 7, 2), "0.1", "12.36", 20),
        (date(2015, 11, 16), "0.1", "14.5", 20),
        (date(2017, 6, 30), "0.1", "15", 15),
        (date(2017, 7, 3), "0.1", "18", 15),
        (date(2020, 6, 30), "0.1", "18", 5),
    ],
)
def test_older_rates(day: date, stt: str, tax_pct: str, sebi: int):
    rates = CONFIG.rates_on(day)
    assert (rates.stt_pct, rates.gst_pct) == (Decimal(stt), Decimal(tax_pct))
    assert rates.sebi_per_crore == sebi


def test_stamp_duty_was_paid_on_both_sides_before_july_2020():
    def duty(day: date) -> list[Decimal]:
        trades = [make_trade(side, day=day) for side in (Side.BUY, Side.SELL)]
        value = trades[0].value
        return [trade_costs(t, CONFIG).stamp_duty / value * 100 for t in trades]

    assert duty(date(2020, 6, 30)) == [Decimal("0.01"), Decimal("0.01")]
    assert duty(date(2020, 7, 1)) == [Decimal("0.015"), 0]
