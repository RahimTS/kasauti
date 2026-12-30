from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from kasauti.config import Settings, load_toml
from kasauti.costs import Side
from kasauti.risk import (
    DrawdownGuard,
    MiddleStep,
    Order,
    RiskConfig,
    StepChange,
    orders_for,
    orders_to_rescale,
)

CONFIG = load_toml(Settings().config_dir / "risk.toml", RiskConfig)
D = Decimal
BUY, SELL = Side.BUY, Side.SELL


def day(number: int) -> date:
    return date(2021, 1, 31) + timedelta(days=number)


def exposures(*values: str) -> list[Decimal]:
    guard = DrawdownGuard(CONFIG)
    return [guard.update(day(n), D(value)) for n, value in enumerate(values)]


def test_exposure_is_halved_at_15_and_restored_below_10():
    values = ("100", "85.01", "85", "90", "90.01", "85.01")
    assert exposures(*values) == [1, 1, D("0.5"), D("0.5"), 1, 1]


def test_drawdown_is_measured_from_the_highest_value():
    assert exposures("100", "200", "171", "170") == [1, 1, 1, D("0.5")]


def test_a_stop_is_final():
    assert exposures("100", "70.01", "70", "150") == [1, D("0.5"), 0, 0]


def test_a_restart_measures_falls_from_the_next_value():
    guard = DrawdownGuard(CONFIG)
    for n, value in enumerate((100, 60)):
        guard.update(day(n), D(value))
    guard.restart()
    assert guard.update(day(2), D(60)) == 1
    assert not guard.stopped
    assert guard.update(day(3), D(50)) == D("0.5")


def test_a_sudden_fall_goes_straight_to_the_stop():
    assert exposures("100", "50") == [1, 0]


def test_limits_must_be_in_order():
    settings = CONFIG.model_dump() | {"stop_at_drawdown_pct": D(12)}
    with pytest.raises(ValidationError, match="must rise"):
        RiskConfig.model_validate(settings)


def guard_with(step: MiddleStep, *changes: tuple[date, MiddleStep]) -> DrawdownGuard:
    later = tuple(StepChange(effective_from=d, step=s) for d, s in changes)
    update = {"middle_step": step, "middle_step_changes": later}
    return DrawdownGuard(CONFIG.model_copy(update=update))


HALF = D("0.5")


def test_without_a_middle_step_only_the_stop_acts():
    guard = guard_with(MiddleStep.NONE)
    values = (100, 85, 71, 70, 100)
    assert [guard.update(day(n), D(v)) for n, v in enumerate(values)] == [1, 1, 1, 0, 0]


def test_a_timed_cut_ends_after_three_months_whatever_the_value():
    guard = guard_with(MiddleStep.TIMED)
    guard.update(day(0), D(100))
    assert guard.update(date(2021, 2, 1), D(85)) == HALF
    assert guard.update(date(2021, 3, 1), D(100)) == HALF
    assert guard.update(date(2021, 4, 30), D(80)) == HALF
    assert guard.update(date(2021, 5, 1), D(80)) == 1


def test_a_market_cut_waits_for_the_market():
    guard = guard_with(MiddleStep.MARKET)
    assert not guard.waits_for_market(day(0))
    guard.update(day(0), D(100))
    # Good news on the day of the cut does not cancel it.
    assert guard.update(day(1), D(85), market_recovered=True) == HALF
    assert guard.waits_for_market(day(2))
    assert guard.update(day(2), D(99)) == HALF
    assert guard.update(day(3), D(80), market_recovered=True) == 1
    assert not guard.waits_for_market(day(4))


def test_after_a_cut_the_next_is_measured_from_there_but_not_the_stop():
    guard = guard_with(MiddleStep.MARKET)
    guard.update(day(0), D(100))
    guard.update(day(1), D(84))
    assert guard.update(day(2), D(84), market_recovered=True) == 1
    assert guard.update(day(3), D(90)) == 1  # A new high for the middle step
    assert guard.update(day(4), D(77)) == 1  # 14.4% below 90, 23% below 100
    assert guard.update(day(5), D("76.5")) == HALF
    assert guard.drawdown == D("0.235")
    assert guard.update(day(6), D(70)) == 0
    assert guard.stopped
    assert not guard.waits_for_market(day(7))


def test_a_restart_forgets_an_earlier_cut():
    guard = guard_with(MiddleStep.TIMED)
    for n, value in enumerate((100, 85, 60)):
        guard.update(day(n), D(value))
    guard.restart()
    assert [guard.update(day(n), D(v)) for n, v in ((9, 60), (10, 52), (11, 51))] == [
        1,
        1,
        HALF,
    ]


def test_the_middle_step_can_change_on_a_date():
    guard = guard_with(MiddleStep.TIMED, (day(3), MiddleStep.NONE))
    values = (100, 85, 85, 85, 75)
    assert [guard.update(day(n), D(v)) for n, v in enumerate(values)] == [
        1,
        HALF,
        HALF,
        1,
        1,
    ]


def test_step_changes_must_be_in_order():
    change = {"effective_from": day(1), "step": "none"}
    settings = CONFIG.model_dump() | {"middle_step_changes": [change, change]}
    with pytest.raises(ValidationError, match="date order"):
        RiskConfig.model_validate(settings)


PRICES = {"A": D(100), "B": D(300), "C": D(50)}


def test_orders_move_holdings_to_the_weights():
    orders = orders_for({"B": 0.5, "A": 0.3}, {"A": 5, "C": 7}, PRICES, D(1000), D(1))
    # B: 500 / 300 is 1. A: 300 / 100 is 3. C is not wanted.
    assert orders == [Order("A", SELL, 2), Order("C", SELL, 7), Order("B", BUY, 1)]


def test_buys_keep_the_order_of_the_weights():
    orders = orders_for({"C": 0.2, "A": 0.5}, {}, PRICES, D(1000), D(1))
    assert [order.security_id for order in orders] == ["C", "A"]


def test_exposure_scales_every_order():
    orders = orders_for({"A": 1.0}, {}, PRICES, D(1000), D("0.5"))
    assert orders == [Order("A", BUY, 5)]


def test_selling_everything_needs_no_prices():
    assert orders_for({}, {"A": 5}, {}, D(1000), D(0)) == [Order("A", SELL, 5)]


@pytest.mark.parametrize("weights", [{"A": -0.1}, {"A": 0.6, "B": 0.5}, {"A": 1e400}])
def test_short_positions_and_leverage_are_refused(weights: dict):
    with pytest.raises(ValueError, match="weight"):
        orders_for(weights, {}, PRICES, D(1000), D(1))


def test_a_cut_only_sells():
    holdings = {"A": 5, "B": 0}
    orders = orders_to_rescale(
        {"A": 0.2, "B": 0.8}, holdings, PRICES, D(1000), D("0.5"), reduce=True
    )
    # B would need one more share, but this is not the time to buy.
    assert orders == [Order("A", SELL, 4)]


def test_a_return_adds_only_to_what_is_held():
    orders = orders_to_rescale(
        {"A": 0.5, "B": 0.5}, {"A": 2, "C": 3}, PRICES, D(1000), D(1), reduce=False
    )
    # B is not held any more. C should already be gone.
    assert orders == [Order("C", SELL, 3), Order("A", BUY, 3)]


@given(
    st.dictionaries(st.sampled_from("ABC"), st.floats(0, 1 / 3)),
    st.dictionaries(st.sampled_from("ABC"), st.integers(1, 50)),
    st.integers(100, 100_000),
)
def test_orders_always_reach_the_target(weights, holdings, value):
    result = dict(holdings)
    for order in orders_for(weights, holdings, PRICES, D(value), D(1)):
        change = order.quantity if order.side is BUY else -order.quantity
        result[order.security_id] = result.get(order.security_id, 0) + change
    for name, held in result.items():
        target = D(str(weights.get(name, 0))) * value / PRICES[name]
        assert 0 <= target - held < 1
