"""The momentum strategy: its scores, its calendar, and what it can see."""

import random
from dataclasses import replace
from datetime import date
from decimal import Decimal
from math import log
from statistics import fmean, stdev

import polars as pl
import pytest
from test_engine import FREE, action, day, market, run

from kasauti.backtest import Setup
from kasauti.config import Settings, load_toml
from kasauti.market_data import IndexHistory, MarketData
from kasauti.market_data.adjust import add_total_return
from kasauti.market_data.indices import INDEX_SCHEMA
from kasauti.market_data.models import ActionKind
from kasauti.risk import MiddleStep
from kasauti.strategy import MarketView, Momentum, Portfolio, StrategyConfig
from kasauti.strategy.base import MarketHistory
from kasauti.strategy.momentum import momentum_scores

D = Decimal
SETUP = Setup(
    FREE.backtest,
    FREE.risk,
    FREE.costs,
    FREE.tax,
    FREE.universe.model_copy(update={"history_days": 45, "turnover_days": 10}),
)
BASE = Momentum(
    rebalance_months=1,
    holdings=2,
    trend_filter=False,
    universe_size=200,
    lookback_months=(2, 1),
    trend_days=5,
)
START = 50  # Friday 9 July 2021
AUGUST, SEPTEMBER, OCTOBER = 65, 87, 109  # The last market day before each month


def wander(seed: int, days: int, drift: float = 0.0) -> list[float]:
    chance, price, prices = random.Random(seed), 100.0, []
    for _ in range(days):
        price *= 1 + drift + chance.uniform(-0.01, 0.01)
        prices.append(round(price, 2))
    return prices


def with_index(data: MarketData, levels: list[float]) -> MarketData:
    rows = [(day(n), level) for n, level in enumerate(levels, 1)]
    frame = pl.DataFrame(rows, schema=INDEX_SCHEMA, orient="row")
    return data.with_index(IndexHistory("INDEX", frame, "v1"))


def three(days: int = 120) -> dict[str, list[float]]:
    """A rises most, then B, and C falls."""
    drifts = {"A": 0.004, "B": 0.002, "C": -0.002}
    return {n: wander(ord(n), days, drift) for n, drift in drifts.items()}


def recorded(strategy, data, *, last=120, first=START, setup=SETUP, cash="100000"):
    """What the strategy asked for, by day, with the days it did nothing left out."""
    asked = {}

    def wrapper(view: MarketView):
        weights = strategy(view)
        if weights is not None:
            asked[view.day] = weights
        return weights

    result = run(data, wrapper, setup=setup, cash=cash, first=first, last=last)
    return asked, result


# Total return


def test_a_dividend_is_reinvested_on_its_ex_date():
    events = {"A": [action(3, ActionKind.DIVIDEND, "Dividend - Rs 10 Per Share")]}
    prices = add_total_return(market(events, A=[100, 100, 90, 99]).prices, events)
    assert prices["total_return"].to_list() == pytest.approx([100, 100, 100, 110])


def test_a_dividend_and_split_on_one_day_use_the_old_shares():
    events = {
        "A": [
            action(3, ActionKind.DIVIDEND, "Dividend - Rs 10 Per Share"),
            action(3, ActionKind.SPLIT, new_shares=2, old_shares=1),
        ]
    }
    prices = add_total_return(market(events, A=[100, 100, 45, 45]).prices, events)
    growth = prices["total_return"] / prices["total_return"][0]
    assert growth.to_list() == pytest.approx([1, 1, 1, 1])


def test_dividends_before_a_later_split_keep_their_size():
    events = {
        "A": [
            action(2, ActionKind.DIVIDEND, "Dividend - Rs 20 Per Share"),
            action(3, ActionKind.SPLIT, new_shares=10, old_shares=1),
        ]
    }
    prices = add_total_return(market(events, A=[100, 80, 8]).prices, events)
    growth = prices["total_return"] / prices["total_return"][0]
    assert growth.to_list() == pytest.approx([1, 1, 1])


def test_one_stocks_dividend_leaves_others_alone():
    events = {"A": [action(2, ActionKind.DIVIDEND, "Dividend - Rs 10 Per Share")]}
    prices = add_total_return(market(events, A=[100, 90], B=[50, 51]).prices, events)
    assert prices.filter(security_id="B")["total_return"].to_list() == [50, 51]


def test_a_dividend_waits_for_the_next_trade_and_unclear_ones_are_left_out():
    events = {
        "A": [
            action(2, ActionKind.DIVIDEND, "Dividend - Rs 5 Per Share"),
            action(3, ActionKind.DIVIDEND, "Special Dividend - Rs 5 Per Share"),
            action(4, ActionKind.DIVIDEND, "Dividend"),
        ]
    }
    prices = add_total_return(market(events, A=[100, None, 90, 90]).prices, events)
    assert prices["total_return"].to_list() == pytest.approx([100, 100, 100])


# Scores


def by_hand(prices: dict[str, list[float]], today: int, months: list[date]):
    """The same scores in plain Python. months holds each lookback's start day."""
    days = [day(n) for n in range(1, today + 1)]
    ratios = {}
    for name, series in prices.items():
        moves = [
            log(series[n] / series[n - 1])
            for n in range(1, today)
            if days[n] > min(months)
        ]
        before = [max(n for n in range(today) if days[n] <= start) for start in months]
        ratios[name] = [
            (series[today - 1] / series[n] - 1) / stdev(moves) for n in before
        ]
    columns = list(zip(*ratios.values(), strict=True))
    return {
        name: fmean(
            (value - fmean(column)) / stdev(column)
            for value, column in zip(row, columns, strict=True)
        )
        for name, row in ratios.items()
    }


def test_scores_match_a_separate_calculation():
    series = {n: wander(i, 100, i / 5000) for i, n in enumerate("ABCDEFGH")}
    history = MarketHistory.build(market(**series).prices, market(A=[1]).false_returns)
    today = 97  # Tuesday 14 September 2021
    prices = MarketView(history, day(today), SETUP.universe).prices(97)
    scores = momentum_scores(prices, day(today), (3, 1))
    expected = by_hand(series, today, [date(2021, 6, 14), date(2021, 8, 14)])
    assert dict(scores.iter_rows()) == pytest.approx(expected)
    assert scores["score"].to_list() == sorted(scores["score"], reverse=True)


def test_a_steadier_rise_scores_higher():
    calm = [100 * 1.002**n * (1 + 0.001 * (n % 2)) for n in range(100)]
    rough = [100 * 1.002**n * (1 + 0.03 * (n % 2)) for n in range(100)]
    history = MarketHistory.build(
        market(CALM=calm, ROUGH=rough).prices, market(A=[1]).false_returns
    )
    prices = MarketView(history, day(99), SETUP.universe).prices(99)
    assert momentum_scores(prices, day(99), (2, 1))["security_id"][0] == "CALM"


def test_leaves_out_stocks_without_enough_history_or_movement():
    series: dict = {"A": wander(1, 100), "B": wander(2, 100), "FLAT": [100.0] * 100}
    series["NEW"] = [None] * 60 + wander(3, 40)
    history = MarketHistory.build(market(**series).prices, market(A=[1]).false_returns)
    prices = MarketView(history, day(100), SETUP.universe).prices(100)
    scores = momentum_scores(prices, day(100), (3, 1))
    assert set(scores["security_id"]) == {"A", "B"}


def test_equal_scores_are_settled_by_id():
    series = {name: wander(1, 100) for name in "CAB"}
    history = MarketHistory.build(market(**series).prices, market(A=[1]).false_returns)
    prices = MarketView(history, day(100), SETUP.universe).prices(100)
    scores = momentum_scores(prices, day(100), (2, 1))
    assert scores.rows() == [("A", 0), ("B", 0), ("C", 0)]


# When it trades


def test_buys_at_the_start_then_on_the_first_day_of_each_month():
    asked, result = recorded(BASE, market(**three()))
    assert list(asked) == [
        day(n) for n in (START, AUGUST + 1, SEPTEMBER + 1, OCTOBER + 1)
    ]
    assert [d.month for d in asked] == [7, 8, 9, 10]
    assert all(set(w) == {"A", "B"} for w in asked.values())
    assert result.fills[0].day == day(START + 1)


@pytest.mark.parametrize(("months", "expected"), [(3, [7, 10]), (6, [7])])
def test_less_frequent_rebalances(months, expected):
    asked, _ = recorded(replace(BASE, rebalance_months=months), market(**three()))
    assert [d.month for d in asked] == expected


def test_the_trend_filter_leaves_and_returns_between_rebalances():
    levels = [100.0] * 120
    levels[SEPTEMBER] = 90  # The first day of September
    strategy = replace(BASE, rebalance_months=6, trend_filter=True)
    asked, result = recorded(strategy, with_index(market(**three()), levels))
    assert {d.month: set(w) for d, w in asked.items()} == {
        7: {"A", "B"},
        9: set(),
        10: {"A", "B"},
    }
    held = dict(result.daily.select("date", "holdings").iter_rows())
    assert held[day(SEPTEMBER + 2)] == 0
    assert held[day(OCTOBER + 2)] == 2


def test_the_trend_filter_uses_its_own_number_of_days():
    levels = [100.0] * 60
    levels[START - 5] = 130  # Four days before the start, still in the average
    data = with_index(market(**three(60)), levels)
    strategy = replace(BASE, trend_filter=True)
    assert recorded(strategy, data, last=52)[0] == {day(START): {}}
    asked, _ = recorded(replace(strategy, trend_days=4), data, last=52)
    assert set(asked[day(START)]) == {"A", "B"}


def test_the_trend_filter_needs_the_index():
    strategy = replace(BASE, trend_filter=True)
    with pytest.raises(ValueError, match="no level"):
        recorded(strategy, market(**three()))


def test_buys_again_on_the_day_a_stop_ends():
    series = three(250)
    for name, prices in series.items():
        series[name] = [p * (0.5 if n > 70 else 1) for n, p in enumerate(prices)]
    strategy = replace(BASE, rebalance_months=6)
    asked, result = recorded(strategy, market(**series), last=250)
    assert result.stopped_on == (day(72),)
    [restarted] = result.restarted_on
    assert restarted in asked
    assert restarted.day > 5  # Not only because a month began


# What it buys


def test_takes_the_next_stock_when_a_share_costs_more_than_its_slot():
    series = three()
    series["A"] = [p * 100 for p in series["A"]]  # Over 10,000 a share
    asked, _ = recorded(BASE, market(**series), cash="20000", last=55)
    assert asked == {day(START): {"B": 0.5, "C": 0.5}}
    asked, _ = recorded(BASE, market(**series), cash="40000", last=55)
    assert asked == {day(START): {"A": 0.5, "B": 0.5}}


def test_uses_the_real_price_not_the_one_adjusted_for_a_later_split():
    series = three()
    series["A"] = [p * (100 if n < 55 else 1) for n, p in enumerate(series["A"])]
    events = {"A": [action(56, ActionKind.SPLIT, new_shares=100, old_shares=1)]}
    asked, _ = recorded(BASE, market(events, **series), cash="20000", last=55)
    assert set(asked[day(START)]) == {"B", "C"}


def test_leaves_cash_when_too_few_stocks_fit():
    asked, _ = recorded(replace(BASE, holdings=5), market(**three()), last=55)
    assert asked == {day(START): {"A": 0.2, "B": 0.2, "C": 0.2}}


def test_ranks_only_the_most_traded():
    series: dict = three()
    series["A"] = [
        {"open": p, "close": p, "turnover": 2e7} for p in series["A"]
    ]  # The least traded
    asked, _ = recorded(replace(BASE, universe_size=2), market(**series), last=55)
    assert set(asked[day(START)]) == {"B", "C"}


def test_dividends_count_in_the_ranking():
    calm = wander(9, 60, 0.002)
    paid = [p - (20 if n >= 30 else 0) for n, p in enumerate(calm)]
    series = {"A": calm, "B": paid, "C": wander(5, 60, -0.001)}
    events = {"B": [action(31, ActionKind.DIVIDEND, "Dividend - Rs 20 Per Share")]}
    asked, _ = recorded(BASE, market(events, **series), last=55)
    assert set(asked[day(START)]) == {"A", "B"}
    asked, _ = recorded(BASE, market(**series), last=55)  # The dividend unknown
    assert set(asked[day(START)]) == {"A", "C"}


def test_starting_again_rebalances_even_if_a_sale_is_still_stuck():
    data = market(**three())
    history = MarketHistory.build(data.prices, data.false_returns)
    for starting, expected in [(True, {"A", "B"}), (False, set())]:
        portfolio = Portfolio(D(100000), {"C": 1}, starting)
        view = MarketView(history, day(START), SETUP.universe, portfolio)
        assert set(replace(BASE, rebalance_months=12)(view) or {}) == expected


def test_the_strategy_sees_its_money_less_a_drawdown_cut():
    seen = []

    def strategy(view: MarketView):
        seen.append(view.portfolio)
        return {"A": 1.0} if view.portfolio.starting else None

    run(market(A=[100, 100, 80, 80]), strategy, last=4)
    assert [p.to_invest for p in seen] == [1000, 1000, 400, 400]  # Half of 800
    assert [p.holdings for p in seen] == [{}, {"A": 10}, {"A": 10}, {"A": 5}]
    assert [p.starting for p in seen] == [True, False, False, False]


# What it can see


@pytest.mark.parametrize("cut", [START, AUGUST + 1, SEPTEMBER, SEPTEMBER + 1])
@pytest.mark.parametrize("trend_filter", [False, True])
def test_changing_the_future_changes_no_earlier_choice(cut, trend_filter):
    names = "ABCDEFGH"
    known = {n: wander(i, 120, (i - 3) / 2000) for i, n in enumerate(names)}
    changed = {
        n: known[n][:cut] + [p * 3 for p in wander(i + 50, 120 - cut, 0.01 * (-1) ** i)]
        for i, n in enumerate(names)
    }
    split = action(cut + 1, ActionKind.SPLIT, new_shares=5, old_shares=1)
    paid = action(cut + 2, ActionKind.DIVIDEND, "Dividend - Rs 9 Per Share")
    index = wander(77, 120)
    strategy = replace(BASE, holdings=3, trend_filter=trend_filter)
    plain, _ = recorded(strategy, with_index(market(**known), index))
    other, _ = recorded(
        strategy,
        with_index(
            market({"A": [split], "B": [paid]}, **changed),
            index[:cut] + [level * 2 for level in index[cut:]],
        ),
    )

    def until(asked: dict) -> dict:
        return {d: w for d, w in asked.items() if d <= day(cut)}

    assert until(plain)
    assert until(other) == until(plain)


def test_the_view_stops_the_index_at_today():
    data = with_index(market(A=[100] * 6), [1, 2, 3, 4, 5, 6])
    history = MarketHistory.build(data.prices, data.false_returns, {}, data.index)
    view = MarketView(history, day(4), SETUP.universe)
    assert view.index_levels(3) == [2, 3, 4]
    for days in (0, 5):
        with pytest.raises(ValueError, match="market days of history"):
            view.index_levels(days)


def test_the_data_version_covers_the_index():
    data = market(A=[100])
    other = IndexHistory("INDEX", pl.DataFrame(schema=INDEX_SCHEMA), "v2")
    versions = {
        data.data_version,
        with_index(data, [1]).data_version,
        data.with_index(other).data_version,
    }
    assert len(versions) == 3


# Config


def test_the_grid_has_the_eighteen_approved_variations():
    config = load_toml(Settings().config_dir / "strategy.toml", StrategyConfig)
    variations = config.momentum.variations()
    assert len(set(variations)) == 18
    assert {v.rebalance_months for v in variations} == {1, 3, 6}
    assert {v.holdings for v in variations} == {5, 10, 15}
    assert {(v.universe_size, v.lookback_months) for v in variations} == {
        (200, (12, 6))
    }


# Ending a cut in exposure


def exposures(step: MiddleStep, *, levels: list[float] | None = None) -> dict:
    """The days exposure changed, for a stock that falls 20% on day 60."""
    data = market(A=[100] * 59 + [80] * 91)
    data = with_index(data, levels or [100] * 150)
    risk = SETUP.risk.model_copy(update={"middle_step": step, "market_average_days": 5})

    def hold(view: MarketView):
        return {"A": 1.0} if view.portfolio.starting else None

    result = run(data, hold, setup=replace(SETUP, risk=risk), first=START, last=150)
    days = result.daily.filter(pl.col("exposure") != pl.col("exposure").shift())
    changes = dict(days.select("date", "exposure").iter_rows())
    held = dict(result.daily.select("date", "exposure").iter_rows())
    assert held[day(START)] == 1
    assert {f.day for f in result.fills} == {
        day(START + 1),
        *(following(d) for d in changes),
    }
    return changes


def following(today: date) -> date:
    return next(day(n) for n in range(1, 200) if day(n) > today)


def test_a_timed_cut_in_a_run():
    assert exposures(MiddleStep.TIMED) == {day(60): 0.5, date(2021, 10, 25): 1}


def test_no_cut_in_a_run():
    assert exposures(MiddleStep.NONE) == {}


def test_a_market_cut_ends_at_a_monthly_check():
    # Day 60 is 23 July. The first check is on 2 August.
    assert exposures(MiddleStep.MARKET) == {day(60): 0.5, day(AUGUST + 1): 1}
    levels = [100.0] * 150
    levels[AUGUST] = 90  # Below its average on the day of that check
    assert exposures(MiddleStep.MARKET, levels=levels) == {
        day(60): 0.5,
        day(SEPTEMBER + 1): 1,
    }
