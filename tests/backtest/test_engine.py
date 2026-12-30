from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any

import polars as pl
import pytest

from kasauti.backtest import BacktestResult, HoldoutError, Setup, run_backtest
from kasauti.backtest.models import Worthless
from kasauti.config import Settings
from kasauti.costs import Side, Trade, trade_costs
from kasauti.ledger import EntryKind
from kasauti.market_data import MarketData
from kasauti.market_data.adjust import adjust_prices
from kasauti.market_data.models import PRICE_SCHEMA, ActionKind, CorporateAction
from kasauti.market_data.universe import EVENT_SCHEMA
from kasauti.strategy import MarketView
from kasauti.strategy.base import MarketHistory

REAL = Setup.load(Settings().config_dir)
D = Decimal


def without_costs(setup: Setup) -> Setup:
    """Hand-worked cases are easier to follow without charges."""
    zero = {
        name: D(0)
        for name in (
            "brokerage_pct",
            "stt_pct",
            "exchange_pct",
            "sebi_per_crore",
            "stamp_duty_pct",
            "gst_pct",
            "dp_charge",
        )
    }
    costs = setup.costs.model_copy(
        update={
            "rates": tuple(r.model_copy(update=zero) for r in setup.costs.rates),
            "slippage": setup.costs.slippage.model_copy(update={"pct_per_side": D(0)}),
        }
    )
    return Setup(setup.backtest, setup.risk, costs, setup.tax, setup.universe)


FREE = without_costs(REAL)


def day(number: int) -> date:
    """The nth weekday from Monday 3 May 2021, counting from 1."""
    weeks, weekday = divmod(number - 1, 5)
    return date(2021, 5, 3) + timedelta(weeks=weeks, days=weekday)


type Row = float | tuple[float, float] | dict[str, float] | None


def market(
    actions: dict[str, list[CorporateAction]] | None = None,
    false_returns: list[tuple[str, date, str]] | None = None,
    /,
    **stocks: Sequence[Row],
) -> MarketData:
    """Build data from one item per day: a price, (open, close), columns or None."""
    rows: list[dict[str, Any]] = []
    for name, items in stocks.items():
        last = None
        for number, item in enumerate(items, 1):
            if item is None:
                continue
            if isinstance(item, dict):
                bar = {"turnover": 1e9} | item
            else:
                first, close = item if isinstance(item, tuple) else (item, item)
                bar = {"open": first, "close": close, "turnover": 1e9}
            bar.setdefault("high", max(bar["open"], bar["close"]) * 1.01)
            bar.setdefault("low", min(bar["open"], bar["close"]) * 0.99)
            rows.append(
                bar
                | {
                    "date": day(number),
                    "symbol": name,
                    "series": "EQ",
                    "isin": f"INE{name}",
                    "prev_close": last or bar["open"],
                    "volume": 1000,
                    "source_file": "test",
                    "security_id": name,
                }
            )
            last = bar["close"]
    prices = pl.DataFrame(rows, schema=dict(PRICE_SCHEMA) | {"security_id": pl.String})
    events = pl.DataFrame(false_returns or [], schema=EVENT_SCHEMA, orient="row")
    return MarketData(
        adjust_prices(prices, actions or {}), actions or {}, events, [], "x"
    )


def action(number: int, kind: ActionKind, text: str = "", **values) -> CorporateAction:
    return CorporateAction(
        symbol="A", ex_date=day(number), kind=kind, text=text, **values
    )


class Plan:
    """A strategy that returns fixed weights on given days."""

    def __init__(self, **weights: dict[str, float]) -> None:
        self.weights = {day(int(name[1:])): value for name, value in weights.items()}

    def __call__(self, view: MarketView) -> dict[str, float] | None:
        return self.weights.get(view.day)


def run(
    data: MarketData,
    strategy=None,
    *,
    setup: Setup = FREE,
    cash: str = "1000",
    last: int = 60,
    first: int = 1,
) -> BacktestResult:
    return run_backtest(
        strategy or Plan(d1={"A": 1.0}),
        data,
        setup,
        first=day(first),
        last=day(last),
        cash=D(cash),
    )


def values(result: BacktestResult) -> list[float]:
    return result.daily["value"].to_list()


def attempts(result: BacktestResult) -> list[tuple]:
    return [(f.day, f.side, f.ordered, f.filled, f.reason) for f in result.fills]


def test_a_signal_fills_at_the_next_open():
    result = run(market(A=[100, (110, 120), 130]), last=3)
    # 10 shares were ordered at 100, but only 9 can be paid for at 110.
    assert attempts(result) == [(day(2), Side.BUY, 10, 9, "not enough cash")]
    assert result.fills[0].price == 110
    assert values(result) == [1000, 1000 + 9 * 10, 1000 + 9 * 20]


def test_costs_and_slippage_by_hand():
    result = run(market(A=[100, 100, 100, 100]), Plan(d1={"A": 1.0}, d2={}), setup=REAL)
    buy, sell = result.fills
    assert (buy.filled, buy.price) == (9, D("100.10"))
    assert (sell.filled, sell.price) == (9, D("99.90"))
    rates = REAL.costs.rates_on(day(2))
    spent, got = D("900.90"), D("899.10")
    fees = (rates.exchange_pct + rates.sebi_per_crore / 100_000) / 100
    fees *= 1 + rates.gst_pct / 100
    bought = spent * (1 + fees + (rates.stt_pct + rates.stamp_duty_pct) / 100)
    sold = got * (1 - fees - rates.stt_pct / 100) - rates.dp_charge
    assert result.daily["cash"][-1] == pytest.approx(float(1000 - bought + sold))


def test_slippage_is_measured_from_the_open():
    result = run(market(A=[100, (110, 150)]), setup=REAL)
    assert result.fills[0].filled == 9
    assert result.fills[0].slippage == D("0.99")  # 9 shares at 110.11


def test_sales_pay_for_buys_on_the_same_day():
    data = market(A=[100] * 4, B=[50] * 4)
    result = run(data, Plan(d1={"A": 1.0}, d2={"B": 1.0}))
    assert result.holdings == {"B": 20}
    assert [f.day for f in result.fills] == [day(2), day(3), day(3)]


def test_a_rebalance_trades_only_the_difference():
    data = market(A=[100, 100, 100, 100], B=[100] * 4)
    result = run(data, Plan(d1={"A": 1.0}, d2={"A": 0.7, "B": 0.3}))
    assert result.holdings == {"A": 7, "B": 3}
    assert [(f.security_id, f.filled) for f in result.fills[1:]] == [("A", 3), ("B", 3)]


# Fills that cannot happen

UP = {"open": 105.0, "high": 105.0, "low": 105.0, "close": 105.0}
DOWN = {"open": 95.0, "high": 95.0, "low": 95.0, "close": 95.0}
FLAT = {"open": 101.0, "high": 101.0, "low": 101.0, "close": 101.0}


def test_no_buying_when_locked_up_but_it_is_tried_again():
    result = run(market(A=[100, UP, 90]), last=3)
    assert attempts(result) == [
        (day(2), Side.BUY, 10, 0, "locked at its price limit"),
        (day(3), Side.BUY, 10, 10, ""),
    ]


@pytest.mark.parametrize("bar", [DOWN, FLAT])
def test_buying_is_possible_when_locked_down_or_not_locked(bar: dict):
    result = run(market(A=[102, bar]), cash="102")
    assert result.fills[0].filled == 1


def test_no_selling_when_locked_down():
    data = market(A=[100, 100, DOWN, None, 94], B=[1] * 5)
    result = run(data, Plan(d1={"A": 1.0}, d2={}))
    assert [(f.day, f.filled, f.reason) for f in result.fills[1:]] == [
        (day(3), 0, "locked at its price limit"),
        (day(4), 0, "did not trade"),
        (day(5), 10, ""),
    ]


def test_a_split_is_not_taken_for_a_locked_price():
    split = action(3, ActionKind.SPLIT, new_shares=5, old_shares=1)
    bar = {"open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0}
    result = run(market({"A": [split]}, A=[100, 100, bar]), Plan(d1={"A": 1.0}, d2={}))
    assert result.fills[-1].filled == 50


def test_buying_is_given_up_after_some_days():
    ups = [100 * 1.05**n for n in range(1, 9)]
    locked = [dict.fromkeys(("open", "high", "low", "close"), p) for p in ups]
    result = run(market(A=[100, *locked]), cash="100000")
    assert len(result.fills) == FREE.backtest.buy_days


def test_large_orders_are_spread_over_days():
    thin = {"open": 100.0, "close": 100.0, "turnover": 50_000.0}
    result = run(market(A=[thin] * 5), last=4)  # 1% is 500 rupees, or 5 shares
    assert attempts(result) == [
        (day(2), Side.BUY, 10, 5, "over the turnover limit"),
        (day(3), Side.BUY, 5, 5, ""),
    ]


def test_the_turnover_limit_ignores_the_day_of_the_order():
    thin = {"open": 100.0, "close": 100.0, "turnover": 50_000.0}
    result = run(market(A=[thin, thin | {"turnover": 1e9}, thin]), last=2)
    assert result.fills[0].filled == 5


def test_buys_share_the_same_cash():
    data = market(A=[100, 110, 110], B=[100, 110, 110])
    result = run(data, Plan(d1={"A": 0.5, "B": 0.5}))
    # 5 of A cost 550, which leaves 450 for B.
    assert [f.filled for f in result.fills] == [5, 4]


def test_a_sale_ends_when_part_shares_were_paid_out():
    # Two lots of 5 both become half a share, so nothing is left to sell.
    merge = action(5, ActionKind.SPLIT, new_shares=1, old_shares=10)
    data = market({"A": [merge]}, A=[100, 100, 100, DOWN, *[950] * 4])
    result = run(data, Plan(d1={"A": 0.5}, d2={"A": 1.0}, d3={}))
    assert result.holdings == {}
    assert [f.day for f in result.fills if f.side is Side.SELL] == [day(4), day(5)]


def test_new_targets_replace_waiting_orders():
    data = market(A=[100, UP, UP | {"open": 110.0}, 110], B=[100] * 4)
    result = run(data, Plan(d1={"A": 1.0}, d2={"B": 1.0}))
    assert result.holdings == {"B": 10}


# Corporate actions


def test_a_split_leaves_the_value_unchanged():
    split = action(3, ActionKind.SPLIT, new_shares=5, old_shares=1)
    result = run(market({"A": [split]}, A=[100, 100, 20, 20]))
    assert result.holdings == {"A": 50}
    assert values(result) == [1000] * 4


def test_a_waiting_order_is_split_too():
    split = action(3, ActionKind.SPLIT, new_shares=5, old_shares=1)
    result = run(market({"A": [split]}, A=[100, UP, 20, 20]))
    assert result.holdings == {"A": 50}


def test_a_bonus_leaves_the_value_unchanged():
    bonus = action(3, ActionKind.BONUS, new_shares=3, old_shares=2)
    result = run(market({"A": [bonus]}, A=[90, 90, 60, 60]), cash="990")
    # 11 shares get 5 more, and half a share worth 30 in cash, taxed as a gain.
    assert result.holdings == {"A": 16}
    assert values(result)[-1] == pytest.approx(990 - 30 * 0.156)


def test_a_dividend_is_paid_on_the_shares_held_before_a_split():
    text = "Dividend - Rs 5 Per Share"
    events = [
        action(3, ActionKind.SPLIT, new_shares=5, old_shares=1),
        action(3, ActionKind.DIVIDEND, text),
    ]
    result = run(market({"A": events}, A=[100, 100, 19, 19]))
    assert result.daily["cash"][-1] == 50
    assert values(result)[-1] == pytest.approx(50 * 19 + 50 * (1 - 0.208))


def test_a_dividend_is_not_counted_again_in_a_demerger_on_the_same_day():
    events = [
        action(3, ActionKind.DEMERGER, "Demerger"),
        action(3, ActionKind.DIVIDEND, "Dividend - Rs 5 Per Share"),
    ]
    result = run(market({"A": events}, A=[100, 100, 60, 60]))
    # Each share drops by 40: 5 is the dividend and 35 the demerged business.
    assert result.daily["cash"][-1] == 400


def test_no_dividend_when_buying_on_the_ex_date():
    dividend = action(2, ActionKind.DIVIDEND, "Dividend - Rs 5 Per Share")
    result = run(market({"A": [dividend]}, A=[100, 95, 95]))
    assert not [e for e in result.entries if e.kind is EntryKind.DIVIDEND]


def test_rights_are_sold():
    rights = action(3, ActionKind.RIGHTS, "Rights", rights_factor=Fraction(3, 4))
    result = run(market({"A": [rights]}, A=[100, 100, 75, 75]))
    assert values(result)[-1] == pytest.approx(1000 - 250 * 0.156)


def test_rights_leave_the_value_unchanged_when_the_stock_does_not_trade():
    rights = action(3, ActionKind.RIGHTS, "Rights", rights_factor=Fraction(3, 4))
    data = market({"A": [rights]}, A=[100, 100, None, 75], B=[1] * 4)
    assert values(run(data))[2] == pytest.approx(1000 - 250 * 0.156)


def test_a_demerger_credits_the_drop_at_the_next_trade():
    demerger = action(3, ActionKind.DEMERGER, "Demerger")
    result = run(market({"A": [demerger]}, A=[100, 100, None, (60, 60)], B=[1] * 4))
    assert result.holdings == {"A": 10}
    assert result.daily["cash"][-1] == 400
    assert "100.00 to 60" in result.notes[0].text


@pytest.mark.parametrize(("price", "cash"), [(96, 0), (94, 60), (60, 400)])
def test_a_scheme_is_a_demerger_only_if_the_price_falls(price: int, cash: int):
    scheme = action(3, ActionKind.SCHEME, "Scheme Of Arrangement")
    result = run(market({"A": [scheme]}, A=[100, 100, price, price]))
    assert result.daily["cash"][-1] == cash
    assert len(result.notes) == 1


def test_a_demerger_uses_the_open_and_counts_even_a_small_fall():
    data = market({"A": [action(3, ActionKind.DEMERGER)]}, A=[100, 100, (97, 95), 95])
    assert run(data).daily["cash"][-1] == 30


@pytest.mark.parametrize("kind", [ActionKind.SCHEME, ActionKind.DEMERGER])
def test_the_close_is_used_when_the_open_was_at_a_limit(kind: ActionKind):
    # Adani Enterprises in June 2015 opened 10% down and closed 83% down.
    data = market({"A": [action(3, kind)]}, A=[100, 100, (90, 20), 20])
    assert run(data).daily["cash"][-1] == 800


@pytest.mark.parametrize("split_day", [3, 4])
def test_a_demerger_is_valued_after_a_split(split_day: int):
    events = [
        action(3, ActionKind.DEMERGER, "Demerger"),
        action(split_day, ActionKind.SPLIT, new_shares=2, old_shares=1),
    ]
    data = market({"A": events}, A=[100, 100, None, 30, 30], B=[1] * 5)
    result = run(data)
    # 10 shares at 100 become 20 at 50, and 20 of each 50 is demerged.
    assert result.holdings == {"A": 20}
    assert result.daily["cash"][-1] == 400


def test_two_demergers_before_the_next_trade_share_one_drop():
    events = [action(n, ActionKind.DEMERGER, "Demerger") for n in (3, 4)]
    data = market({"A": events}, A=[100, 100, None, None, 60], B=[1] * 5)
    assert run(data).daily["cash"][-1] == 400


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        (ActionKind.UNKNOWN, "Capital Reduction"),
        (ActionKind.RIGHTS, "Rights 1:2"),
        (ActionKind.DIVIDEND, "Interim Dividend"),
    ],
)
def test_unclear_events_are_noted_for_held_stocks_only(kind: ActionKind, text: str):
    data = market({"A": [action(3, kind, text)]}, A=[100] * 4, B=[100] * 4)
    [note] = run(data).notes
    assert (note.day, note.security_id) == (day(3), "A")
    assert text in note.text
    assert run(data, Plan(d1={"B": 1.0})).notes == ()


def test_unexplained_moves_of_held_stocks_are_noted():
    doubts = [("A", day(3), "unexplained gap"), ("B", day(3), "unexplained gap")]
    result = run(market({}, doubts, A=[100] * 4, B=[100] * 4))
    assert [(n.security_id, n.text) for n in result.notes] == [("A", "unexplained gap")]


# Holdings that stop trading


def ending(symbol: str = "A", resume: int | None = None) -> MarketData:
    """A stock that last trades on day 3, or starts again on a later day."""
    gone: list[Row] = [100, 100, 90] + [None] * 20
    if resume:
        gone[resume - 1] = 88
    return market(**{symbol: gone, "Z": [10] * 23})


def test_a_merged_stock_is_closed_at_its_last_price():
    result = run(ending())
    assert result.holdings == {}
    assert result.daily["cash"][-1] == 900
    assert result.notes[0].day == day(3 + FREE.backtest.closed_after_days)


def test_a_failed_stock_is_closed_at_nothing():
    failures = (Worthless(symbol="A", last_day=day(3)),)
    config = FREE.backtest.model_copy(update={"worthless": failures})
    setup = Setup(config, FREE.risk, FREE.costs, FREE.tax, FREE.universe)
    assert run(ending(), setup=setup).daily["cash"][-1] == 0


def test_a_suspended_stock_is_kept():
    assert run(ending(resume=20)).holdings == {"A": 10}


# Drawdown limits


def test_a_15_percent_fall_halves_the_holding():
    result = run(market(A=[100, 100, 85, 85, 85]))
    assert result.holdings == {"A": 5}  # Half of 850 at 85
    assert result.fills[-1].day == day(4)


def test_exposure_returns_after_a_recovery():
    result = run(market(A=[100, 100, 85, 85, 100, 100]), last=6)
    # 5 shares and 425 cash are worth 925 at 100, a fall of 7.5%.
    assert result.daily["exposure"].to_list() == [1, 1, 0.5, 0.5, 1, 1]
    assert result.holdings == {"A": 9}


def test_a_30_percent_fall_sells_everything_for_good():
    always = Plan(**{f"d{n}": {"A": 1.0} for n in range(1, 7)})
    result = run(market(A=[100, 100, 70, 65, 100, 100]), always)
    assert result.stopped_on == (day(3),)
    assert result.holdings == {}
    assert values(result)[-1] == 650


def restarting(months: int | None) -> Setup:
    config = FREE.backtest.model_copy(update={"restart_after_months": months})
    return Setup(config, FREE.risk, FREE.costs, FREE.tax, FREE.universe)


ALWAYS = Plan(**{f"d{n}": {"A": 1.0} for n in range(1, 80)})


@pytest.mark.parametrize(
    ("months", "restart", "buy"),
    [
        (1, date(2021, 6, 7), date(2021, 6, 8)),  # 5 June is a Saturday
        (2, date(2021, 7, 5), date(2021, 7, 6)),
    ],
)
def test_a_backtest_restarts_after_the_wait(months: int, restart: date, buy: date):
    # Stops on day 3, 5 May
    data = market(A=[100, 100, 60, 60, *[60] * 56])
    result = run(data, ALWAYS, setup=restarting(months), last=60)
    assert result.stopped_on == (day(3),)
    assert result.restarted_on == (restart,)
    bought = [f.day for f in result.fills if f.side is Side.BUY]
    assert bought == [day(2), buy]
    assert result.holdings == {"A": 10}


def test_falls_are_measured_afresh_after_a_restart():
    after = [60] * 25  # To day 29, three days after the restart
    prices = [100, 100, 60, 60, *after, 50, 50, 40, 40, *[40] * 30]
    result = run(market(A=prices), ALWAYS, setup=restarting(1), last=60)
    assert result.daily["exposure"][24:26].to_list() == [0, 1]
    assert result.daily["exposure"][29] == 0.5  # Down 17% from 60
    assert result.stopped_on == (day(3),)
    assert len(result.restarted_on) == 1


def test_it_can_stop_and_restart_more_than_once():
    prices = [100, 100, 60, 60, *[60] * 25, 40, *[40] * 40]
    result = run(market(A=prices), ALWAYS, setup=restarting(1), last=70)
    assert result.stopped_on == (day(3), day(30))
    assert result.restarted_on == (date(2021, 6, 7), date(2021, 7, 12))
    assert result.holdings == {"A": 10}


def test_without_the_setting_it_never_restarts():
    data = market(A=[100, 100, 60, *[60] * 250])
    result = run(data, ALWAYS, setup=restarting(None), last=250)
    assert result.restarted_on == ()
    assert result.holdings == {}


def test_a_holding_stuck_since_the_stop_is_sold_not_topped_up():
    gone = [None] * 30
    data = market(A=[100, 100, 60, *gone, *[60] * 20], B=[1] * 60)
    result = run(data, Plan(d1={"A": 1.0}), setup=restarting(1), last=50)
    assert result.restarted_on
    assert result.holdings == {}


# Tax


def test_tax_is_reserved_and_paid_in_the_next_year():
    count = 245  # From May 2021 into April 2022
    data = market(A=[100, 100, *[200] * count], B=[100] * (count + 2))
    result = run(data, Plan(d1={"A": 1.0}, d3={"B": 1.0}), last=count)
    # A gain of 1000 is taxed at 15.6%, so 1844 is left to buy B.
    assert result.holdings == {"B": 18}
    [paid] = [e for e in result.entries if e.kind is EntryKind.TAX]
    assert (paid.day, paid.amount) == (date(2022, 4, 1), -156)
    assert min(result.daily["cash"]) >= 0


# What a strategy may know


def test_the_holdout_is_refused_unless_unlocked():
    data = market(A=[100] * 3)
    config = FREE.backtest.model_copy(update={"holdout_from": day(3)})
    setup = Setup(config, FREE.risk, FREE.costs, FREE.tax, FREE.universe)
    with pytest.raises(HoldoutError):
        run(data, setup=setup, last=3)
    assert len(run(data, setup=setup, last=2).daily) == 2
    unlocked = run_backtest(
        Plan(), data, setup, first=day(1), last=day(3), cash=D(1), unlock_holdout=True
    )
    assert len(unlocked.daily) == 3


def test_the_real_holdout_is_locked():
    assert REAL.backtest.holdout_from == date(2025, 1, 1)


def test_a_view_ends_today_and_is_in_todays_units():
    split = action(3, ActionKind.SPLIT, new_shares=5, old_shares=1)
    data = market({"A": [split]}, A=[100, 110, 22, 23])
    history = MarketHistory.build(data.prices, data.false_returns)
    view = MarketView(history, day(2), FREE.universe)
    assert view.days == [day(1), day(2)]
    prices = view.prices(10)
    assert prices["date"].max() == day(2)
    assert prices["adj_close"].to_list() == [100, 110]  # Not 20 and 22
    assert prices["adj_factor"].to_list() == [1, 1]
    later = MarketView(history, day(4), FREE.universe).prices(3)
    assert later["adj_close"].to_list() == pytest.approx([22, 22, 23])


def momentum(view: MarketView) -> dict[str, float] | None:
    """Hold yesterday's best stock."""
    if len(view.days) < 2:
        return None
    best = (
        view.prices(2)
        .sort("date")
        .group_by("security_id")
        .agg(move=pl.col("adj_close").last() / pl.col("adj_close").first())
        .sort("move", "security_id")
    )
    return {best["security_id"][-1]: 1.0}


def peeking(data: MarketData):
    """The same, but with tomorrow's prices."""
    history = MarketHistory.build(data.prices, data.false_returns)

    def strategy(view: MarketView) -> dict[str, float] | None:
        position = history.days.index(view.day)
        ahead = history.days[min(position + 1, len(history.days) - 1)]
        return momentum(MarketView(history, ahead, FREE.universe))

    return strategy


def decisions(strategy, data: MarketData, until: date) -> tuple[list, list]:
    """What a strategy asked for up to a day, and how the portfolio did."""
    asked = []

    def recorded(view: MarketView):
        weights = strategy(view)
        asked.append((view.day, weights))
        return weights

    daily = run(data, recorded, last=8).daily.filter(pl.col("date") <= until)
    return [item for item in asked if item[0] <= until], daily.rows()


def test_changing_the_future_changes_nothing_before_it():
    """The look-ahead test. A strategy that peeks must fail it."""
    a = [100, 101, 103, 102, 105, 104, 108, 107]
    b = [100, 102, 101, 104, 103, 107, 106, 110]
    real = market(A=a, B=b)
    changed = market(A=[*a[:5], 200, 300, 400], B=[*b[:5], 50, 40, 30])
    assert decisions(momentum, real, day(5)) == decisions(momentum, changed, day(5))
    peeked = [decisions(peeking(data), data, day(5))[0] for data in (real, changed)]
    assert peeked[0] != peeked[1]


def test_a_stock_that_did_not_trade_cannot_be_bought():
    data = market(A=[100, None, 100], B=[100] * 3)
    with pytest.raises(ValueError, match="did not trade"):
        run(data, Plan(d2={"A": 1.0}))


# Selling small holdings


def test_a_sale_that_costs_more_than_it_brings_is_not_made():
    data = market(A=[8] * 4, B=[1] * 4)
    result = run(data, Plan(d1={"A": 1.0}, d2={}), setup=REAL, cash="8.5")
    assert result.holdings == {"A": 1}
    assert result.fills[-1].reason == "not enough cash"
    assert result.value_if_sold == result.entries[0].amount + result.entries[1].amount


def test_earlier_sales_can_pay_the_charges_of_later_ones():
    data = market(A=[100] * 4, B=[8] * 4)
    plan = Plan(d1={"A": 0.9, "B": 0.1}, d2={})
    assert run(data, plan, setup=REAL, cash="110").holdings == {}


def test_value_if_sold_takes_off_tax_and_charges():
    result = run(market(A=[100, 100, 200]), last=3)
    assert values(result)[-1] == 2000
    assert result.value_if_sold == 2000 - 156  # 15.6% of a gain of 1000
    assert result.holdings == {"A": 10}  # Nothing was really sold
    costly = run(market(A=[100, 100, 200]), last=3, setup=REAL)
    # 9 bought at 100.10 and sold at 199.80. STT does not reduce the gain.
    buy = Trade(day(2), "A", Side.BUY, 9, D("100.10"))
    sale = Trade(day(3), "A", Side.SELL, 9, D("199.80"))
    paid, charged = trade_costs(buy, REAL.costs), trade_costs(sale, REAL.costs)
    kept = 1000 - buy.value - paid.charges + sale.value - charged.charges
    gain = kept - 1000 + paid.stt + charged.stt
    # The rate for May 2021 was 15%, plus 4% cess
    assert costly.value_if_sold == pytest.approx(kept - gain * D("0.156"))


def test_a_whole_investment_worked_by_hand():
    """Every figure was worked out on paper, from the rates in config."""
    events = [
        action(10, ActionKind.SPLIT, new_shares=2, old_shares=1),
        action(20, ActionKind.DIVIDEND, "Dividend - Rs 10 Per Share"),
    ]
    data = market({"A": events}, A=[1000] * 9 + [500] * 200 + [600] * 300)
    plan = Plan(d1={"A": 0.9}, d269={})
    result = run(data, plan, setup=REAL, cash="1000000", last=509)

    amounts = [(e.day, e.kind.value, e.quantity, e.amount) for e in result.entries]
    assert amounts[0] == (day(1), "deposit", 0, 1_000_000)
    # 900 at 1001.00, after slippage. STT 900.90, exchange 31.08105,
    # SEBI 0.9009, stamp duty 135.135 and GST 5.756751 make 1073.773701.
    assert amounts[1] == (day(2), "buy", 900, D("-901973.773701"))
    # 1800 shares after the split
    assert amounts[2] == (day(20), "dividend", 1800, 18_000)
    # 20.8% of the dividend, paid when the next financial year starts
    assert amounts[3] == (date(2022, 4, 1), "tax", 0, -3744)
    # 1800 at 599.40. STT 1078.92, exchange 37.22274, SEBI 1.07892,
    # GST 6.8942988 and the DP charge 15.93 make 1140.0459588.
    assert amounts[4] == (date(2022, 5, 13), "sell", 1800, D("1077779.9540412"))
    # Held over 12 months. The gain without STT is 177786.0003402, of which
    # 100000 is exempt, and the rest is taxed at 10.4%.
    assert amounts[5][:3] == (date(2023, 4, 3), "tax", 0)
    assert amounts[5][3] == pytest.approx(D("-8089.7440354"), abs=D("0.01"))
    assert len(amounts) == 6
    assert values(result)[-1] == pytest.approx(1_181_972.4363, abs=0.01)


@pytest.mark.parametrize(("trades_that_day", "high"), [(True, 303), (False, 320)])
def test_old_shares_use_their_highest_price_of_january_2018(
    trades_that_day: bool, high: int
):
    """Bought at 100 and sold at 600, counting two shares after the split as one.

    Without a trade on the date itself, the last day with one sets the price.
    """
    setup = Setup(
        FREE.backtest,
        FREE.risk,
        FREE.costs,
        FREE.tax.model_copy(update={"grandfathered_until": day(3)}),
        FREE.universe,
    )
    bought = {"open": 100.0, "close": 300.0, "high": 320.0}
    on_the_date: Row = {"open": 150.0, "close": 150.0, "high": 151.5}
    prices: list[Row] = [100, bought, on_the_date if trades_that_day else None]
    prices += [300] * 300
    split = action(3, ActionKind.SPLIT, new_shares=2, old_shares=1)
    data = market({"A": [split]}, A=prices, B=[1] * len(prices))
    plan = Plan(d1={"A": 1.0}, d280={})
    result = run(data, plan, setup=setup, cash="1000000", last=281)
    gain = 10_000 * (600 - high)
    assert result.daily["tax_owed"][-1] == pytest.approx((gain - 100_000) * 0.104)
