"""Random runs: no money or shares appear or vanish, and nothing looks ahead."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_engine import REAL, Plan, action, day, market

from kasauti.backtest import BacktestResult, run_backtest
from kasauti.costs import Side
from kasauti.ledger import EntryKind
from kasauti.market_data import MarketData
from kasauti.market_data.models import ActionKind, CorporateAction

D = Decimal
DAYS = 30
STOCKS = ("A", "B", "C")
SPLITS = [(2, 1), (10, 1), (3, 2), (5, 3), (1, 10)]  # New shares for old ones


@dataclass(frozen=True)
class Case:
    data: MarketData
    plan: Plan
    cash: Decimal
    complete: list[date]  # Days when every listed stock traded


@st.composite
def cases(draw: st.DrawFn, *, moving: bool = False) -> Case:
    """Without moving, prices only change by exactly what an event takes away."""
    bars, actions, missing = {}, {}, set()
    ends = draw(st.sampled_from([DAYS, DAYS, 8]))  # C may stop trading early
    for name in STOCKS:
        price = draw(st.floats(20, 3000).map(lambda p: round(p, 2)))
        kinds = draw(
            st.dictionaries(
                st.integers(2, DAYS),
                st.sampled_from(["split", "bonus", "rights", "dividend", "demerger"]),
                max_size=5,
            )
        )
        gaps = draw(st.sets(st.integers(2, DAYS - 1), max_size=5))
        last = ends if name == "C" else DAYS
        rows, events = [], []
        for number in range(1, last + 1):
            if kind := kinds.get(number):
                event, price = _event(draw, number, kind, price)
                events.append(event)
            if moving:
                price *= draw(st.floats(0.8, 1.2))
            if number in gaps and number != last:
                rows.append(None)
                missing.add(number)
                continue
            row = {"open": price, "close": price}
            if draw(st.booleans()):
                row |= {"high": price, "low": price}  # Perhaps locked at its limit
            if draw(st.booleans()):
                row["turnover"] = draw(st.floats(1e3, 1e7))
            rows.append(row)
        bars[name], actions[name] = rows, events
    weights = st.dictionaries(st.sampled_from(STOCKS), st.floats(0, 1 / 3))
    planned = draw(st.dictionaries(st.integers(1, DAYS - 1), weights, max_size=8))
    tradable = {
        f"d{number}": {
            n: w
            for n, w in chosen.items()
            if number <= len(bars[n]) and bars[n][number - 1] is not None
        }
        for number, chosen in planned.items()
    }
    return Case(
        market(actions, **bars),
        Plan(**tradable),
        draw(st.integers(100, 10_000_000).map(D)),
        [day(n) for n in range(1, DAYS + 1) if n not in missing],
    )


def _event(
    draw: st.DrawFn, number: int, kind: str, price: float
) -> tuple[CorporateAction, float]:
    """An event, and the price after it if nothing else happens."""
    if kind in ("split", "bonus") and price >= 20:  # Real prices stay above a paisa
        new, old = draw(st.sampled_from(SPLITS if kind == "split" else SPLITS[:4]))
        event = action(number, ActionKind(kind), new_shares=new, old_shares=old)
        return event, price * old / new
    if kind == "rights":
        factor = draw(st.fractions(Fraction(1, 2), 1, max_denominator=20))
        return action(number, ActionKind.RIGHTS, rights_factor=factor), price * float(
            factor
        )
    if kind == "dividend" and price > 2:
        paid = round(price * draw(st.floats(0.01, 0.3)), 2)
        text = f"Dividend - Rs {paid:.2f} Per Share"
        return action(number, ActionKind.DIVIDEND, text), price - paid
    return action(number, ActionKind.DEMERGER), price * draw(st.floats(0.5, 1))


def run_case(case: Case, last: int = DAYS) -> BacktestResult:
    return run_backtest(
        case.plan, case.data, REAL, first=day(1), last=day(last), cash=case.cash
    )


@settings(max_examples=300, deadline=None)
@given(cases())
def test_money_only_leaves_as_charges_slippage_and_tax(case: Case):
    result = run_case(case)
    for today, value in result.daily.select("date", "value").iter_rows():
        if today not in case.complete:
            continue  # An event has not reached every price yet
        entries = [e for e in result.entries if e.day <= today]
        spent = sum(e.charges for e in entries)
        spent += sum(f.slippage for f in result.fills if f.day <= today)
        spent -= sum(e.amount for e in entries if e.kind is EntryKind.TAX)
        [owed] = result.daily.filter(date=today)["tax_owed"]
        assert value + owed + float(spent) == pytest.approx(
            float(case.cash), rel=1e-9, abs=1e-6
        )


@settings(max_examples=200, deadline=None)
@given(cases(moving=True))
def test_the_rules_hold_on_any_prices(case: Case):
    result = run_case(case)
    daily = result.daily
    assert (daily["cash"] >= daily["tax_owed"] - 1e-6).all()
    assert (daily["value"] >= -1e-6).all()
    assert daily["cash"][-1] == pytest.approx(
        float(sum(e.amount for e in result.entries))
    )
    assert all(0 <= fill.filled <= fill.ordered for fill in result.fills)
    assert all(quantity > 0 for quantity in result.holdings.values())
    for fill in result.fills:
        if fill.price:
            [row] = case.data.prices.filter(
                date=fill.day, security_id=fill.security_id
            ).iter_rows(named=True)
            worse = float(fill.price) - row["open"]
            assert worse > 0 if fill.side is Side.BUY else worse < 0
            assert fill.day > min(case.plan.weights)
    if result.stopped_on:
        buys = [f for f in result.fills if f.side is Side.BUY and f.filled]
        assert all(fill.day <= result.stopped_on[0] for fill in buys)


@settings(max_examples=100, deadline=None)
@given(cases(moving=True), st.integers(1, DAYS))
def test_stopping_early_changes_nothing_before_it(case: Case, last: int):
    whole, part = run_case(case), run_case(case, last)
    assert part.daily.equals(whole.daily.filter(pl.col("date") <= day(last)))
    assert part.fills == tuple(f for f in whole.fills if f.day <= day(last))
