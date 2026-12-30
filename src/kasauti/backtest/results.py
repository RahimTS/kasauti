"""Measure a finished backtest."""

from datetime import date
from decimal import Decimal

import polars as pl
from pydantic import BaseModel, ConfigDict

from kasauti.backtest.engine import BacktestResult
from kasauti.costs import Side
from kasauti.ledger import EntryKind

PAISA = Decimal("0.01")
DAYS_IN_YEAR = 365.25


class Summary(BaseModel):
    """How a run did, after all costs and tax. Percentages are 12.5 for 12.5%."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    final_value: Decimal  # Less tax owed. Unrealised gains are not taxed
    value_if_sold: Decimal  # After selling everything and paying all tax
    total_return_pct: float
    annual_return_pct: float | None  # None for runs under a year
    annual_return_if_sold_pct: float | None
    return_by_year_pct: dict[int, float]  # Calendar years; the ends may be partial

    max_drawdown_pct: float  # The largest fall from a peak, as a positive number
    drawdown_from: date | None
    drawdown_to: date | None  # The lowest point
    days_below_peak: int  # The longest wait for a new peak, in calendar days
    stopped_on: tuple[date, ...]  # Days the 30% limit was reached
    restarted_on: tuple[date, ...]

    turnover_pct_per_year: float  # 100 means everything was replaced once a year
    charges: Decimal
    slippage: Decimal
    tax: Decimal  # Paid, and owed at the end
    dividends: Decimal  # Before tax
    average_cash_pct: float  # Not invested, leaving out money kept for tax

    orders_not_filled: int  # Attempts that filled less than was ordered
    notes: int


def summarise(result: BacktestResult) -> Summary:
    daily = result.daily
    start, final = float(daily["value"][0]), float(daily["value"][-1])
    first, last = daily["date"][0], daily["date"][-1]
    years = (last - first).days / DAYS_IN_YEAR
    traded = {
        side: sum(
            float(f.price * f.filled)
            for f in result.fills
            if f.price and f.side is side
        )
        for side in Side
    }
    # Buying the first holdings, or selling the last, replaces nothing.
    replaced = min(traded.values())
    average = float(daily.select(pl.col("value").mean()).item())
    idle = float(daily.select((pl.col("cash") - pl.col("tax_owed")).mean()).item())
    owed = Decimal(str(daily["tax_owed"][-1]))
    return Summary(
        final_value=_money(Decimal(str(final))),
        value_if_sold=_money(result.value_if_sold),
        total_return_pct=(final / start - 1) * 100,
        annual_return_pct=annual_return_pct(final / start, years),
        annual_return_if_sold_pct=annual_return_pct(
            float(result.value_if_sold) / start, years
        ),
        return_by_year_pct=returns_by_year(daily),
        **drawdown(daily),
        stopped_on=result.stopped_on,
        restarted_on=result.restarted_on,
        turnover_pct_per_year=replaced / average / years * 100 if years else 0.0,
        charges=_money(sum((e.charges for e in result.entries), Decimal(0))),
        slippage=_money(sum((f.slippage for f in result.fills), Decimal(0))),
        tax=_money(owed - _total(result, EntryKind.TAX)),
        dividends=_money(_total(result, EntryKind.DIVIDEND)),
        average_cash_pct=idle / average * 100,
        orders_not_filled=sum(f.filled < f.ordered for f in result.fills),
        notes=len(result.notes),
    )


def annual_return_pct(growth: float, years: float) -> float | None:
    """The steady yearly return that gives this growth."""
    if years < 1:
        return None  # Stretching a few months to a year would mislead
    return (max(growth, 0.0) ** (1 / years) - 1) * 100


def returns_by_year(daily: pl.DataFrame) -> dict[int, float]:
    ends = daily.group_by(pl.col("date").dt.year(), maintain_order=True).agg(
        pl.col("value").last()
    )
    returns, before = {}, float(daily["value"][0])
    for year, value in ends.iter_rows():
        returns[year] = (value / before - 1) * 100 if before else 0.0
        before = value
    return returns


def drawdown(daily: pl.DataFrame) -> dict:
    """The deepest fall, and the longest time spent below a peak."""
    peak = worst = 0.0
    peak_day = daily["date"][0]
    fell_from = fell_to = None
    longest = 0
    for day, value in daily.select("date", "value").iter_rows():
        if value >= peak:
            peak, peak_day = value, day
            continue
        longest = max(longest, (day - peak_day).days)
        if (fall := 1 - value / peak) > worst:
            worst, fell_from, fell_to = fall, peak_day, day
    return {
        "max_drawdown_pct": worst * 100,
        "drawdown_from": fell_from,
        "drawdown_to": fell_to,
        "days_below_peak": longest,
    }


def _total(result: BacktestResult, kind: EntryKind) -> Decimal:
    return sum((e.amount for e in result.entries if e.kind is kind), Decimal(0))


def _money(amount: Decimal) -> Decimal:
    return amount.quantize(PAISA)
