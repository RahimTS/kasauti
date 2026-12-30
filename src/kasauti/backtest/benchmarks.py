"""What the same money would have made in an index fund."""

from datetime import date
from decimal import Decimal
from typing import Annotated

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from kasauti.backtest.models import BacktestConfig
from kasauti.backtest.results import (
    DAYS_IN_YEAR,
    PAISA,
    annual_return_pct,
    drawdown,
    returns_by_year,
)
from kasauti.market_data.indices import IndexHistory
from kasauti.tax import RealisedGain, TaxConfig, financial_year, tax_for_year


class Fund(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    index: str  # As in NSE's file names
    yearly_cost_pct: Annotated[Decimal, Field(ge=0, lt=100)]
    source: str


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    funds: tuple[Fund, ...] = Field(min_length=1)


class FundResult(BaseModel):
    """A fund bought on the first day and held. Fields match those in Summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fund: Fund
    first: date
    last: date
    cash: Decimal
    data_version: str

    final_value: Decimal  # Before tax on the gain
    value_if_sold: Decimal  # After selling on the last day and paying the tax
    annual_return_pct: float | None  # None for under a year
    annual_return_if_sold_pct: float | None
    return_by_year_pct: dict[int, float]
    max_drawdown_pct: float
    drawdown_from: date | None
    drawdown_to: date | None
    days_below_peak: int


def fund_values(
    fund: Fund, index: IndexHistory, days: pl.Series, cash: Decimal
) -> pl.DataFrame:
    """The value of the holding at each day's close, bought at the first.

    Raises ValueError if the index has no level for one of the days.
    """
    if index.name != fund.index:
        raise ValueError(f"{fund.name} follows {fund.index}, not {index.name}")
    held = pl.DataFrame({"date": days}).join(
        index.levels, on="date", how="left", maintain_order="left"
    )
    if missing := held.filter(pl.col("level").is_null())["date"].to_list():
        raise ValueError(
            f"{index.name} has no level on {len(missing)} days, first {missing[0]}"
        )
    kept = 1 - float(fund.yearly_cost_pct) / 100
    years = (pl.col("date") - pl.col("date").first()).dt.total_days() / DAYS_IN_YEAR
    growth = pl.col("level") / pl.col("level").first() * pl.lit(kept).pow(years)
    return held.select("date", value=growth * float(cash))


def hold_fund(
    fund: Fund,
    index: IndexHistory,
    days: pl.Series,
    cash: Decimal,
    tax: TaxConfig,
    backtest: BacktestConfig,
    *,
    unlock_holdout: bool = False,
) -> FundResult:
    """Buy a fund on the first of these days and hold it to the last.

    Pass the days of the backtest it is compared with. Raises HoldoutError if the
    last day is in the holdout, unless unlocked.
    """
    first, last = days[0], days[-1]
    backtest.check_holdout(last, unlocked=unlock_holdout)
    values = fund_values(fund, index, days, cash)
    final = _money(values["value"][-1])
    if_sold = final - _tax_if_sold(fund, values, cash, tax)
    years = (last - first).days / DAYS_IN_YEAR
    return FundResult(
        fund=fund,
        first=first,
        last=last,
        cash=cash,
        data_version=index.data_version,
        final_value=final,
        value_if_sold=if_sold,
        annual_return_pct=annual_return_pct(float(final / cash), years),
        annual_return_if_sold_pct=annual_return_pct(float(if_sold / cash), years),
        return_by_year_pct=returns_by_year(values),
        **drawdown(values),
    )


def _tax_if_sold(
    fund: Fund, values: pl.DataFrame, cash: Decimal, tax: TaxConfig
) -> Decimal:
    """Share funds are taxed like shares, including the 2018 change."""
    first, last = values["date"][0], values["date"][-1]
    until = tax.grandfathered_until
    fair_value = None
    if until and first <= until:
        fair_value = _money(values.filter(pl.col("date") <= until)["value"][-1])
    sale = RealisedGain(
        security_id=fund.name,
        acquired=first,
        sold=last,
        quantity=1,
        proceeds=_money(values["value"][-1]),
        cost=cash,
        fair_value=fair_value,
    )
    return tax_for_year([sale], financial_year(last), tax).total.quantize(PAISA)


def _money(value: float) -> Decimal:
    return Decimal(str(value)).quantize(PAISA)
