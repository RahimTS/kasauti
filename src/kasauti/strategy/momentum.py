"""Hold the stocks that have risen most for how much they swing.

Close to NSE's Nifty200 Momentum 30 index, but with equal weights, dividends
counted, and fewer stocks chosen from the most traded.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from itertools import product

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from kasauti.market_data import eligible
from kasauti.strategy.base import MarketView, Weights
from kasauti.tax import add_months

# Enough market days to reach back one month, with room for special sessions
DAYS_IN_MONTH = 23


@dataclass(frozen=True, slots=True)
class Momentum:
    """Decides at the close of a month's first market day, so it trades on the second.

    The month's last day cannot be known from past prices alone.
    """

    rebalance_months: int  # 3 is January, April, July and October
    holdings: int
    trend_filter: bool  # Stay in cash while the market is below its average
    universe_size: int
    lookback_months: tuple[int, ...]
    trend_days: int

    def __call__(self, view: MarketView) -> Weights | None:
        starting = view.portfolio.starting
        if not (starting or view.is_new_month):
            return None
        if self.trend_filter and not view.market_is_rising(self.trend_days):
            return {}
        scheduled = (view.day.month - 1) % self.rebalance_months == 0
        # With nothing held, such as after a falling market, there is no reason to
        # wait for the next scheduled month.
        if starting or scheduled or not view.portfolio.holdings:
            return self._choose(view)
        return None

    def _choose(self, view: MarketView) -> Weights:
        """Equal weights in the best stocks whose shares fit in one slot."""
        names = eligible(view.universe())[: self.universe_size]
        prices = view.prices((max(self.lookback_months) + 1) * DAYS_IN_MONTH).filter(
            pl.col("security_id").is_in(names)
        )
        ranked = momentum_scores(prices, view.day, self.lookback_months)
        today = prices.filter(pl.col("date") == view.day)
        price = dict(today.select("security_id", "close").iter_rows())
        slot = view.portfolio.to_invest / self.holdings
        fits = [n for n in ranked["security_id"] if Decimal(str(price[n])) <= slot]
        return dict.fromkeys(fits[: self.holdings], 1 / self.holdings)


def momentum_scores(
    prices: pl.DataFrame, day: date, lookback_months: tuple[int, ...]
) -> pl.DataFrame:
    """Score each stock, best first: security_id and score.

    For each lookback, take the return with dividends divided by volatility, then
    measure how far that is from the average stock, in standard deviations. The
    score is the average of these. Volatility is the standard deviation of daily
    returns over the longest lookback. Stocks without a price that far back, or
    whose price never moved, are left out.
    """
    level = pl.col("total_return")
    ordered = prices.sort("security_id", "date")
    since = add_months(day, -max(lookback_months))
    ratios = (
        ordered.with_columns(move=level.log().diff().over("security_id"))
        .group_by("security_id")
        .agg(
            pl.col("move").filter(pl.col("date") > since).std().alias("volatility"),
            *(
                (
                    level.last()
                    / level.filter(pl.col("date") <= add_months(day, -months)).last()
                    - 1
                ).alias(f"{months}")
                for months in lookback_months
            ),
        )
        .drop_nulls()
        .filter(pl.col("volatility") > 0)
    )
    columns = [pl.col(f"{months}") / pl.col("volatility") for months in lookback_months]
    scores = ratios.with_columns(columns).select(
        "security_id",
        score=pl.mean_horizontal(_standard(f"{m}") for m in lookback_months),
    )
    # The id settles ties, so the order is always the same.
    return scores.sort(-pl.col("score"), "security_id")


def _standard(column: str) -> pl.Expr:
    """Distance from the average, in standard deviations. Zero if all are equal."""
    values = pl.col(column)
    spread = values.std().fill_null(0)
    return pl.when(spread > 0).then((values - values.mean()) / spread).otherwise(0.0)


class MomentumGrid(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rebalance_months: tuple[PositiveInt, ...] = Field(min_length=1)
    holdings: tuple[PositiveInt, ...] = Field(min_length=1)
    trend_filter: tuple[bool, ...] = Field(min_length=1)


class MomentumConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    universe_size: PositiveInt
    lookback_months: tuple[PositiveInt, ...] = Field(min_length=1)
    trend_days: PositiveInt
    grid: MomentumGrid

    def variations(self) -> list[Momentum]:
        """Every combination in the grid."""
        grid = self.grid
        return [
            Momentum(*chosen, self.universe_size, self.lookback_months, self.trend_days)
            for chosen in product(
                grid.rebalance_months, grid.holdings, grid.trend_filter
            )
        ]


class StrategyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    momentum: MomentumConfig
