"""The only market data a strategy may use: what was known at the close of a day."""

from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

import polars as pl

from kasauti.market_data import build_universe
from kasauti.market_data.adjust import add_total_return
from kasauti.market_data.models import CorporateAction, UniverseRules

# Share of the portfolio for each security_id, most wanted first. What is left
# stays in cash.
type Weights = Mapping[str, float]
# Called after every close. None means no change.
type Strategy = Callable[[MarketView], Weights | None]

ADJUSTED = ("adj_open", "adj_high", "adj_low", "adj_close", "total_return")


@dataclass(frozen=True, slots=True)
class Portfolio:
    """The strategy's own account at the close, before its new targets."""

    to_invest: Decimal = Decimal(0)  # After tax owed and any cut for a drawdown
    holdings: Mapping[str, int] = field(default_factory=dict)
    starting: bool = False  # The first day, or the first after a stop


@dataclass(frozen=True, slots=True)
class MarketHistory:
    """All prices in date order, with where each market day ends."""

    prices: pl.DataFrame
    events: pl.DataFrame
    days: list[date]
    ends: list[int]
    index: dict[date, float]  # The market index, if there is one

    @classmethod
    def build(
        cls,
        prices: pl.DataFrame,
        events: pl.DataFrame,
        actions: Mapping[str, list[CorporateAction]] | None = None,
        index: pl.DataFrame | None = None,
    ) -> "MarketHistory":
        ordered = add_total_return(prices, actions or {}).sort("date", "security_id")
        counts = ordered.group_by("date", maintain_order=True).len()
        return cls(
            ordered,
            events,
            counts["date"].to_list(),
            counts["len"].cum_sum().to_list(),
            {} if index is None else dict(index.select("date", "level").iter_rows()),
        )


class MarketView:
    """The market at the close of one day. Later data cannot be reached."""

    __slots__ = ("_history", "_position", "_rules", "portfolio")

    def __init__(
        self,
        history: MarketHistory,
        day: date,
        rules: UniverseRules,
        portfolio: Portfolio | None = None,
    ) -> None:
        self.portfolio = portfolio or Portfolio()
        self._history = history
        self._position = bisect_right(history.days, day) - 1
        self._rules = rules
        if self._position < 0 or history.days[self._position] != day:
            raise ValueError(f"no prices for {day}")

    @property
    def day(self) -> date:
        return self._history.days[self._position]

    @property
    def days(self) -> list[date]:
        """Market days up to today."""
        return self._history.days[: self._position + 1]

    def prices(self, days: int) -> pl.DataFrame:
        """Prices for the last few market days.

        The adjusted columns are in today's units. The stored ones also reflect
        later splits, which nobody knew about yet. total_return is the adjusted
        close with every dividend so far reinvested, so only its changes matter.
        """
        latest = pl.col("adj_factor").sort_by("date").last().over("security_id")
        return (
            self._slice(days)
            .with_columns(_latest=latest)
            .with_columns(
                *(pl.col(name) / pl.col("_latest") for name in ADJUSTED),
                pl.col("adj_volume") * pl.col("_latest"),
                pl.col("adj_factor") / pl.col("_latest"),
            )
            .drop("_latest")
        )

    def universe(self) -> pl.DataFrame:
        """Stocks that may be bought, and why others may not."""
        prices = self._slice(self._rules.history_days)
        return build_universe(prices, self._history.events, self.day, self._rules)

    @property
    def is_new_month(self) -> bool:
        """Whether this is a month's first market day."""
        days, today = self._history.days, self._position
        return today > 0 and days[today - 1].month != days[today].month

    def market_is_rising(self, days: int) -> bool:
        """Whether the market index is at or above its average over these days."""
        levels = self.index_levels(days)
        return levels[-1] >= sum(levels) / len(levels)

    def index_levels(self, days: int) -> list[float]:
        """The market index, dividends included, for the last few market days.

        Raises ValueError if any of them is missing.
        """
        first = self._position + 1 - days
        if days <= 0 or first < 0:
            raise ValueError(f"{self.day} does not have {days} market days of history")
        asked = self._history.days[first : self._position + 1]
        index = self._history.index
        if missing := [day for day in asked if day not in index]:
            raise ValueError(f"the market index has no level for {missing[0]}")
        return [index[day] for day in asked]

    def _slice(self, days: int) -> pl.DataFrame:
        if days <= 0:
            raise ValueError("ask for at least one day")
        ends, first = self._history.ends, self._position - days
        start = ends[first] if first >= 0 else 0
        return self._history.prices.slice(start, ends[self._position] - start)
