"""Look up one stock's prices on one day."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from statistics import median

import polars as pl


@dataclass(frozen=True, slots=True)
class Bar:
    day: date
    symbol: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    turnover: float
    last_close: Decimal | None  # The close before, in this day's units


class Bars:
    """Prices by stock and day, read from the table only when first needed."""

    def __init__(self, prices: pl.DataFrame) -> None:
        self._prices = prices.sort("security_id", "date")
        spans = self._prices.group_by("security_id", maintain_order=True).len()
        ends = spans["len"].cum_sum().to_list()
        self._spans = {
            name: (end - length, length)
            for name, length, end in zip(
                spans["security_id"], spans["len"], ends, strict=True
            )
        }
        self._read: dict[str, dict[date, Bar]] = {}

    def get(self, security_id: str, day: date) -> Bar | None:
        return self._stock(security_id).get(day)

    def last_day(self, security_id: str) -> date:
        return next(reversed(self._stock(security_id)))

    def last_on_or_before(self, security_id: str, day: date) -> Bar:
        stock = self._stock(security_id)
        return stock[max(known for known in stock if known <= day)]

    def usual_turnover(self, security_id: str, days: list[date]) -> float:
        """Median traded value on those of the days when the stock traded."""
        stock = self._stock(security_id)
        traded = [bar.turnover for day in days if (bar := stock.get(day))]
        return median(traded) if traded else 0.0

    def _stock(self, security_id: str) -> dict[date, Bar]:
        if security_id not in self._read:
            if security_id not in self._spans:
                raise KeyError(f"no prices for {security_id}")
            rows = self._prices.slice(*self._spans[security_id]).with_columns(
                last_close=pl.col("adj_close").shift() / pl.col("adj_factor")
            )
            self._read[security_id] = {
                row["date"]: Bar(
                    row["date"],
                    row["symbol"],
                    *(Decimal(str(row[c])) for c in ("open", "high", "low", "close")),
                    row["turnover"],
                    None
                    if row["last_close"] is None
                    else Decimal(str(row["last_close"])),
                )
                for row in rows.iter_rows(named=True)
            }
        return self._read[security_id]
