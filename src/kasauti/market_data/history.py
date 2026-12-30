"""Follow each stock through changes of symbol and ISIN.

Each row is linked to a stock by the first rule that applies:

1. The ISIN is already known.
2. You confirmed the rename in the config.
3. The symbol is known, and the ISIN is new but from the same issuer.
4. The symbol is known, and an ISIN is missing on either side. This only holds
   over a short gap, because symbols are reused.

Anything else starts a new stock. If it looks like an existing one, that is
reported for you to confirm, never linked by guesswork.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from itertools import groupby
from operator import itemgetter

import polars as pl

from kasauti.market_data.models import HistoryRules, Issue, Severity

SPAN_SCHEMA = pl.Schema(
    {
        "security_id": pl.String,
        "symbol": pl.String,
        "isin": pl.String,
        "first_date": pl.Date,
        "last_date": pl.Date,
    }
)

type Row = tuple[date, str, str | None, float, float]


def issuer(isin: str) -> str:
    """Return the part of an ISIN that identifies the company."""
    return isin[:7]


@dataclass(frozen=True, slots=True)
class StockHistory:
    """Which stock each symbol and ISIN belonged to, and when.

    A security_id is only fixed within one data version: adding older files can
    change it. Do not use it as a lasting key, such as in the trade journal.
    """

    spans: pl.DataFrame  # SPAN_SCHEMA: one row per period of unchanged names
    issues: list[Issue]

    def add_ids(self, prices: pl.DataFrame) -> pl.DataFrame:
        """Add a security_id column to prices the history was built from."""
        key = pl.col("isin").fill_null("").alias("_isin")
        spans = self.spans.select(
            "security_id", "symbol", key, pl.col("first_date").alias("_first")
        ).sort("_first")
        return (
            prices.with_columns(key)
            .sort("date", "symbol", "series")
            .join_asof(
                spans,
                left_on="date",
                right_on="_first",
                by=["symbol", "_isin"],
                check_sortedness=False,  # Both sides are sorted just above
            )
            .drop("_isin", "_first", strict=False)
        )


@dataclass(slots=True)
class _Stock:
    security_id: str
    symbol: str
    isin: str | None
    span_start: date
    last_date: date
    last_close: float


@dataclass(slots=True)
class _Tracker:
    rules: HistoryRules
    stocks: list[_Stock] = field(default_factory=list)
    by_isin: dict[str, _Stock] = field(default_factory=dict)
    by_symbol: dict[str, _Stock] = field(default_factory=dict)
    by_issuer: defaultdict[str, list[_Stock]] = field(
        default_factory=lambda: defaultdict(list)
    )
    spans: list[tuple[str, str, str | None, date, date]] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    # A suggestion is dropped if the older stock turns out to trade again.
    suggestions: list[tuple[_Stock, date, Issue]] = field(default_factory=list)

    def add_day(self, day: date, rows: Iterable[Row]) -> None:
        # Known ISINs go first, so a reused symbol cannot take over a stock
        # that is trading under a new symbol the same day.
        current, earlier, unknown = [], [], []
        for row in rows:
            stock = self.by_isin.get(row[2]) if row[2] else None
            if stock is None:
                unknown.append(row)
            elif stock.isin == row[2]:
                current.append((stock, row))
            else:
                earlier.append((stock, row))
        for stock, row in current + earlier:
            repeat = (row[1], row[2]) == (stock.symbol, stock.isin)
            if stock.last_date < day or repeat:
                self._extend(stock, row)
            else:
                self._separate(stock, row)
        started = []
        for row in unknown:
            stock = self._find_by_symbol(row)
            if stock:
                self._extend(stock, row)
            else:
                started.append((self._start(row), row))
        for stock, row in started:
            self._suggest(stock, row)

    def _find_by_symbol(self, row: Row) -> _Stock | None:
        day, symbol, isin, _, _ = row
        for rename in self.rules.confirmed_renames:
            if rename.date == day and rename.new_symbol == symbol:
                stock = self.by_symbol.get(rename.old_symbol)
                if stock is None or stock.last_date >= day:
                    raise ValueError(
                        f"confirmed rename {rename.old_symbol} to {symbol} on {day}: "
                        f"{rename.old_symbol} was not a stock that had stopped trading"
                    )
                return stock

        stock = self.by_symbol.get(symbol)
        if stock is None or stock.last_date >= day:
            return None
        if isin and stock.isin:
            if issuer(isin) == issuer(stock.isin):
                return stock
            self._report(
                Severity.WARNING,
                "symbol_reused",
                f"ISIN changed from {stock.isin} to {isin}, a different issuer, so "
                "this was treated as a new stock",
                day,
                symbol,
            )
            return None
        gap = (day - stock.last_date).days
        if gap <= self.rules.max_gap_without_isin_days:
            return stock
        self._report(
            Severity.WARNING,
            "long_gap",
            f"last traded on {stock.last_date} and has no ISIN to prove it is the "
            "same company, so this was treated as a new stock",
            day,
            symbol,
        )
        return None

    def _extend(self, stock: _Stock, row: Row) -> None:
        day, symbol, isin, close, _ = row
        if symbol != stock.symbol or isin != stock.isin:
            self._close_span(stock)
            if symbol != stock.symbol:
                self._report(
                    Severity.INFO,
                    "symbol_changed",
                    f"was {stock.symbol} until {stock.last_date}",
                    day,
                    symbol,
                )
            if isin and stock.isin and isin != stock.isin:
                self._report(
                    Severity.INFO,
                    "isin_changed",
                    f"ISIN was {stock.isin} until {stock.last_date}, now {isin}",
                    day,
                    symbol,
                )
            stock.symbol, stock.isin, stock.span_start = symbol, isin, day
            self._index(stock)
        stock.last_date, stock.last_close = day, close

    def _separate(self, stock: _Stock, row: Row) -> None:
        """Start a new stock for a row whose stock already traded today."""
        day, symbol, isin, _, _ = row
        self._report(
            Severity.ERROR,
            "history_conflict",
            f"{isin} was linked to {stock.symbol} ({stock.isin}), but both trade on "
            "this day, so it was treated as a new stock from here on. Check the "
            "earlier link",
            day,
            symbol,
        )
        new = self._start(row)
        if isin and isin != stock.isin:
            self.by_isin[isin] = new

    def _start(self, row: Row) -> _Stock:
        day, symbol, isin, close, _ = row
        security_id = isin or f"{symbol}:{day}"
        if isin in self.by_isin:
            security_id = f"{isin}:{symbol}:{day}"
        stock = _Stock(security_id, symbol, isin, day, day, close)
        self.stocks.append(stock)
        self._index(stock)
        return stock

    def _index(self, stock: _Stock) -> None:
        self.by_symbol[stock.symbol] = stock
        if stock.isin and stock.isin not in self.by_isin:
            self.by_isin[stock.isin] = stock
            self.by_issuer[issuer(stock.isin)].append(stock)

    def _suggest(self, new: _Stock, row: Row) -> None:
        """Report older stocks that this new one may be a continuation of."""
        day, symbol, isin, _, prev_close = row
        same_issuer = self.by_issuer[issuer(isin)] if isin else []
        for old in self.stocks:
            if old is new or old.last_date >= day:
                continue
            if any(old is other for other in same_issuer):
                reason = "it has the same issuer"
            elif (
                old.last_close == prev_close
                and (day - old.last_date).days <= self.rules.rename_window_days
            ):
                reason = f"its previous close matches, {prev_close}"
            else:
                continue
            issue = Issue(
                severity=Severity.WARNING,
                check="possible_rename",
                detail=f"may be {old.symbol}, last traded on {old.last_date}: {reason}",
                day=day,
                symbol=symbol,
            )
            self.suggestions.append((old, day, issue))

    def _close_span(self, stock: _Stock) -> None:
        self.spans.append(
            (
                stock.security_id,
                stock.symbol,
                stock.isin,
                stock.span_start,
                stock.last_date,
            )
        )

    def _report(
        self, severity: Severity, check: str, detail: str, day: date, symbol: str
    ) -> None:
        self.issues.append(
            Issue(severity=severity, check=check, detail=detail, day=day, symbol=symbol)
        )

    def finish(self) -> StockHistory:
        for stock in self.stocks:
            self._close_span(stock)
        # An older stock that traded again was not renamed.
        self.issues += [
            issue for old, day, issue in self.suggestions if old.last_date < day
        ]
        self.issues.sort(key=lambda issue: (issue.day, issue.symbol, issue.check))
        spans = pl.DataFrame(self.spans, schema=SPAN_SCHEMA, orient="row")
        return StockHistory(spans.sort("security_id", "first_date"), self.issues)


def build_history(prices: pl.DataFrame, rules: HistoryRules) -> StockHistory:
    """Link every row of the stored prices to a stock."""
    tracker = _Tracker(rules)
    rows = prices.select("date", "symbol", "isin", "close", "prev_close").sort(
        "date", "symbol"
    )
    for day, group in groupby(rows.iter_rows(), key=itemgetter(0)):
        tracker.add_day(day, group)
    return tracker.finish()
