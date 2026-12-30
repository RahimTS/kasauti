"""Keep one account's cash, holdings and tax. Every rupee moved is an entry."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction

from kasauti.costs import CostConfig, Side, Trade, costs_for_trades
from kasauti.tax import (
    CarriedLoss,
    LotBook,
    RealisedGain,
    TaxConfig,
    financial_year,
    tax_for_year,
)

ZERO = Decimal(0)


class InsufficientCashError(ValueError):
    """The account does not hold enough cash. Nothing was changed."""


class EntryKind(StrEnum):
    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    BUY = "buy"
    SELL = "sell"
    DIVIDEND = "dividend"
    RIGHTS = "rights sold"
    DEMERGER = "demerger"
    PART_SHARES = "part shares"
    CLOSED = "holding closed"  # Merged, delisted or worthless
    TAX = "tax"


@dataclass(frozen=True, slots=True)
class Entry:
    day: date
    kind: EntryKind
    amount: Decimal  # Change in cash
    security_id: str | None = None
    quantity: int = 0
    charges: Decimal = ZERO  # Already taken off the amount


class Ledger:
    """One account. Record everything in date order.

    On an ex-date, record corporate actions before that day's trades. All prices
    are raw. Trade prices must include slippage.
    """

    def __init__(self, costs: CostConfig, tax: TaxConfig) -> None:
        self._costs = costs
        self._tax = tax
        self._book = LotBook()
        self._cash = ZERO
        self._holdings: dict[str, int] = {}
        self._entries: list[Entry] = []
        self._today: date | None = None
        # By financial year, for years whose tax is not settled
        self._gains: defaultdict[int, list[RealisedGain]] = defaultdict(list)
        self._dividends: defaultdict[int, Decimal] = defaultdict(lambda: ZERO)
        self._losses: tuple[CarriedLoss, ...] = ()
        self._unsettled_from: int | None = None

    @property
    def cash(self) -> Decimal:
        return self._cash

    @property
    def holdings(self) -> dict[str, int]:
        """Shares held, by security_id."""
        return dict(self._holdings)

    @property
    def entries(self) -> tuple[Entry, ...]:
        return tuple(self._entries)

    def deposit(self, day: date, amount: Decimal) -> None:
        if amount <= 0:
            raise ValueError("a deposit must be above zero")
        self._move_to(day)
        self._add(Entry(day, EntryKind.DEPOSIT, amount))

    def withdraw(self, day: date, amount: Decimal) -> None:
        if amount <= 0:
            raise ValueError("a withdrawal must be above zero")
        self._need(amount)
        self._move_to(day)
        self._add(Entry(day, EntryKind.WITHDRAWAL, -amount))

    def trade(self, trades: Sequence[Trade]) -> None:
        """Record all of one day's trades, in order. All succeed or none do."""
        if not trades:
            return
        [day, *others] = {trade.date for trade in trades}
        if others:
            raise ValueError("record one day's trades at a time")
        costs = costs_for_trades(trades, self._costs)
        amounts = []
        cash, held = self._cash, dict(self._holdings)
        for trade, cost in zip(trades, costs, strict=True):
            sign = 1 if trade.side is Side.SELL else -1
            amounts.append(sign * trade.value - cost.charges)
            cash += amounts[-1]
            left = held.get(trade.security_id, 0) - sign * trade.quantity
            held[trade.security_id] = left
            if left < 0:
                raise ValueError(f"{trade.security_id}: selling more than is held")
            if cash < 0:
                raise InsufficientCashError(f"trades on {day} need {-cash:.2f} more")
        self._move_to(day)
        for trade, cost, amount in zip(trades, costs, amounts, strict=True):
            self._realise(self._book.record(trade, cost))
            kind = EntryKind.SELL if trade.side is Side.SELL else EntryKind.BUY
            self._add(
                Entry(
                    day, kind, amount, trade.security_id, trade.quantity, cost.charges
                )
            )

    def dividend(self, day: date, security_id: str, per_share: Decimal) -> None:
        """Credit a dividend on the ex-date. In reality it is paid weeks later."""
        if per_share <= 0:
            raise ValueError("a dividend must be above zero")
        quantity = self._start(day, security_id)
        if quantity:
            amount = per_share * quantity
            self._dividends[financial_year(day)] += amount
            self._add(Entry(day, EntryKind.DIVIDEND, amount, security_id, quantity))

    def split(
        self,
        day: date,
        security_id: str,
        *,
        new_shares: int,
        old_shares: int,
        price: Decimal,
    ) -> None:
        """Split or consolidate. Part shares are paid at price, after the split."""
        if self._start(day, security_id):
            gains = self._book.split(
                security_id,
                day,
                new_shares=new_shares,
                old_shares=old_shares,
                price=price,
            )
            self._credit(day, EntryKind.PART_SHARES, security_id, gains)

    def bonus(
        self,
        day: date,
        security_id: str,
        *,
        bonus_shares: int,
        held_shares: int,
        price: Decimal,
    ) -> None:
        """Add bonus shares. A part share is paid at price, after the bonus."""
        quantity = self._start(day, security_id)
        if not quantity:
            return
        self._book.bonus(
            security_id, day, bonus_shares=bonus_shares, held_shares=held_shares
        )
        left = quantity * bonus_shares % held_shares
        proceeds = price * left / held_shares
        gains = [_free_gain(security_id, day, proceeds)] if left else []
        self._credit(day, EntryKind.PART_SHARES, security_id, gains)

    def rights(
        self, day: date, security_id: str, *, last_close: Decimal, factor: Fraction
    ) -> None:
        """Sell the right to buy new shares, for the value the price lost."""
        if not 0 < factor <= 1:
            raise ValueError("a rights factor must be above 0 and at most 1")
        quantity = self._start(day, security_id)
        if quantity and factor < 1:
            lost = 1 - factor
            value = quantity * last_close * lost.numerator / lost.denominator
            gains = [_free_gain(security_id, day, value)]
            self._credit(day, EntryKind.RIGHTS, security_id, gains)

    def demerger(
        self, day: date, security_id: str, *, last_close: Decimal, price: Decimal
    ) -> None:
        """Sell the demerged business for the value the price lost. An estimate."""
        if last_close <= 0 or price <= 0:
            raise ValueError("prices must be above zero")
        if self._start(day, security_id) and price < last_close:
            gains = self._book.spin_off(
                security_id,
                day,
                per_share=last_close - price,
                part=1 - Fraction(price) / Fraction(last_close),
            )
            self._credit(day, EntryKind.DEMERGER, security_id, gains)

    def close(self, day: date, security_id: str, price: Decimal) -> None:
        """End a holding that no longer trades. The price may be zero."""
        quantity = self._start(day, security_id)
        if quantity:
            gains = self._book.close(security_id, day, price)
            self._credit(day, EntryKind.CLOSED, security_id, gains, quantity)

    def set_fair_values(self, day: date, prices: Mapping[str, Decimal]) -> None:
        """Give the day's highest prices, at the end of the grandfathering date."""
        self._move_to(day)
        self._book.set_fair_values(prices)

    def tax_owed(self) -> Decimal:
        """Tax on everything realised so far, for years not yet settled."""
        if self._today is None or self._unsettled_from is None:
            return ZERO
        owed, losses = ZERO, self._losses
        for year in range(self._unsettled_from, financial_year(self._today) + 1):
            due, losses = self._year_tax(year, losses)
            owed += due
        return owed

    def settle_tax(self, day: date) -> Decimal:
        """Pay the tax for every finished financial year, and return the amount."""
        self._check_day(day)
        if self._unsettled_from is None:
            return ZERO
        due, losses = ZERO, self._losses
        finished = range(self._unsettled_from, financial_year(day))
        for year in finished:
            year_due, losses = self._year_tax(year, losses)
            due += year_due
        self._need(due)
        self._move_to(day)
        self._losses = losses
        self._unsettled_from = financial_year(day)
        for year in finished:
            self._gains.pop(year, None)
            self._dividends.pop(year, None)
        if due:
            self._add(Entry(day, EntryKind.TAX, -due))
        return due

    def value(self, prices: Mapping[str, Decimal]) -> Decimal:
        """Cash and holdings, less tax owed. Unrealised gains are not taxed."""
        shares = sum((prices[s] * n for s, n in self._holdings.items()), ZERO)
        return self._cash + shares - self.tax_owed()

    def _year_tax(
        self, year: int, losses: tuple[CarriedLoss, ...]
    ) -> tuple[Decimal, tuple[CarriedLoss, ...]]:
        summary = tax_for_year(self._gains.get(year, ()), year, self._tax, losses)
        dividends = self._dividends.get(year, ZERO)
        due = summary.total + self._tax.dividend_tax(dividends, year)
        return due, summary.carried_forward

    def _start(self, day: date, security_id: str) -> int:
        """Begin a corporate action, and return the shares held before it."""
        self._move_to(day)
        return self._holdings.get(security_id, 0)

    def _credit(
        self,
        day: date,
        kind: EntryKind,
        security_id: str,
        gains: list[RealisedGain],
        quantity: int = 0,
    ) -> None:
        self._realise(gains)
        self._refresh(security_id)
        if gains:
            amount = sum((gain.proceeds for gain in gains), ZERO)
            self._add(Entry(day, kind, amount, security_id, quantity))

    def _realise(self, gains: list[RealisedGain]) -> None:
        for gain in gains:
            self._gains[financial_year(gain.sold)].append(gain)

    def _add(self, entry: Entry) -> None:
        self._entries.append(entry)
        self._cash += entry.amount
        if entry.security_id:
            self._refresh(entry.security_id)

    def _refresh(self, security_id: str) -> None:
        if quantity := self._book.quantity(security_id):
            self._holdings[security_id] = quantity
        else:
            self._holdings.pop(security_id, None)

    def _need(self, amount: Decimal) -> None:
        if amount > self._cash:
            raise InsufficientCashError(
                f"{amount:.2f} is needed, but only {self._cash:.2f} is held"
            )

    def _check_day(self, day: date) -> None:
        if self._today and day < self._today:
            raise ValueError(f"{day} is before the last entry, {self._today}")

    def _move_to(self, day: date) -> None:
        self._check_day(day)
        self._today = day
        if self._unsettled_from is None:
            self._unsettled_from = financial_year(day)


def _free_gain(security_id: str, day: date, proceeds: Decimal) -> RealisedGain:
    """A short-term gain on something that cost nothing."""
    return RealisedGain(security_id, day, day, 0, proceeds, ZERO)
