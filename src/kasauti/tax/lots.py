"""Match sales to purchases, first in first out."""

from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction

from kasauti.costs import CostBreakdown, Side, Trade
from kasauti.tax.models import Lot, RealisedGain

ZERO = Decimal(0)


def deductible_charges(costs: CostBreakdown) -> Decimal:
    """Charges that reduce a gain: all but STT. Slippage is not a charge."""
    return costs.charges - costs.stt


def _take(lot: Lot, part: Fraction) -> tuple[Decimal, Decimal | None]:
    """Remove part of a lot's cost and fair value, and return what was removed."""
    cost = lot.cost * part.numerator / part.denominator
    lot.cost -= cost
    if lot.fair_value is None:
        return cost, None
    fair_value = lot.fair_value * part.numerator / part.denominator
    lot.fair_value -= fair_value
    return cost, fair_value


class LotBook:
    """Open lots for every stock.

    Record events in date order. On an ex-date, apply the split or bonus before
    that day's trades. Trade prices must be the actual fill prices.
    """

    def __init__(self) -> None:
        self._lots: defaultdict[str, deque[Lot]] = defaultdict(deque)
        self._latest: dict[str, date] = {}

    def quantity(self, security_id: str) -> int:
        return sum(lot.quantity for lot in self._lots.get(security_id, ()))

    def lots(self, security_id: str) -> list[Lot]:
        """Return copies of the open lots, oldest first."""
        return [replace(lot) for lot in self._lots.get(security_id, ())]

    def record(self, trade: Trade, costs: CostBreakdown) -> list[RealisedGain]:
        """Record a trade and return any gains it realises."""
        self._check_order(trade.security_id, trade.date)
        charges = deductible_charges(costs)
        if trade.side is Side.SELL:
            gains = self._sell(trade, trade.value - charges)
        else:
            lot = Lot(trade.date, trade.quantity, trade.value + charges)
            self._lots[trade.security_id].append(lot)
            gains = []
        self._latest[trade.security_id] = trade.date
        return gains

    def set_fair_values(self, prices: Mapping[str, Decimal]) -> None:
        """Note what every open lot is worth on the grandfathering date."""
        for security_id, price in prices.items():
            for lot in self._lots.get(security_id, ()):
                lot.fair_value = price * lot.quantity

    def split(
        self,
        security_id: str,
        ex_date: date,
        *,
        new_shares: int,
        old_shares: int,
        price: Decimal | None = None,
    ) -> list[RealisedGain]:
        """Turn every old_shares into new_shares. Cost and purchase date stay.

        Part shares are sold at price, the price of a new share, and returned
        as gains with a quantity of zero. Without a price they are refused.
        """
        self._check_order(security_id, ex_date)
        if new_shares <= 0 or old_shares <= 0:
            raise ValueError("a split ratio must be above zero")
        lots = self._lots.get(security_id, deque())
        if price is None and any(
            lot.quantity * new_shares % old_shares for lot in lots
        ):
            raise ValueError(
                f"{security_id}: a {new_shares}:{old_shares} split leaves "
                "part shares, which need a price"
            )
        gains = []
        for lot in lots:
            whole, left = divmod(lot.quantity * new_shares, old_shares)
            if left and price is not None:
                part = Fraction(left, lot.quantity * new_shares)
                part_cost, part_value = _take(lot, part)
                gains.append(
                    RealisedGain(
                        security_id=security_id,
                        acquired=lot.acquired,
                        sold=ex_date,
                        quantity=0,
                        proceeds=price * left / old_shares,
                        cost=part_cost,
                        fair_value=part_value,
                    )
                )
            lot.quantity = whole
        self._lots[security_id] = deque(lot for lot in lots if lot.quantity)
        self._latest[security_id] = ex_date
        return gains

    def spin_off(
        self, security_id: str, ex_date: date, *, per_share: Decimal, part: Fraction
    ) -> list[RealisedGain]:
        """Sell the part of each lot's value that a demerger moves elsewhere.

        That part of the cost goes with it. The purchase date is the original.
        """
        self._check_order(security_id, ex_date)
        if not 0 < part < 1 or per_share < 0:
            raise ValueError(
                "the part must be between 0 and 1, at a price of 0 or more"
            )
        gains = []
        for lot in self._lots.get(security_id, ()):
            cost, fair_value = _take(lot, part)
            gains.append(
                RealisedGain(
                    security_id=security_id,
                    acquired=lot.acquired,
                    sold=ex_date,
                    quantity=0,
                    proceeds=per_share * lot.quantity,
                    cost=cost,
                    fair_value=fair_value,
                )
            )
        self._latest[security_id] = ex_date
        return gains

    def close(self, security_id: str, day: date, price: Decimal) -> list[RealisedGain]:
        """End a holding with no market sale. The price is 0 if it is worthless."""
        self._check_order(security_id, day)
        if price < 0:
            raise ValueError("the price must not be below zero")
        gains = [
            RealisedGain(
                security_id=security_id,
                acquired=lot.acquired,
                sold=day,
                quantity=lot.quantity,
                proceeds=price * lot.quantity,
                cost=lot.cost,
                fair_value=lot.fair_value,
            )
            for lot in self._lots.pop(security_id, ())
        ]
        self._latest[security_id] = day
        return gains

    def bonus(
        self, security_id: str, ex_date: date, *, bonus_shares: int, held_shares: int
    ) -> int:
        """Add bonus shares at zero cost and return how many were added.

        They count as acquired on the ex-date, which is close to the allotment
        date. Part shares are left out; in reality they are paid in cash.
        """
        self._check_order(security_id, ex_date)
        if bonus_shares <= 0 or held_shares <= 0:
            raise ValueError("a bonus ratio must be above zero")
        added = self.quantity(security_id) * bonus_shares // held_shares
        if added:
            self._lots[security_id].append(Lot(ex_date, added, ZERO))
        self._latest[security_id] = ex_date
        return added

    def _check_order(self, security_id: str, day: date) -> None:
        latest = self._latest.get(security_id)
        if latest and day < latest:
            raise ValueError(f"{security_id}: {day} is before the last event, {latest}")

    def _sell(self, trade: Trade, proceeds: Decimal) -> list[RealisedGain]:
        held = self.quantity(trade.security_id)
        if trade.quantity > held:
            raise ValueError(
                f"{trade.security_id}: cannot sell {trade.quantity}, only {held} held"
            )
        lots = self._lots[trade.security_id]
        gains = []
        to_sell = trade.quantity
        while to_sell:
            lot = lots[0]
            quantity = min(to_sell, lot.quantity)
            # Whatever is left goes to the last part, so the parts sum exactly.
            cost, fair_value = _take(lot, Fraction(quantity, lot.quantity))
            part = proceeds * quantity / to_sell
            gains.append(
                RealisedGain(
                    security_id=trade.security_id,
                    acquired=lot.acquired,
                    sold=trade.date,
                    quantity=quantity,
                    proceeds=part,
                    cost=cost,
                    fair_value=fair_value,
                )
            )
            lot.quantity -= quantity
            proceeds -= part
            to_sell -= quantity
            if not lot.quantity:
                lots.popleft()
        return gains
