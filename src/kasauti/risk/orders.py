"""Turn target weights into whole-share orders."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

from kasauti.costs import Side


@dataclass(frozen=True, slots=True)
class Order:
    security_id: str
    side: Side
    quantity: int


def check_weights(weights: Mapping[str, float]) -> None:
    """Refuse short positions, leverage and nonsense."""
    if any(not isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("every weight must be a number of at least zero")
    if (total := sum(weights.values())) > 1 + 1e-9:
        raise ValueError(f"weights add up to {total:.4f}, which needs leverage")


def orders_for(
    weights: Mapping[str, float],
    holdings: Mapping[str, int],
    prices: Mapping[str, Decimal],
    value: Decimal,
    exposure: Decimal,
) -> list[Order]:
    """Return the orders that move the holdings to the weights, sales first.

    Prices are raw closes, and value is the whole portfolio after tax owed.
    Quantities are rounded down. Buys are in the order of the weights.
    """
    check_weights(weights)
    invest = value * exposure
    wanted = {
        name: int(invest * Decimal(str(weight)) / prices[name])
        for name, weight in weights.items()
    }
    changes = {name: wanted.get(name, 0) - held for name, held in holdings.items()}
    changes = {name: n - holdings.get(name, 0) for name, n in wanted.items()} | changes
    sales = [Order(name, Side.SELL, -n) for name, n in changes.items() if n < 0]
    buys = [
        Order(name, Side.BUY, changes[name]) for name in wanted if changes[name] > 0
    ]
    return sales + buys


def orders_to_rescale(
    weights: Mapping[str, float],
    holdings: Mapping[str, int],
    prices: Mapping[str, Decimal],
    value: Decimal,
    exposure: Decimal,
    *,
    reduce: bool,
) -> list[Order]:
    """Return orders for a change in exposure between rebalances.

    A cut only sells. A return to full exposure only adds to what is still
    held, because the weights may be old. Either way, holdings that should
    already be gone are sold.
    """
    orders = orders_for(weights, holdings, prices, value, exposure)
    if reduce:
        return [order for order in orders if order.side is Side.SELL]
    return [
        order
        for order in orders
        if (order.side is Side.BUY and order.security_id in holdings)
        or (order.side is Side.SELL and order.security_id not in weights)
    ]
