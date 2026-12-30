"""Trading charges and slippage. Shared by backtest, paper and live trading."""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from kasauti.costs.models import CostBreakdown, CostConfig, Side, Trade

ZERO = Decimal(0)
HUNDRED = Decimal(100)
CRORE = Decimal(10_000_000)


def trade_costs(
    trade: Trade, config: CostConfig, *, dp_already_charged: bool = False
) -> CostBreakdown:
    """Cost one trade.

    Set dp_already_charged if this stock was already sold earlier the same day.
    """
    rates = config.rates_on(trade.date)
    value = trade.value
    brokerage = value * rates.brokerage_pct / HUNDRED
    exchange = value * rates.exchange_pct / HUNDRED
    sebi = value * rates.sebi_per_crore / CRORE
    is_buy = trade.side is Side.BUY
    stamp_pct = rates.stamp_duty_pct if is_buy else rates.stamp_duty_sell_pct
    return CostBreakdown(
        brokerage=brokerage,
        stt=value * rates.stt_pct / HUNDRED,
        exchange=exchange,
        sebi=sebi,
        stamp_duty=value * stamp_pct / HUNDRED,
        gst=(brokerage + exchange + sebi) * rates.gst_pct / HUNDRED,
        dp_charge=ZERO if is_buy or dp_already_charged else rates.dp_charge,
        slippage=value * config.slippage.pct_per_side / HUNDRED,
    )


def costs_for_trades(
    trades: Sequence[Trade], config: CostConfig
) -> list[CostBreakdown]:
    """Cost trades in order, with one DP charge per stock sold per day.

    Pass all of a day's trades together, or the DP charge is counted twice.
    Raises if a stock is bought and sold on one day: that is intraday trading,
    which has different rates and is out of scope.
    """
    sides: dict[tuple[date, str], Side] = {}
    costs = []
    for trade in trades:
        key = (trade.date, trade.security_id)
        earlier = sides.get(key)
        if earlier not in (None, trade.side):
            raise ValueError(
                f"{trade.security_id} was bought and sold on {trade.date}; "
                "only delivery trades are supported"
            )
        sides[key] = trade.side
        costs.append(
            trade_costs(trade, config, dp_already_charged=earlier is Side.SELL)
        )
    return costs
