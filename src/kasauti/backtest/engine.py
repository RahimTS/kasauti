"""The daily loop.

Before the open: pay tax, then apply corporate actions. At the open: fill the
orders decided at the last close. At the close: value the portfolio, check the
drawdown limits, and ask the strategy for new targets.
"""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from decimal import ROUND_DOWN, ROUND_UP, Decimal

import polars as pl

from kasauti.backtest.bars import Bar, Bars
from kasauti.backtest.models import Fill, Note, Setup
from kasauti.costs import Side, Trade, trade_costs
from kasauti.ledger import Entry, Ledger
from kasauti.market_data import MarketData
from kasauti.market_data.actions import dividend_amount
from kasauti.market_data.models import ActionKind, CorporateAction
from kasauti.risk import DrawdownGuard, Order, orders_for, orders_to_rescale
from kasauti.strategy import MarketView, Portfolio, Strategy, Weights
from kasauti.strategy.base import MarketHistory
from kasauti.tax import add_months

DOUBTFUL = ["unexplained gap", "price mismatch"]  # Reasons in false_returns
PAISA = Decimal("0.01")
DAILY_SCHEMA = pl.Schema(
    {
        "date": pl.Date,
        "value": pl.Float64,  # Cash and shares, less tax owed
        "cash": pl.Float64,
        "tax_owed": pl.Float64,
        "holdings": pl.Int64,
        "exposure": pl.Float64,
        "drawdown": pl.Float64,
    }
)


@dataclass(frozen=True, slots=True)
class BacktestResult:
    daily: pl.DataFrame  # DAILY_SCHEMA
    entries: tuple[Entry, ...]
    fills: tuple[Fill, ...]
    notes: tuple[Note, ...]
    holdings: dict[str, int]
    stopped_on: tuple[date, ...]  # Days the stop limit was reached
    restarted_on: tuple[date, ...]
    value_if_sold: Decimal  # After selling everything at the end and paying all tax


@dataclass(slots=True)
class Pending:
    order: Order
    days_left: int | None  # None for sales, which are tried until done


def run_backtest(
    strategy: Strategy,
    data: MarketData,
    setup: Setup,
    *,
    first: date,
    last: date,
    cash: Decimal,
    unlock_holdout: bool = False,
) -> BacktestResult:
    """Run a strategy from the first day to the last, starting with cash.

    Raises HoldoutError if the last day is in the holdout, unless unlocked.
    """
    setup.backtest.check_holdout(last, unlocked=unlock_holdout)
    return _Run(strategy, data, setup, first, last, cash).run()


class _Run:
    def __init__(
        self,
        strategy: Strategy,
        data: MarketData,
        setup: Setup,
        first: date,
        last: date,
        cash: Decimal,
    ) -> None:
        # Nothing after the last day is kept, so nothing can use it by mistake.
        prices = data.prices.filter(pl.col("date") <= last)
        self._history = MarketHistory.build(
            prices,
            data.false_returns.filter(pl.col("date") <= last),
            data.actions,
            None if data.index is None else data.index.filter(pl.col("date") <= last),
        )
        self._days = [day for day in self._history.days if day >= first]
        if not self._days:
            raise ValueError(f"no prices from {first} to {last}")
        until = setup.tax.grandfathered_until
        self._fair_value_day = max(
            (day for day in self._history.days if until and day <= until), default=None
        )
        self._bars = Bars(prices)
        self._strategy = strategy
        self._setup = setup
        self._ledger = Ledger(setup.costs, setup.tax)
        self._ledger.deposit(self._days[0], cash)
        self._guard = DrawdownGuard(setup.risk)
        self._actions = self._by_market_day(data.actions)
        self._doubts = data.false_returns.filter(
            pl.col("reason").is_in(DOUBTFUL)
        ).rows_by_key("date")
        self._waiting: list[tuple[str, CorporateAction]] = []  # Need a price first
        self._marks: dict[str, Decimal] = {}  # Last close, in today's units
        self._idle: dict[str, int] = {}  # Market days since the last trade
        self._pending: list[Pending] = []
        self._weights: Weights = {}
        self._daily: list[tuple] = []
        self._fills: list[Fill] = []
        self._notes: list[Note] = []
        self._stopped_on: list[date] = []
        self._restarted_on: list[date] = []

    def run(self) -> BacktestResult:
        for day in self._days:
            self._ledger.settle_tax(day)
            self._apply_actions(day)
            self._note_doubts(day)
            self._fill_orders(day)
            self._mark(day)
            if day == self._fair_value_day:
                self._set_fair_values(day)
            self._close_ended(day)
            self._decide(day)
        return BacktestResult(
            pl.DataFrame(self._daily, schema=DAILY_SCHEMA, orient="row"),
            self._ledger.entries,
            tuple(self._fills),
            tuple(self._notes),
            self._ledger.holdings,
            tuple(self._stopped_on),
            tuple(self._restarted_on),
            self._value_if_sold(),
        )

    # Before the open

    def _by_market_day(
        self, actions: dict[str, list[CorporateAction]]
    ) -> dict[date, list[tuple[str, CorporateAction]]]:
        """Group events by the first market day on or after the ex-date."""
        by_ex_date = defaultdict(list)
        for security_id, events in actions.items():
            for event in events:
                by_ex_date[event.ex_date].append((security_id, event))
        grouped, dates = defaultdict(list), sorted(by_ex_date)
        days = iter(self._history.days)
        day = next(days)
        for ex_date in dates:
            while day < ex_date:
                if (following := next(days, None)) is None:
                    return grouped
                day = following
            grouped[day] += by_ex_date[ex_date]
        return grouped

    def _apply_actions(self, day: date) -> None:
        # Dividends first: they are paid on the shares held before a split.
        # Demergers last: what remains of the price drop is their value.
        order = {ActionKind.DIVIDEND: 0, ActionKind.DEMERGER: 2, ActionKind.SCHEME: 2}
        events = sorted(
            self._waiting + self._actions.get(day, []),
            key=lambda item: order.get(item[1].kind, 1),
        )
        self._waiting = []
        for security_id, event in events:
            if security_id in self._ledger.holdings:
                self._apply(day, security_id, event)
            if event.new_shares and event.old_shares:
                self._rescale_pending(security_id, event.new_shares, event.old_shares)

    def _apply(self, day: date, security_id: str, event: CorporateAction) -> None:
        last_close = self._marks[security_id]
        match event.kind:
            case ActionKind.DIVIDEND:
                if (amount := dividend_amount(event.text)) is None:
                    self._note(day, security_id, f"dividend not paid: {event.text}")
                else:
                    self._ledger.dividend(day, security_id, amount)
                    # The last price includes it, so another event must not
                    # count it again.
                    self._marks[security_id] = max(last_close - amount, PAISA)
            case ActionKind.SPLIT | ActionKind.BONUS if event.factor:
                new, old = event.new_shares or 1, event.old_shares or 1
                price = last_close * old / new
                if event.kind is ActionKind.SPLIT:
                    self._ledger.split(
                        day, security_id, new_shares=new, old_shares=old, price=price
                    )
                else:
                    self._ledger.bonus(
                        day,
                        security_id,
                        bonus_shares=new - old,
                        held_shares=old,
                        price=price,
                    )
                self._marks[security_id] = price
            case ActionKind.RIGHTS if event.factor:
                self._ledger.rights(
                    day, security_id, last_close=last_close, factor=event.factor
                )
                factor = event.factor
                self._marks[security_id] = (
                    last_close * factor.numerator / factor.denominator
                )
            case ActionKind.DEMERGER | ActionKind.SCHEME:
                if (bar := self._bars.get(security_id, day)) is None:
                    self._waiting.append((security_id, event))
                    return
                price = self._price_after_demerger(bar, last_close)
                least = Decimal(str(self._setup.backtest.scheme_drop_pct)) / 100
                if event.kind is ActionKind.SCHEME and price > last_close * (1 - least):
                    self._note(day, security_id, f"not applied: {event.text}")
                    return
                self._ledger.demerger(
                    day, security_id, last_close=last_close, price=price
                )
                self._note(
                    day,
                    security_id,
                    f"demerger valued from {last_close:.2f} to {price}",
                )
                self._marks[security_id] = price
            case ActionKind.RIGHTS | ActionKind.UNKNOWN:
                self._note(day, security_id, f"not applied: {event.text}")

    def _price_after_demerger(self, bar: Bar, last_close: Decimal) -> Decimal:
        """The open, or the close if a limit kept the open from falling enough."""
        fall = float(1 - bar.open / last_close) * 100
        limits = self._setup.backtest.price_limits_pct
        at_limit = any(abs(fall - limit) < 0.1 for limit in limits)
        return bar.close if at_limit else bar.open

    def _note_doubts(self, day: date) -> None:
        """Report held stocks whose price moved for no known reason."""
        for security_id, reason in self._doubts.get(day, []):
            if security_id in self._ledger.holdings:
                self._note(day, security_id, reason)

    def _rescale_pending(self, security_id: str, new: int, old: int) -> None:
        for item in self._pending:
            if item.order.security_id == security_id:
                quantity = item.order.quantity * new // old
                item.order = replace(item.order, quantity=quantity)
        self._pending = [item for item in self._pending if item.order.quantity]

    # At the open

    def _fill_orders(self, day: date) -> None:
        """Fill what can be filled. Sales come first and can pay for buys."""
        for side in (Side.SELL, Side.BUY):
            # Money for tax is never spent, so it is always there when due.
            cash = self._ledger.cash - self._ledger.tax_owed()
            trades = []
            for item in [i for i in self._pending if i.order.side is side]:
                order = item.order
                bar = self._bars.get(order.security_id, day)
                trade, reason = self._fill(day, order, bar, cash)
                self._fills.append(
                    Fill(
                        day,
                        order.security_id,
                        side,
                        order.quantity,
                        trade.quantity if trade else 0,
                        trade.price if trade else None,
                        trade.quantity * abs(trade.price - bar.open)
                        if trade and bar
                        else Decimal(0),
                        reason,
                    )
                )
                if trade:
                    trades.append(trade)
                    cash += self._cash_change(trade)
                self._keep_or_drop(item, trade.quantity if trade else 0, reason)
            self._ledger.trade(trades)

    def _fill(
        self, day: date, order: Order, bar: Bar | None, cash: Decimal
    ) -> tuple[Trade | None, str]:
        if bar is None:
            return None, "did not trade"
        if self._is_locked(bar, order.side):
            return None, "locked at its price limit"
        price = self._price(bar.open, order.side)
        quantity, reason = order.quantity, ""
        if (most := self._most_shares(day, order.security_id, price)) < quantity:
            quantity, reason = most, "over the turnover limit"
        if order.side is Side.SELL:
            quantity = min(quantity, self._ledger.holdings.get(order.security_id, 0))
        elif (most := self._affordable(day, order.security_id, price, cash)) < quantity:
            quantity, reason = most, "not enough cash"
        if not quantity:
            return None, reason
        trade = Trade(day, order.security_id, order.side, quantity, price)
        if cash + self._cash_change(trade) < 0:
            # The flat charge on a sale can be more than a tiny holding is worth.
            return None, "not enough cash"
        return trade, reason

    def _is_locked(self, bar: Bar, side: Side) -> bool:
        if bar.high != bar.low or not bar.last_close:
            return False
        move = float(bar.close / bar.last_close - 1) * 100
        limit = self._setup.backtest.locked_move_pct
        return move >= limit if side is Side.BUY else move <= -limit

    def _price(self, price: Decimal, side: Side) -> Decimal:
        """A market price, made worse by slippage and rounded against us."""
        slippage = self._setup.costs.slippage.pct_per_side / 100
        if side is Side.BUY:
            return (price * (1 + slippage)).quantize(PAISA, ROUND_UP)
        return max((price * (1 - slippage)).quantize(PAISA, ROUND_DOWN), PAISA)

    def _most_shares(self, day: date, security_id: str, price: Decimal) -> int:
        """The turnover limit, from days before this one. At least one share."""
        risk = self._setup.risk
        position = self._history.days.index(day)
        before = self._history.days[max(0, position - risk.turnover_days) : position]
        usual = Decimal(str(self._bars.usual_turnover(security_id, before)))
        return max(1, int(usual * risk.max_order_turnover_pct / 100 / price))

    def _affordable(
        self, day: date, security_id: str, price: Decimal, cash: Decimal
    ) -> int:
        quantity = max(0, int(cash / price))
        while quantity:
            trade = Trade(day, security_id, Side.BUY, quantity, price)
            if cash + self._cash_change(trade) >= 0:
                break
            quantity -= 1
        return quantity

    def _cash_change(self, trade: Trade) -> Decimal:
        value = trade.value if trade.side is Side.SELL else -trade.value
        return value - trade_costs(trade, self._setup.costs).charges

    def _keep_or_drop(self, item: Pending, filled: int, reason: str) -> None:
        """Keep an order for tomorrow if waiting can help."""
        left = item.order.quantity - filled
        if item.order.side is Side.SELL:
            held = self._ledger.holdings.get(item.order.security_id, 0)
            left = min(left, held - filled)  # Part shares may have been paid out
        if item.days_left is not None:
            item.days_left -= 1
        if not left or reason == "not enough cash" or item.days_left == 0:
            self._pending.remove(item)
        else:
            item.order = replace(item.order, quantity=left)

    # At the close

    def _mark(self, day: date) -> None:
        for security_id in self._ledger.holdings:
            if bar := self._bars.get(security_id, day):
                self._marks[security_id] = bar.close
                self._idle[security_id] = 0
            else:
                self._idle[security_id] = self._idle.get(security_id, 0) + 1

    def _set_fair_values(self, day: date) -> None:
        """Pass on the highest prices that set the cost of old shares for tax."""
        prices = {}
        for security_id, mark in self._marks.items():
            last = self._bars.last_on_or_before(security_id, day)
            # The last close, unlike the high, already allows for any split since.
            prices[security_id] = last.high * mark / last.close
        self._ledger.set_fair_values(day, prices)

    def _close_ended(self, day: date) -> None:
        """Close holdings that never trade again: merged, delisted or worthless."""
        for security_id in self._ledger.holdings:
            if self._idle[security_id] < self._setup.backtest.closed_after_days:
                continue
            last_day = self._bars.last_day(security_id)
            if last_day > day:
                continue  # Suspended, but trades again later
            last = self._bars.get(security_id, last_day)
            failed = any(
                last and (item.symbol, item.last_day) == (last.symbol, last_day)
                for item in self._setup.backtest.worthless
            )
            price = Decimal(0) if failed else self._marks[security_id]
            self._ledger.close(day, security_id, price)
            self._note(day, security_id, f"stopped trading, closed at {price:.2f}")
            self._pending = [
                i for i in self._pending if i.order.security_id != security_id
            ]

    def _decide(self, day: date) -> None:
        value = self._ledger.value(self._marks)
        self._restart_if_due(day)
        before = self._guard.exposure
        exposure = self._guard.update(
            day, value, market_recovered=self._market_has_recovered(day)
        )
        self._daily.append(
            (
                day,
                float(value),
                float(self._ledger.cash),
                float(self._ledger.tax_owed()),
                len(self._ledger.holdings),
                float(exposure),
                float(self._guard.drawdown),
            )
        )
        holdings = self._ledger.holdings
        if self._guard.stopped:
            if len(self._stopped_on) == len(self._restarted_on):
                self._stopped_on.append(day)
                self._order(orders_for({}, holdings, {}, value, exposure))
            return
        portfolio = Portfolio(
            value * exposure,
            holdings,
            starting=day == self._days[0] or day in self._restarted_on[-1:],
        )
        view = MarketView(self._history, day, self._setup.universe, portfolio)
        if (weights := self._strategy(view)) is not None:
            self._weights = dict(weights)
            prices = {name: self._price_today(name, day) for name in weights}
            self._order(orders_for(weights, holdings, prices, value, exposure))
        elif exposure != before:
            known = {n: w for n, w in self._weights.items() if n in holdings}
            self._order(
                orders_to_rescale(
                    known,
                    holdings,
                    self._marks,
                    value,
                    exposure,
                    reduce=exposure < before,
                )
            )

    def _market_has_recovered(self, day: date) -> bool:
        """The monthly check that ends a cut under the market step."""
        if not self._guard.waits_for_market(day):
            return False
        view = MarketView(self._history, day, self._setup.universe)
        average_days = self._setup.risk.market_average_days
        return view.is_new_month and view.market_is_rising(average_days)

    def _value_if_sold(self) -> Decimal:
        """Cash left if everything were sold at the last close, after all tax."""
        ledger, day = deepcopy(self._ledger), self._days[-1]
        trades = [
            Trade(day, name, Side.SELL, n, self._price(self._marks[name], Side.SELL))
            for name, n in ledger.holdings.items()
        ]
        # Holdings worth less than their own charges are left, and count as zero.
        ledger.trade([trade for trade in trades if self._cash_change(trade) > 0])
        return ledger.cash - ledger.tax_owed()

    def _restart_if_due(self, day: date) -> None:
        """End the wait after a stop. Buying starts when the strategy next asks."""
        months = self._setup.backtest.restart_after_months
        if (
            self._guard.stopped
            and months
            and day >= add_months(self._stopped_on[-1], months)
        ):
            self._guard.restart()
            self._restarted_on.append(day)

    def _price_today(self, security_id: str, day: date) -> Decimal:
        if bar := self._bars.get(security_id, day):
            return bar.close
        if security_id in self._ledger.holdings:
            return self._marks[security_id]
        raise ValueError(
            f"{security_id} did not trade on {day}, so it cannot be bought"
        )

    def _order(self, orders: list[Order]) -> None:
        """Replace all waiting orders."""
        buy_days = self._setup.backtest.buy_days
        self._pending = [
            Pending(order, buy_days if order.side is Side.BUY else None)
            for order in orders
        ]

    def _note(self, day: date, security_id: str, text: str) -> None:
        self._notes.append(Note(day, security_id, text))
