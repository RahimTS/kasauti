"""Adjust prices for splits, bonuses and rights issues, and check each one against the price.

Adjusted prices are for returns only. Their level depends on later splits, so a
strategy must not use it, such as to pick cheap shares. Use raw prices there.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from math import log, prod

import polars as pl

from kasauti.market_data.actions import (
    dividend_amount,
    rights_terms,
    split_face_values,
)
from kasauti.market_data.models import (
    ActionKind,
    ActionRules,
    CorporateAction,
    Issue,
    Severity,
)

FACTOR_SCHEMA = pl.Schema(
    {"security_id": pl.String, "_ex_date": pl.Date, "adj_factor": pl.Float64}
)


@dataclass(slots=True)
class ActionCheck:
    issues: list[Issue] = field(default_factory=list)
    # Days and symbols where a split or bonus accounts for the price move
    explained: set[tuple[date, str]] = field(default_factory=set)
    # Stocks and ex-dates where the event does not fit the price
    mismatched: list[tuple[str, date]] = field(default_factory=list)
    # The mismatched ones where the price hardly moved, so nothing happened
    rejected: set[tuple[str, date]] = field(default_factory=set)


def value_rights(
    prices: pl.DataFrame,
    by_stock: dict[str, list[CorporateAction]],
    rules: ActionRules,
) -> tuple[dict[str, list[CorporateAction]], list[Issue]]:
    """Give each rights issue a price factor, if its terms are clear and fit.

    Holders may buy new shares below the market price, so the price drops on
    the ex-date without a loss. The factor assumes the right is used or sold.
    """
    with_rights = [
        name
        for name, actions in by_stock.items()
        if any(action.kind is ActionKind.RIGHTS for action in actions)
    ]
    relevant = prices.filter(pl.col("security_id").is_in(with_rights)).sort("date")
    rows_of = {str(name): rows for (name,), rows in relevant.group_by("security_id")}
    valued, issues = dict(by_stock), []
    for name in with_rights:
        actions = []
        for action in by_stock[name]:
            if action.kind is ActionKind.RIGHTS:
                result = _rights_factor(action, by_stock[name], rows_of[name], rules)
                if isinstance(result, Fraction):
                    action = action.model_copy(update={"rights_factor": result})
                    severity, check = Severity.INFO, "adjusted_rights"
                    detail = f"{action.text}: factor {float(result):.4f}"
                else:
                    severity, check = Severity.WARNING, "unadjusted_rights"
                    detail = f"{action.text}: {result}"
                issues.append(
                    Issue(
                        severity=severity,
                        check=check,
                        detail=detail,
                        day=action.ex_date,
                        symbol=action.symbol,
                    )
                )
            actions.append(action)
        valued[name] = actions
    return valued, issues


def _rights_factor(
    action: CorporateAction,
    actions: list[CorporateAction],
    rows: pl.DataFrame,
    rules: ActionRules,
) -> Fraction | str:
    """Return the factor, or the reason why there is none."""
    terms = rights_terms(action.text)
    if terms is None:
        return "the terms are unclear"
    if any(
        other is not action
        and other.ex_date == action.ex_date
        and (other.factor or other.kind is ActionKind.RIGHTS)
        for other in actions
    ):
        return "another event changed the price on the same day"
    face_value = _face_value(action, actions)
    if face_value is None:
        return "the face value is unknown"
    window = timedelta(days=rules.price_check_window_days)
    near = rows.filter(
        pl.col("date").is_between(action.ex_date - window, action.ex_date + window)
    )
    before = near.filter(pl.col("date") < action.ex_date)["close"].tail(1)
    after = near.filter(pl.col("date") >= action.ex_date)["open"].head(1)
    if before.is_empty() or after.is_empty() or before.item() <= 0:
        return f"no price within {window.days} days on both sides"
    new, held, premium = terms
    close = Fraction(str(before.item()))
    value = (held * close + new * (face_value + premium)) / (held + new)
    # Rights priced above the market are worth nothing, so nobody uses them.
    factor = min(value / close, Fraction(1))
    error = after.item() / float(close * factor) - 1
    if abs(error) * 100 > rules.rights_tolerance_pct:
        return f"the price is {error:+.1%} from what the terms suggest"
    return factor


def _face_value(
    action: CorporateAction, actions: list[CorporateAction]
) -> Fraction | None:
    """Return the face value on the ex-date.

    NSE often lists the value after a later split, so use the splits if any.
    """
    splits = sorted(
        (a for a in actions if a.kind is ActionKind.SPLIT), key=lambda a: a.ex_date
    )
    earlier = [split for split in splits if split.ex_date < action.ex_date]
    if earlier:
        return split_face_values(earlier[-1].text)[1]
    if splits:
        return split_face_values(splits[0].text)[0]
    return Fraction(action.face_value) if action.face_value else None


def adjust_prices(
    prices: pl.DataFrame, by_stock: dict[str, list[CorporateAction]]
) -> pl.DataFrame:
    """Add adjusted columns. Raw columns stay as they are.

    Prices before each ex-date are multiplied by its factor, and volumes are
    divided by it. Prices on and after the last ex-date are unchanged.
    """
    factors = []
    for security_id, actions in by_stock.items():
        running = Fraction(1)
        for ex_date, factor in sorted(_factors(actions).items(), reverse=True):
            running *= factor
            factors.append((security_id, ex_date, float(running)))
    table = pl.DataFrame(factors, schema=FACTOR_SCHEMA, orient="row").sort("_ex_date")
    factor = pl.col("adj_factor")
    return (
        prices.sort("date", "symbol", "series")
        .join_asof(
            table,
            left_on="date",
            right_on="_ex_date",
            by="security_id",
            strategy="forward",  # The next ex-date after this day
            allow_exact_matches=False,  # The ex-date itself is already adjusted
            check_sortedness=False,  # Both sides are sorted just above
        )
        .drop("_ex_date", strict=False)
        .with_columns(factor.fill_null(1.0))
        .with_columns(
            *(
                (pl.col(column) * factor).alias(f"adj_{column}")
                for column in ("open", "high", "low", "close")
            ),
            adj_volume=pl.col("volume") / factor,
        )
    )


def add_total_return(
    prices: pl.DataFrame, actions: Mapping[str, list[CorporateAction]]
) -> pl.DataFrame:
    """Add total_return: the adjusted close with every past dividend reinvested.

    A dividend is reinvested at the close of its ex-date, or of the first day the
    stock trades after it. Dividends with unclear amounts are left out, and are
    reported when the actions are matched.
    """
    paid = pl.DataFrame(
        [
            (security_id, action.ex_date, float(amount))
            for security_id, events in actions.items()
            for action in events
            if action.kind is ActionKind.DIVIDEND
            and (amount := dividend_amount(action.text))
        ],
        schema={"security_id": pl.String, "date": pl.Date, "_paid": pl.Float64},
        orient="row",
    )
    ordered = prices.sort("security_id", "date")
    on_market_days = (
        paid.sort("date")
        .join_asof(
            ordered.select("security_id", "date", _day="date").sort("date"),
            on="date",
            by="security_id",
            strategy="forward",
            check_sortedness=False,
        )
        .drop_nulls("_day")
        .group_by("security_id", date="_day")
        .agg(pl.col("_paid").sum())
    )
    # Paid on the shares held before any split that day, so in the units before it
    units = pl.col("adj_factor").shift().over("security_id")
    paid_now = (pl.col("_paid") * units.fill_null(pl.col("adj_factor"))).fill_null(0)
    growth = (1 + paid_now / pl.col("adj_close")).cum_prod().over("security_id")
    return (
        ordered.join(
            on_market_days,
            on=["security_id", "date"],
            how="left",
            maintain_order="left",
        )
        .with_columns(total_return=pl.col("adj_close") * growth)
        .drop("_paid")
    )


def check_actions(
    prices: pl.DataFrame,
    by_stock: dict[str, list[CorporateAction]],
    rules: ActionRules,
) -> ActionCheck:
    """Compare each split and bonus with the price move on its ex-date."""
    result = ActionCheck()
    window = timedelta(days=rules.price_check_window_days)
    adjusting = {name: f for name, a in by_stock.items() if (f := _factors(a))}
    relevant = prices.filter(pl.col("security_id").is_in(list(adjusting)))
    for (security_id,), rows in relevant.sort("date").group_by("security_id"):
        for ex_date, factor in adjusting[str(security_id)].items():
            after = rows.filter(pl.col("date") >= ex_date).row(0, named=True)
            if after["date"] - ex_date > window:
                severity, check = Severity.WARNING, "action_unchecked"
                detail = f"no price within {window.days} days to check it against"
            else:
                # NSE's previous close is normally unadjusted. Accept a match
                # with our own last close too, in case it is ever adjusted.
                recent = rows.filter(
                    pl.col("date") < ex_date, pl.col("date") >= ex_date - window
                )
                closes = [after["prev_close"], *recent["close"].tail(1)]
                moves = [after["open"] / close for close in closes if close > 0]
                errors = [abs(move / float(factor) - 1) * 100 for move in moves]
                if min(errors, default=float("inf")) <= rules.price_tolerance_pct:
                    result.explained.add((after["date"], after["symbol"]))
                    continue
                severity, check = Severity.ERROR, "action_price_mismatch"
                result.mismatched.append((str(security_id), ex_date))
                if moves and _closer_to_no_event(moves, float(factor)):
                    result.rejected.add((str(security_id), ex_date))
                shown = " or ".join(f"{move:.4f}" for move in moves)
                detail = (
                    f"expected the price to be multiplied by {float(factor):.4f}, "
                    f"but it was multiplied by {shown}"
                )
            result.issues.append(
                Issue(
                    severity=severity,
                    check=check,
                    detail=detail,
                    day=ex_date,
                    symbol=after["symbol"],
                )
            )
    return result


def check_gaps(
    adjusted: pl.DataFrame, known: pl.DataFrame, rules: ActionRules
) -> tuple[list[Issue], pl.DataFrame]:
    """Find adjusted opens far from the last close, where no event explains it.

    known lists events already found to distort returns, by security_id and
    date. Also returns the security_id and date of each new one.
    """
    move = pl.col("adj_open") / pl.col("last_close") - 1
    gaps = (
        adjusted.sort("security_id", "date")
        .with_columns(last_close=pl.col("adj_close").shift().over("security_id"))
        .filter(
            pl.col("last_close") > 0,
            move.abs() * 100 > rules.unexplained_gap_pct,
            # In rupees of the day, before any later split
            (move * pl.col("last_close") / pl.col("adj_factor")).abs()
            >= rules.unexplained_gap_rupees,
        )
        .join(known, on=["security_id", "date"], how="anti")
        .sort("date", "symbol")
    )
    detail = pl.format("opened {}% from the last close", (move * 100).round(1))
    issues = [
        Issue(
            severity=Severity.WARNING,
            check="unexplained_gap",
            detail=text,
            day=day,
            symbol=symbol,
        )
        for day, symbol, text in gaps.select("date", "symbol", detail).iter_rows()
    ]
    return issues, gaps.select("security_id", "date")


def _closer_to_no_event(moves: list[float], factor: float) -> bool:
    return min(abs(log(move)) for move in moves) < min(
        abs(log(move / factor)) for move in moves
    )


def drop_rejected(
    by_stock: dict[str, list[CorporateAction]], rejected: set[tuple[str, date]]
) -> dict[str, list[CorporateAction]]:
    """Leave out splits and bonuses that did not happen on their ex-date."""
    return {
        name: [
            action
            for action in actions
            if action.factor is None or (name, action.ex_date) not in rejected
        ]
        for name, actions in by_stock.items()
    }


def check_isin_changes(
    spans: pl.DataFrame,
    by_stock: dict[str, list[CorporateAction]],
    rules: ActionRules,
) -> list[Issue]:
    """Find ISIN changes with no split, a sign of a missing corporate action."""
    margin = timedelta(days=rules.isin_change_window_days)
    issues = []
    changes = (
        spans.filter(pl.col("isin").is_not_null())
        .sort("security_id", "first_date")
        .with_columns(
            old_isin=pl.col("isin").shift().over("security_id"),
            old_last=pl.col("last_date").shift().over("security_id"),
        )
        .filter(pl.col("isin") != pl.col("old_isin"))
    )
    for row in changes.iter_rows(named=True):
        window = (row["old_last"] - margin, row["first_date"] + margin)
        if any(
            action.kind is ActionKind.SPLIT and window[0] <= action.ex_date <= window[1]
            for action in by_stock.get(row["security_id"], [])
        ):
            continue
        issues.append(
            Issue(
                severity=Severity.WARNING,
                check="isin_change_without_split",
                detail="the ISIN changed but no split is known: is a file missing?",
                day=row["first_date"],
                symbol=row["symbol"],
            )
        )
    return issues


def _factors(actions: list[CorporateAction]) -> dict[date, Fraction]:
    """Combine the factors of events that share an ex-date."""
    by_day: dict[date, list[Fraction]] = {}
    for action in actions:
        if action.factor is not None:
            by_day.setdefault(action.ex_date, []).append(action.factor)
    return {day: prod(factors, start=Fraction(1)) for day, factors in by_day.items()}
