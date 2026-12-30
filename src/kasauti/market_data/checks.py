"""Look for problems in the stored prices. Nothing is changed or removed."""

from datetime import timedelta

import polars as pl

from kasauti.market_data.models import CheckRules, Issue, Severity

PRICES = ["open", "high", "low", "close", "prev_close"]


def check_prices(prices: pl.DataFrame, rules: CheckRules) -> list[Issue]:
    """Run every check on unadjusted prices and return the problems found."""
    gaps = _calendar_gaps(prices, rules)
    return [
        *_missing_days(gaps),
        *_bad_prices(prices),
        *_bad_ranges(prices),
        *_bad_volumes(prices, rules),
        *_repeats(prices, "symbol"),
        *_repeats(prices, "isin"),
        *_large_moves(prices, rules),
        *_broken_history(prices, gaps, rules),
    ]


def _calendar_gaps(prices: pl.DataFrame, rules: CheckRules) -> pl.DataFrame:
    """List the breaks between market days, and the share of closes that changed.

    If the market was shut, each stock's previous close is the close we stored.
    If most differ, a session is missing. wrong is null if nothing can be compared.
    """
    calendar = (
        prices.select(pl.col("date").unique().sort())
        .with_columns(before=pl.col("date").shift())
        .filter((pl.col("date") - pl.col("before")).dt.total_days() > 1)
    )
    closes = prices.select("symbol", before="date", last_close="close")
    compared = (
        prices.join(calendar, on="date")
        .join(closes, on=["symbol", "before"])
        .group_by("date")
        .agg(wrong=_differs(rules).mean())
    )
    return calendar.join(compared, on="date", how="left").sort("date")


def _differs(rules: CheckRules) -> pl.Expr:
    gap = (pl.col("prev_close") - pl.col("last_close")).abs()
    return gap > rules.prev_close_tolerance


def _missing_days(gaps: pl.DataFrame) -> list[Issue]:
    issues = []
    for day, before, wrong in gaps.select("date", "before", "wrong").iter_rows():
        inside = [before + timedelta(n) for n in range(1, (day - before).days)]
        if wrong is None:
            issues += [
                Issue(
                    severity=Severity.WARNING,
                    check="missing_day",
                    detail=f"no prices for {gap:%A}: a holiday, or a missing file",
                    day=gap,
                )
                for gap in inside
                if gap.weekday() < 5
            ]
        elif wrong > 0.5:
            listed = ", ".join(f"{gap:%a} {gap}" for gap in inside)
            issues.append(
                Issue(
                    severity=Severity.ERROR,
                    check="missing_session",
                    detail=f"the market was open on one of these days: {listed}",
                    day=day,
                )
            )
    return issues


def _bad_prices(prices: pl.DataFrame) -> list[Issue]:
    bad = prices.filter(pl.min_horizontal(PRICES) <= 0)
    detail = pl.format(
        "prices must be above zero: lowest is {}", pl.min_horizontal(PRICES)
    )
    return _issues(bad, "price_not_positive", detail, Severity.ERROR)


def _bad_ranges(prices: pl.DataFrame) -> list[Issue]:
    inside = ["open", "close"]
    bad = prices.filter(
        (pl.col("high") < pl.col("low"))
        | (pl.max_horizontal(inside) > pl.col("high"))
        | (pl.min_horizontal(inside) < pl.col("low"))
    )
    detail = pl.format(
        "open {} and close {} should lie between low {} and high {}",
        "open",
        "close",
        "low",
        "high",
    )
    return _issues(bad, "high_low", detail, Severity.ERROR)


def _bad_volumes(prices: pl.DataFrame, rules: CheckRules) -> list[Issue]:
    no_volume = prices.filter(pl.col("volume") <= 0)
    margin = rules.average_price_tolerance_pct / 100
    average = pl.col("turnover") / pl.col("volume")
    bad_average = prices.filter(
        pl.col("volume") > 0,
        (average > pl.col("high") * (1 + margin))
        | (average < pl.col("low") * (1 - margin)),
    )
    return [
        *_issues(
            no_volume,
            "no_volume",
            pl.format("volume is {}", "volume"),
            Severity.WARNING,
        ),
        *_issues(
            bad_average,
            "average_price",
            pl.format(
                "turnover / volume is {}, outside low {} to high {}",
                average.round(2),
                "low",
                "high",
            ),
            Severity.WARNING,
        ),
    ]


def _repeats(prices: pl.DataFrame, column: str) -> list[Issue]:
    """Find a symbol or ISIN listed twice on one day, such as in two series."""
    repeats = (
        prices.filter(pl.col(column).is_not_null())
        .group_by("date", column)
        .agg(
            pl.len().alias("rows"),
            pl.col("symbol").first().alias("shown"),
            pl.format("{} {}", "symbol", "series").sort().str.join(", ").alias("list"),
        )
        .filter(pl.col("rows") > 1)
        .select("date", symbol="shown", list="list")
    )
    detail = pl.format("listed more than once: {}", "list")
    return _issues(repeats, f"repeated_{column}", detail, Severity.ERROR)


def _large_moves(prices: pl.DataFrame, rules: CheckRules) -> list[Issue]:
    """Find big one-day moves. Splits and bonuses show up here until adjusted."""
    move = (pl.col("close") / pl.col("prev_close") - 1) * 100
    moved = prices.filter(
        pl.col("prev_close") > 0,
        # Rounding stops an exact 20% move from counting as more than 20%.
        move.abs().round(6) > rules.large_move_pct,
    )
    detail = pl.format("{} to {} ({}%)", "prev_close", "close", move.round(1))
    return _issues(moved, "large_move", detail, Severity.WARNING)


def _broken_history(
    prices: pl.DataFrame, gaps: pl.DataFrame, rules: CheckRules
) -> list[Issue]:
    """Find rows whose previous close is not the last close we stored.

    Rows are not compared across a missing session, because every stock would
    look wrong.
    """
    unsafe = gaps.filter(pl.col("wrong").is_null() | (pl.col("wrong") > 0.5))
    compared = (
        prices.sort("symbol", "date", "series")
        .with_columns(
            last_close=pl.col("close").shift().over("symbol"),
            last_date=pl.col("date").shift().over("symbol"),
        )
        .sort("date")
        .join_asof(unsafe.select("date", unsafe="date"), on="date")
    )
    broken = compared.filter(
        pl.col("date") > pl.col("last_date"),
        pl.col("unsafe").is_null() | (pl.col("unsafe") <= pl.col("last_date")),
        _differs(rules),
    )
    detail = pl.format(
        "previous close is {}, but the last stored close was {} on {}",
        "prev_close",
        "last_close",
        "last_date",
    )
    return _issues(broken, "prev_close_mismatch", detail, Severity.WARNING)


def _issues(
    rows: pl.DataFrame, check: str, detail: pl.Expr, severity: Severity
) -> list[Issue]:
    found = rows.select("date", "symbol", detail=detail).sort("date", "symbol")
    return [
        Issue(severity=severity, check=check, detail=text, day=day, symbol=symbol)
        for day, symbol, text in found.iter_rows()
    ]
