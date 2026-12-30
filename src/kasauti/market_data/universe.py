"""Decide which stocks could have been bought on a given day.

Only prices up to that day are used, so the result is the same whether or not
later data exists. Leaving the universe means a stock may not be bought. It is
not by itself a reason to sell.
"""

from datetime import date, timedelta

import polars as pl

from kasauti.market_data.models import UniverseRules

EVENT_SCHEMA = pl.Schema(
    {"security_id": pl.String, "date": pl.Date, "reason": pl.String}
)


def build_universe(
    prices: pl.DataFrame, events: pl.DataFrame, day: date, rules: UniverseRules
) -> pl.DataFrame:
    """List every recently traded stock, and why any of them is left out.

    prices needs a security_id, and events lists what distorted a return
    (EVENT_SCHEMA). The result has one row per stock. excluded_because is null
    for stocks that may be bought, which come first, most traded first.

    Raises ValueError if day has no prices or too little history before it.
    """
    known = prices.filter(pl.col("date") <= day)
    calendar = known["date"].unique().sort().to_list()
    if not calendar or calendar[-1] != day:
        raise ValueError(f"no prices for {day}")
    if len(calendar) < rules.history_days:
        raise ValueError(
            f"{day} has {len(calendar)} market days of history, "
            f"but {rules.history_days} are needed"
        )
    history = known.filter(pl.col("date") >= calendar[-rules.history_days])
    turnover_from = calendar[-rules.turnover_days]

    stocks = (
        history.sort("date")
        .group_by("security_id")
        .agg(
            pl.col("symbol", "series", "isin").last(),
            pl.col("date").max().alias("last_date"),
            pl.col("date").n_unique().alias("days_traded"),
            pl.col("turnover")
            .filter(pl.col("date") >= turnover_from)
            .median()
            .fill_null(0.0)
            .alias("median_turnover"),
        )
    )
    event_from = day - timedelta(days=rules.exclude_after_event_days)
    recent_events = (
        events.filter(pl.col("date") <= day, pl.col("date") > event_from)
        .sort("date")
        .group_by("security_id")
        .agg(pl.col("reason").last().alias("event"))
    )
    needed = rules.history_days * rules.min_traded_pct / 100
    reason = (
        pl.when(pl.col("last_date") < day)
        .then(pl.lit("did not trade today"))
        .when(pl.col("isin").is_null())
        .then(pl.lit("no ISIN, so it may be a fund"))
        .when(~pl.col("series").is_in(rules.series))
        .then(pl.lit("restricted series"))
        .when(pl.col("days_traded") < needed)
        .then(pl.lit("too few days traded"))
        .when(pl.col("event").is_not_null())
        .then(pl.format("recent {}", "event"))
        .when(pl.col("median_turnover") < rules.min_median_turnover)
        .then(pl.lit("traded value too low"))
    )
    ranked = (
        stocks.join(recent_events, on="security_id", how="left")
        .with_columns(excluded_because=reason)
        # The id settles ties, so the order is always the same.
        .sort(
            pl.col("excluded_because").is_not_null(),
            -pl.col("median_turnover"),
            "security_id",
        )
        .with_row_index("position")
    )
    beyond_limit = pl.col("excluded_because").is_null() & (
        pl.col("position") >= rules.max_stocks
    )
    return ranked.select(
        "security_id",
        "symbol",
        "days_traded",
        "median_turnover",
        excluded_because=pl.when(beyond_limit)
        .then(pl.lit("not among the most traded"))
        .otherwise("excluded_because"),
    )


def eligible(universe: pl.DataFrame) -> list[str]:
    """Return the ids of stocks that may be bought, most traded first."""
    return universe.filter(pl.col("excluded_because").is_null())[
        "security_id"
    ].to_list()
