from datetime import date, timedelta
from functools import cache

import polars as pl
import pytest
from bhavcopy import CONFIG
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from kasauti.market_data import build_universe, eligible
from kasauti.market_data.models import UniverseRules
from kasauti.market_data.universe import EVENT_SCHEMA

START = date(2024, 1, 1)
RULES = CONFIG.universe.model_copy(
    update={
        "history_days": 10,
        "turnover_days": 5,
        "min_median_turnover": 100.0,
        "max_stocks": 3,
        "exclude_after_event_days": 20,
    }
)
NO_EVENTS = pl.DataFrame(schema=EVENT_SCHEMA)


def on(number: int) -> date:
    return START + timedelta(days=number)


LAST = on(9)


def stock(name: str, turnover: float = 1000.0, days=range(10), **changes):
    """One stock's rows, on consecutive days from START."""
    values = {"series": "EQ", "isin": f"INE{name}"} | changes
    return pl.DataFrame(
        {
            "date": [on(number) for number in days],
            "security_id": name,
            "symbol": name,
            "turnover": turnover,
        }
    ).with_columns(
        pl.lit(value, pl.String).alias(name) for name, value in values.items()
    )


def events(*rows: tuple[str, date, str]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=EVENT_SCHEMA, orient="row")


def reasons(*stocks: pl.DataFrame, seen: pl.DataFrame = NO_EVENTS, day: date = LAST):
    # An always-traded stock keeps every market day in the calendar.
    prices = pl.concat([stock("BASE", 5000.0, range(40)), *stocks])
    universe = build_universe(prices, seen, day, RULES)
    found = dict(universe.select("security_id", "excluded_because").iter_rows())
    assert found.pop("BASE") is None
    return found


def test_a_liquid_stock_is_eligible():
    assert reasons(stock("A")) == {"A": None}


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"series": "BE"}, "restricted series"),
        ({"series": "BZ"}, "restricted series"),
        ({"isin": None}, "no ISIN, so it may be a fund"),
        ({"days": range(9)}, "did not trade today"),
        ({"days": [0, *range(3, 10)]}, "too few days traded"),
        ({"days": range(2, 10)}, "too few days traded"),
        ({"turnover": 99.0}, "traded value too low"),
    ],
)
def test_reasons_for_leaving_a_stock_out(changes: dict, reason: str):
    assert reasons(stock("A", **changes)) == {"A": reason}


def test_one_day_without_trades_is_allowed_at_90_percent():
    assert reasons(stock("A", days=[0, *range(2, 10)])) == {"A": None}


def test_trading_before_the_history_window_does_not_count():
    patchy = stock("A", days=[*range(10), *range(11, 20, 2)])
    assert reasons(patchy, day=on(19)) == {"A": "too few days traded"}


def test_only_todays_series_counts():
    moved = [stock("A", days=range(9), series="BE"), stock("A", days=[9])]
    assert reasons(*moved) == {"A": None}


def test_only_the_most_traded_are_kept_in_order():
    prices = pl.concat(
        [stock(n, v) for n, v in zip("ABCDE", (1e3, 3e3, 2e3, 5e2, 4e3), strict=True)]
    )
    universe = build_universe(prices, NO_EVENTS, LAST, RULES)
    assert eligible(universe) == ["E", "B", "C"]
    left_out = universe.filter(pl.col("excluded_because").is_not_null())
    assert left_out["excluded_because"].unique().to_list() == [
        "not among the most traded"
    ]


def test_excluded_stocks_do_not_take_a_place():
    stocks = [stock("X", 9e9, series="BE"), *(stock(n) for n in "ABC")]
    universe = build_universe(pl.concat(stocks), NO_EVENTS, LAST, RULES)
    assert eligible(universe) == ["A", "B", "C"]


def test_one_huge_day_does_not_make_a_stock_liquid():
    quiet = [stock("A", 50.0, days=range(9)), stock("A", 1e9, days=[9])]
    assert reasons(*quiet) == {"A": "traded value too low"}


def test_traded_value_uses_only_the_recent_window():
    faded = [stock("A", 1e6, days=range(5)), stock("A", 50.0, days=range(5, 10))]
    assert reasons(*faded) == {"A": "traded value too low"}


@pytest.mark.parametrize(
    ("day", "excluded"), [(9, False), (10, True), (29, True), (30, False)]
)
def test_events_exclude_a_stock_from_the_ex_date_for_a_while(day: int, excluded: bool):
    seen = events(("A", on(10), "demerger"))
    found = reasons(stock("A", days=range(40)), seen=seen, day=on(day))
    assert found == {"A": "recent demerger" if excluded else None}


def test_too_little_history_is_refused():
    with pytest.raises(ValueError, match="9 market days of history, but 10"):
        build_universe(stock("A"), NO_EVENTS, on(8), RULES)


@pytest.mark.parametrize("day", [on(-1), on(10)])
def test_a_day_without_prices_is_refused(day: date):
    with pytest.raises(ValueError, match="no prices for"):
        build_universe(stock("A"), NO_EVENTS, day, RULES)


def test_rules_must_fit_together():
    data = CONFIG.universe.model_dump() | {"turnover_days": 300}
    with pytest.raises(ValidationError, match="turnover_days"):
        UniverseRules.model_validate(data)


@cache
def past() -> pl.DataFrame:
    return pl.concat(stock(name, 1000.0 + ord(name)) for name in "ABCDE")


future_rows = st.lists(
    st.tuples(
        st.sampled_from("ABCDEFG"),
        st.integers(10, 30),
        st.floats(0, 1e12),
        st.sampled_from(["EQ", "BE"]),
    ),
    max_size=10,
)
future_events = st.lists(st.tuples(st.sampled_from("ABCDE"), st.integers(10, 30)))


@settings(deadline=None)  # Timing varies when test files run side by side
@given(future_rows, future_events)
def test_the_future_never_changes_the_past(rows, later_events):
    future = [stock(name, value, [n], series=s) for name, n, value, s in rows]
    seen = events(*((name, on(number), "rights") for name, number in later_events))
    before = build_universe(past(), NO_EVENTS, LAST, RULES)
    after = build_universe(pl.concat([past(), *future]), seen, LAST, RULES)
    assert after.equals(before)
