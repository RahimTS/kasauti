from datetime import date
from typing import Any

import polars as pl
import pytest
from bhavcopy import CONFIG, NEW, OLD, csv_text, zipped

from kasauti.config import PROJECT_ROOT
from kasauti.market_data import (
    PRICE_SCHEMA,
    Issue,
    Severity,
    check_prices,
    parse_bhavcopy,
)

RULES = CONFIG.checks
THU, FRI, MON, TUE = (date(2024, 7, day) for day in (4, 5, 8, 9))


def row(day: date = FRI, symbol: str = "AAA", **changes) -> dict:
    """One valid row. A price of 100 all day unless changed."""
    values: dict[str, Any] = {
        "date": day,
        "symbol": symbol,
        "series": "EQ",
        "isin": f"INE{symbol}",
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "close": 100.0,
        "prev_close": 100.0,
        "volume": 10,
        "source_file": "test",
    }
    values |= changes
    values.setdefault("turnover", values["close"] * values["volume"])
    return values


def flat(price: float, **changes) -> dict:
    return dict.fromkeys(("open", "high", "low", "close"), price) | changes


def check(*rows: dict, **rule_changes) -> list[Issue]:
    prices = pl.DataFrame(list(rows), schema=PRICE_SCHEMA)
    return check_prices(prices, RULES.model_copy(update=rule_changes))


def names(issues: list[Issue]) -> list[str]:
    return [issue.check for issue in issues]


def test_good_prices_raise_nothing():
    assert check(row(THU), row(FRI), row(MON), row(MON, "BBB")) == []


def test_no_prices_raise_nothing():
    assert check() == []


@pytest.mark.parametrize("column", ["open", "low", "close", "prev_close"])
@pytest.mark.parametrize("price", [0.0, -1.0])
def test_prices_must_be_above_zero(column: str, price: float):
    issues = check(row() | {column: price})
    assert "price_not_positive" in names(issues)
    assert issues[0].severity is Severity.ERROR


@pytest.mark.parametrize(
    "changes",
    [
        {"open": 101.0},
        {"open": 99.0},
        {"high": 99.0},
        {"low": 101.0},
        {"close": 100.5, "turnover": 1000.0},
        {"close": 99.5, "turnover": 1000.0},
    ],
)
def test_open_and_close_must_lie_between_low_and_high(changes: dict):
    assert "high_low" in names(check(row(**changes)))


def test_average_price_must_fit_the_range():
    assert names(check(row(turnover=1100.0))) == ["average_price"]
    assert names(check(row(turnover=900.0))) == ["average_price"]
    assert check(row(turnover=1000.5)) == []


def test_zero_volume_is_reported():
    assert names(check(row(volume=0))) == ["no_volume"]


def test_repeated_symbol_and_isin():
    issues = check(row(), row(series="BE"))
    assert names(issues) == ["repeated_symbol", "repeated_isin"]
    assert issues[0].detail == "listed more than once: AAA BE, AAA EQ"
    assert names(check(row(), row(symbol="BBB", isin="INEAAA"))) == ["repeated_isin"]


def test_missing_isins_are_not_repeats():
    assert check(row(isin=None), row(symbol="BBB", isin=None)) == []


@pytest.mark.parametrize(
    ("price", "reported"), [(120.0, False), (120.1, True), (80.0, False), (79.9, True)]
)
def test_large_moves(price: float, reported: bool):
    assert names(check(row(**flat(price)))) == ["large_move"] * reported


def three(day: date, **changes) -> list[dict]:
    return [row(day, symbol, **changes) for symbol in ("BBB", "CCC", "DDD")]


def test_a_break_is_a_holiday_if_the_previous_closes_match():
    assert check(*three(THU), *three(TUE)) == []


@pytest.mark.parametrize(("first", "last"), [(THU, TUE), (FRI, MON)])
def test_a_missing_session_is_one_error(first: date, last: date):
    [issue] = check(*three(first), *three(last, prev_close=101.0))
    assert (issue.check, issue.severity) == ("missing_session", Severity.ERROR)
    assert issue.day == last
    assert "Sat 2024-07-06, Sun 2024-07-07" in issue.detail


def test_days_that_cannot_be_compared_are_reported():
    issues = check(row(THU), row(TUE, "BBB"))
    assert [(issue.check, issue.day) for issue in issues] == [
        ("missing_day", FRI),
        ("missing_day", MON),
    ]


def test_previous_close_must_match_the_last_stored_close():
    rows = [*three(FRI), *three(MON), row(FRI), row(MON, prev_close=101.0)]
    [issue] = check(*rows)
    assert issue.check == "prev_close_mismatch"
    assert issue.day == MON
    assert "100.0 on 2024-07-05" in issue.detail


def test_a_stock_that_skips_a_day_is_compared_with_its_last_trade():
    others = [row(day, "BBB") for day in (THU, FRI, MON)]
    issues = check(*others, row(THU), row(MON, prev_close=101.0))
    assert names(issues) == ["prev_close_mismatch"]


def test_history_is_not_compared_across_a_missing_session():
    # AAA skips Monday, so its rows lie on both sides of the missing session.
    rows = [*three(FRI), *three(MON, prev_close=101.0), *three(TUE)]
    across = [row(FRI), row(TUE, prev_close=101.0)]
    assert names(check(*rows, *across)) == ["missing_session"]
    after = [row(MON, prev_close=101.0), row(TUE, prev_close=102.0)]
    assert names(check(*rows, *after)) == ["missing_session", "prev_close_mismatch"]


def test_checks_do_not_change_the_prices():
    prices = pl.DataFrame([row(FRI), row(THU, close=0.0)], schema=PRICE_SCHEMA)
    before = prices.clone()
    check_prices(prices, RULES)
    assert prices.equals(before)


def test_split_and_bonus_show_as_large_moves():
    prices = parse_bhavcopy(zipped(csv_text(OLD)), OLD, CONFIG).prices
    issues = check_prices(prices, RULES)
    assert [(issue.check, issue.symbol) for issue in issues] == [
        ("large_move", "RIVERIND"),
        ("large_move", "VELVET"),
    ]


@pytest.mark.parametrize(
    ("name", "expected"), [(OLD, ["REMSONSIND", "VERTOZ"]), (NEW, [])]
)
def test_full_sample_files(name: str, expected: list[str]):
    path = PROJECT_ROOT / "samples" / name
    if not path.exists():
        pytest.skip("the full NSE files are not in git")
    prices = parse_bhavcopy(path.read_bytes(), name, CONFIG).prices
    assert [issue.symbol for issue in check_prices(prices, RULES)] == expected
