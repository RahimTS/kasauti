from datetime import date

import polars as pl
import pytest
from bhavcopy import CONFIG, NEW, OLD
from hypothesis import given, settings
from hypothesis import strategies as st

from kasauti.config import PROJECT_ROOT
from kasauti.market_data import (
    PRICE_SCHEMA,
    StockHistory,
    build_history,
    parse_bhavcopy,
)
from kasauti.market_data.models import ConfirmedRename

A1, A2 = "INE00AA01011", "INE00AA01029"  # One issuer, before and after a split
B1 = "INE00BB01019"
DAYS = [date(2024, 7, day) for day in (1, 2, 3, 4, 5)]


def table(*rows: tuple) -> pl.DataFrame:
    """Build prices from (day, symbol, isin) and optional (close, prev_close)."""
    records = []
    for index, (day, symbol, isin, *prices) in enumerate(rows):
        # Different by default, so stocks never match on price by accident.
        close, prev_close = prices or (100.0 + index, 1000.0 + index)
        records.append(
            {
                "date": DAYS[day] if isinstance(day, int) else day,
                "symbol": symbol,
                "series": "EQ",
                "isin": isin,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "prev_close": prev_close,
                "volume": 1,
                "turnover": close,
                "source_file": "test",
            }
        )
    return pl.DataFrame(records, schema=PRICE_SCHEMA)


def history(prices: pl.DataFrame, **changes) -> StockHistory:
    return build_history(prices, CONFIG.history.model_copy(update=changes))


def ids(prices: pl.DataFrame, **changes) -> list[str]:
    """Return the stock of each row, in date and symbol order."""
    return history(prices, **changes).add_ids(prices)["security_id"].to_list()


def names(found: StockHistory) -> list[tuple[str, str | None]]:
    return [(issue.check, issue.symbol) for issue in found.issues]


def test_unchanged_stock_is_one_span():
    found = history(table((0, "A", A1), (1, "A", A1), (3, "A", A1)))
    assert found.spans.rows() == [(A1, "A", A1, DAYS[0], DAYS[3])]
    assert found.issues == []


def test_symbol_change_is_followed():
    prices = table((0, "OLD", A1), (1, "NEW", A1))
    found = history(prices)
    assert ids(prices) == [A1, A1]
    assert found.spans["symbol"].to_list() == ["OLD", "NEW"]
    assert names(found) == [("symbol_changed", "NEW")]


def test_isin_change_is_followed():
    prices = table((0, "A", A1), (1, "A", A2), (2, "A", A2))
    assert ids(prices) == [A1] * 3
    assert names(history(prices)) == [("isin_changed", "A")]


def test_symbol_then_isin_change_is_followed():
    assert ids(table((0, "OLD", A1), (1, "NEW", A1), (2, "NEW", A2))) == [A1] * 3


def test_changing_both_is_reported_and_not_linked():
    prices = table((0, "OLD", A1), (1, "NEW", A2))
    found = history(prices)
    assert ids(prices) == [A1, A2]
    assert names(found) == [("possible_rename", "NEW")]
    assert "may be OLD" in found.issues[0].detail


def test_changing_both_is_linked_once_confirmed():
    prices = table((0, "OLD", A1), (1, "NEW", A2), (2, "NEW", A2))
    rename = ConfirmedRename(date=DAYS[1], old_symbol="OLD", new_symbol="NEW")
    assert ids(prices, confirmed_renames=(rename,)) == [A1] * 3


@pytest.mark.parametrize(
    "prices",
    [
        table((1, "NEW", A2)),
        table((0, "OLD", A1), (1, "OLD", A1), (1, "NEW", A2)),
    ],
)
def test_impossible_confirmed_rename_is_refused(prices: pl.DataFrame):
    rename = ConfirmedRename(date=DAYS[1], old_symbol="OLD", new_symbol="NEW")
    with pytest.raises(ValueError, match="confirmed rename OLD to NEW"):
        history(prices, confirmed_renames=(rename,))


def test_two_share_classes_of_one_company_stay_apart():
    prices = table(
        (0, "GATECH", A1),
        (0, "GATECHDVR", A2),
        (1, "GATECH", A1),
        (1, "GATECHDVR", A2),
    )
    assert ids(prices) == [A1, A2, A1, A2]
    assert history(prices).issues == []


def test_new_share_class_is_not_a_rename_if_the_first_still_trades():
    prices = table((0, "A", A1), (1, "ADVR", A2), (2, "A", A1))
    assert ids(prices) == [A1, A2, A1]
    assert history(prices).issues == []


def test_symbol_reused_by_another_company_starts_a_new_stock():
    prices = table((0, "A", A1), (1, "A", B1))
    assert ids(prices) == [A1, B1]
    assert names(history(prices)) == [("symbol_reused", "A")]


def test_symbol_passed_on_while_its_old_owner_still_trades():
    prices = table((0, "A", A1), (1, "A", B1), (1, "Z", A1), (2, "A", B1))
    assert ids(prices) == [A1, B1, A1, B1]
    assert names(history(prices)) == [("symbol_changed", "Z")]


def test_symbols_swapped_on_one_day():
    prices = table((0, "A", A1), (0, "B", B1), (1, "A", B1), (1, "B", A1))
    assert ids(prices) == [A1, B1, B1, A1]


def test_going_back_to_an_old_symbol():
    prices = table((0, "A", A1), (1, "B", A1), (2, "A", A1))
    assert ids(prices) == [A1] * 3
    assert history(prices).spans["symbol"].to_list() == ["A", "B", "A"]


def test_years_without_isins_link_by_symbol():
    prices = table((0, "A", None), (1, "A", None), (2, "A", A1))
    assert ids(prices) == ["A:2024-07-01"] * 3
    assert history(prices).issues == []


def test_long_gap_without_isin_starts_a_new_stock():
    prices = table((date(2010, 7, 5), "A", None), (0, "A", A1))
    assert ids(prices) == ["A:2010-07-05", A1]
    assert names(history(prices)) == [("long_gap", "A")]


def test_long_gap_with_isin_is_fine():
    assert ids(table((date(2015, 7, 6), "A", A1), (0, "A", A1))) == [A1, A1]


def test_rename_without_isin_is_suggested_by_price():
    prices = table((0, "OLD", None, 50.5, 50.0), (1, "NEW", None, 51.0, 50.5))
    found = history(prices)
    assert names(found) == [("possible_rename", "NEW")]
    assert "previous close matches, 50.5" in found.issues[0].detail


def test_price_match_is_ignored_after_the_window():
    first = (date(2024, 5, 1), "OLD", None, 50.5, 50.0)
    assert history(table(first, (0, "NEW", None, 51.0, 50.5))).issues == []


def test_linked_isins_that_later_trade_together_are_separated():
    prices = table((0, "A", A1), (1, "A", A2), (2, "A", A2), (2, "C", A1), (3, "C", A1))
    found = history(prices)
    split_off = f"{A1}:C:2024-07-03"
    assert ids(prices) == [A1, A1, A1, split_off, split_off]
    assert names(found) == [("isin_changed", "A"), ("history_conflict", "C")]


def test_one_isin_under_two_symbols_is_a_conflict():
    prices = table((0, "A", A1), (1, "A", A1), (1, "B", A1))
    assert ids(prices) == [A1, A1, f"{A1}:B:2024-07-02"]
    assert names(history(prices)) == [("history_conflict", "B")]


symbols, isins = st.sampled_from("ABC"), st.sampled_from([A1, A2, B1, None])
day_rows = st.lists(
    st.tuples(symbols, isins),
    max_size=3,
    unique_by=(lambda row: row[0], lambda row: row[1] or row[0]),
)


@settings(deadline=None)  # Timing varies when test files run side by side
@given(st.lists(day_rows, min_size=1, max_size=5))
def test_every_row_gets_one_stock_and_no_stock_repeats_in_a_day(days):
    prices = table(
        *((n, symbol, isin) for n, rows in enumerate(days) for symbol, isin in rows)
    )
    found = history(prices)
    result = found.add_ids(prices)
    assert result.height == prices.height
    assert result["security_id"].null_count() == 0
    assert not result.select("date", "security_id").is_duplicated().any()
    if any(check == "history_conflict" for check, _ in names(found)):
        return
    known = result.filter(pl.col("isin").is_not_null())
    per_isin = known.group_by("isin").agg(pl.col("security_id").n_unique())
    assert (per_isin["security_id"] == 1).all()


def test_full_sample_files():
    monday = "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"
    paths = [PROJECT_ROOT / "samples" / name for name in (OLD, monday, NEW)]
    if not all(path.exists() for path in paths):
        pytest.skip("the full NSE files are not in git")
    prices = pl.concat(
        parse_bhavcopy(path.read_bytes(), path.name, CONFIG).prices for path in paths
    )
    result = history(prices)
    linked = result.add_ids(prices)
    assert linked["security_id"].null_count() == 0

    def id_of(symbol: str, day: date) -> str:
        row = pl.col("symbol").eq(symbol) & pl.col("date").eq(day)
        return linked.row(by_predicate=row, named=True)["security_id"]

    fri, mon, last = date(2024, 7, 5), date(2024, 7, 8), date(2026, 12, 29)
    assert id_of("IBREALEST", fri) == id_of("EMBDL", mon)
    assert id_of("CENTURYTEX", fri) == id_of("ABREL", last)
    assert id_of("BAJFINANCE", fri) == id_of("BAJFINANCE", last)
    assert id_of("GATECH", last) != id_of("GATECHDVR", last)
    suggested = {i.symbol for i in result.issues if i.check == "possible_rename"}
    assert "HEGAM" in suggested
