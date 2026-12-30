from datetime import date
from pathlib import Path

import polars as pl
import pytest
from bhavcopy import CONFIG, NEW, OLD, csv_text, zipped

from kasauti.config import PROJECT_ROOT
from kasauti.market_data import PRICE_SCHEMA, Exclusion, ParseError, parse_bhavcopy
from kasauti.market_data.parse import date_from_name


def edited(name: str, old: str, new: str) -> bytes:
    text = csv_text(name)
    assert old in text
    return zipped(text.replace(old, new))


@pytest.mark.parametrize("name", [NEW, OLD])
def test_both_formats_give_the_same_schema(name: str):
    parsed = parse_bhavcopy(zipped(csv_text(name)), name, CONFIG)
    assert parsed.prices.schema == PRICE_SCHEMA
    assert parsed.issues == []
    assert parsed.prices.null_count().sum_horizontal().item() == 0


def test_old_format_values():
    prices = parse_bhavcopy(zipped(csv_text(OLD)), OLD, CONFIG).prices
    assert prices.row(by_predicate=pl.col("symbol") == "RIVERIND", named=True) == {
        "date": date(2024, 7, 5),
        "symbol": "RIVERIND",
        "series": "EQ",
        "isin": "INE906Z01023",
        "open": 202.0,
        "high": 209.5,
        "low": 198.4,
        "close": 204.6,
        "prev_close": 1000.0,
        "volume": 120000,
        "turnover": 24500000.0,
        "source_file": OLD,
    }


def test_a_two_digit_year_is_read():
    text = csv_text(OLD).replace("05-JUL-2024", "05-Jul-24")
    prices = parse_bhavcopy(zipped(text), OLD, CONFIG).prices
    assert prices["date"].unique().to_list() == [date(2024, 7, 5)]


def test_new_format_values():
    prices = parse_bhavcopy(zipped(csv_text(NEW)), NEW, CONFIG).prices
    row = prices.row(by_predicate=pl.col("symbol") == "M&NFIN", named=True)
    assert row["date"] == date(2026, 12, 29)
    assert (row["open"], row["high"], row["low"]) == (351, 356.4, 347.25)
    assert (row["close"], row["prev_close"]) == (354.2, 350.5)
    assert row["volume"] == 640000


def test_only_company_shares_are_kept_and_the_rest_are_counted():
    parsed = parse_bhavcopy(zipped(csv_text(NEW)), NEW, CONFIG)
    assert parsed.prices["symbol"].to_list() == [
        "21STDEMO",
        "ACORN",
        "AMBERTECH",
        "FERNDVR",
        "GINGER",
        "GINGERDVR",
        "M&NFIN",
        "RIVERIND",
        "VELVET",
    ]
    assert parsed.exclusions == [
        Exclusion(reason="not a company ISIN", series="EQ", rows=1),
        Exclusion(reason="not a share ISIN", series="BE", rows=1),
        Exclusion(reason="series", series="GB", rows=1),
        Exclusion(reason="series", series="SM", rows=1),
    ]


def test_a_share_and_a_bond_can_have_the_same_symbol():
    parsed = parse_bhavcopy(zipped(csv_text(OLD)), OLD, CONFIG)
    shares = parsed.prices.filter(pl.col("symbol") == "M&NFIN")
    assert shares["series"].to_list() == ["EQ"]
    assert Exclusion(reason="series", series="N3", rows=1) in parsed.exclusions


def test_missing_isin_column_is_reported():
    lines = [line.split(",") for line in csv_text(OLD).splitlines()]
    text = "\n".join(",".join(cells[:12]) for cells in lines)
    parsed = parse_bhavcopy(zipped(text), OLD, CONFIG)
    assert [issue.check for issue in parsed.issues] == ["missing_isin"]
    assert "RIVERIND" in parsed.prices["symbol"].to_list()
    assert parsed.prices["isin"].null_count() == parsed.prices.height


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        (NEW, "ClsPric", "Close", "missing columns.*ClsPric"),
        (OLD, "PREVCLOSE", "PREV", "missing columns.*PREVCLOSE"),
        (OLD, "204.6", "abc", "bad close.*'abc' for RIVERIND"),
        (OLD, "204.6", "", "bad close.*None for RIVERIND"),
        (OLD, "204.6", "NaN", "bad close.*'NaN'"),
        (OLD, "204.6", "inf", "bad close.*'inf'"),
        (OLD, "120000", "1200.5", "bad volume.*'1200.5'"),
        (OLD, "INE906Z01023", "", "bad isin.*RIVERIND"),
        (OLD, "05-JUL-2024,3210", "04-JUL-2024,3210", "expected only 2024-07-05"),
        (OLD, "05-JUL-2024,3210", "2024/07/05,3210", "bad date"),
        (OLD, "GINGERDVR,BE", "GINGER,BE", "repeated symbol and series.*GINGER"),
        (NEW, "CM,NSE,STK,901", "FO,NSE,STK,901", "Sgmt should be CM"),
    ],
)
def test_bad_files_are_refused_whole(name: str, old: str, new: str, message: str):
    with pytest.raises(ParseError, match=message):
        parse_bhavcopy(edited(name, old, new), name, CONFIG)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"<html>Access denied</html>", "not a readable zip"),
        (b"", "not a readable zip"),
        (zipped("x", members=("a.csv", "b.csv")), "expected one CSV"),
        (zipped("x", members=("a.exe",)), "expected one CSV"),
        (zipped(""), "not a readable CSV"),
        (zipped(csv_text(OLD).splitlines()[0]), "found \\[\\]"),
        (zipped(csv_text(OLD))[:300], "not a readable zip"),
    ],
)
def test_broken_downloads_are_refused(content: bytes, message: str):
    with pytest.raises(ParseError, match=message):
        parse_bhavcopy(content, OLD, CONFIG)


def test_oversized_files_are_refused():
    limits = CONFIG.limits.model_copy(update={"max_csv_bytes": 100})
    config = CONFIG.model_copy(update={"limits": limits})
    with pytest.raises(ParseError, match="larger than 100 bytes"):
        parse_bhavcopy(zipped(csv_text(OLD)), OLD, config)


def test_dates_come_from_file_names():
    assert date_from_name(NEW) == date(2026, 12, 29)
    assert date_from_name(OLD) == date(2024, 7, 5)


@pytest.mark.parametrize(
    "name", ["prices.csv", "cm05XXX2024bhav.csv.zip", "cm31FEB2024bhav.csv.zip"]
)
def test_unknown_file_names_are_refused(name: str):
    with pytest.raises(ParseError):
        date_from_name(name)


@pytest.mark.parametrize(("name", "shares"), [(NEW, 2652), (OLD, 1977)])
def test_full_sample_files(name: str, shares: int):
    path: Path = PROJECT_ROOT / "samples" / name
    if not path.exists():
        pytest.skip("the full NSE files are not in git")
    parsed = parse_bhavcopy(path.read_bytes(), name, CONFIG)
    assert parsed.prices.height == shares
    assert parsed.issues == []
