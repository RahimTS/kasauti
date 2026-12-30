from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest
from bhavcopy import CONFIG, FIXTURES, OLD, csv_text, zipped
from hypothesis import given, settings
from hypothesis import strategies as st

from kasauti.market_data import PRICE_SCHEMA, prepare_prices
from kasauti.market_data.adjust import (
    adjust_prices,
    check_actions,
    check_gaps,
    check_isin_changes,
    value_rights,
)
from kasauti.market_data.history import SPAN_SCHEMA
from kasauti.market_data.models import ActionKind, CorporateAction, Severity

RULES = CONFIG.actions


def day(number: int) -> date:
    return date(2024, 7, number)


def action(number: int, ratio: Fraction | int, kind=ActionKind.SPLIT):
    ratio = Fraction(ratio)
    return CorporateAction(
        symbol="A",
        ex_date=day(number),
        kind=kind,
        text="",
        new_shares=ratio.numerator,
        old_shares=ratio.denominator,
    )


def table(*rows: tuple[int, float], stock: str = "S") -> pl.DataFrame:
    """Build prices from (day, price). The previous close is the row before."""
    records, previous = [], rows[0][1]
    for number, price in rows:
        records.append(
            {
                "date": day(number),
                "symbol": "A",
                "series": "EQ",
                "isin": None,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "prev_close": previous,
                "volume": 100,
                "turnover": price * 100,
                "source_file": "test",
            }
        )
        previous = price
    frame = pl.DataFrame(records, schema=PRICE_SCHEMA)
    return frame.with_columns(security_id=pl.lit(stock))


def test_split_adjusts_only_days_before_the_ex_date():
    prices = table((1, 100.0), (2, 100.0), (3, 20.0), (4, 21.0))
    result = adjust_prices(prices, {"S": [action(3, 5)]})
    assert result["adj_close"].to_list() == [20.0, 20.0, 20.0, 21.0]
    assert result["adj_volume"].to_list() == [500.0, 500.0, 100.0, 100.0]
    assert result["close"].to_list() == [100.0, 100.0, 20.0, 21.0]


def test_events_on_different_days_build_up():
    prices = table((1, 100.0), (2, 50.0), (3, 10.0))
    result = adjust_prices(prices, {"S": [action(3, 5), action(2, 2)]})
    assert result["adj_close"].to_list() == [10.0, 10.0, 10.0]


def test_split_and_bonus_on_one_day_combine():
    prices = table((1, 686.5), (2, 36.05))
    events = [action(2, 10), action(2, 2, ActionKind.BONUS)]
    result = adjust_prices(prices, {"S": events})
    assert result["adj_close"][0] == pytest.approx(34.325)


def test_consolidation_raises_earlier_prices():
    result = adjust_prices(
        table((1, 1.0), (2, 10.0)), {"S": [action(2, Fraction(1, 10))]}
    )
    assert result["adj_close"].to_list() == [10.0, 10.0]


def test_other_stocks_are_not_touched():
    prices = pl.concat([table((1, 100.0)), table((1, 50.0), stock="T")])
    result = adjust_prices(prices, {"S": [action(2, 5)]})
    factors = dict(result.select("security_id", "adj_factor").iter_rows())
    assert factors == {"S": 0.2, "T": 1.0}


def test_no_events_leave_prices_unchanged():
    result = adjust_prices(table((1, 100.0)), {})
    assert result["adj_close"].to_list() == [100.0]


ratios = st.fractions(Fraction(1, 10), 10, max_denominator=10)


@settings(deadline=None)  # Timing varies when test files run side by side
@given(st.dictionaries(st.integers(2, 9), ratios, max_size=4))
def test_a_flat_price_has_no_false_returns(events: dict[int, Fraction]):
    """A holding worth the same throughout must show no gain or loss."""
    rows, price = [], 1000.0
    for number in range(1, 10):
        price /= float(events.get(number, 1))
        rows.append((number, price))
    actions = {"S": [action(number, ratio) for number, ratio in events.items()]}
    prices = table(*rows)
    result = adjust_prices(prices, actions)
    assert result["adj_close"].to_list() == pytest.approx([price] * 9)
    traded = result["adj_close"] * result["adj_volume"]
    assert traded.to_list() == pytest.approx(prices["turnover"].to_list())
    assert check_actions(prices, actions, RULES).issues == []


def test_matching_price_move_is_explained():
    prices = table((1, 100.0), (2, 22.0))
    result = check_actions(prices, {"S": [action(2, 5)]}, RULES)
    assert result.issues == []
    assert result.explained == {(day(2), "A")}


@pytest.mark.parametrize("price", [100.0, 26.0, 14.0])
def test_wrong_factor_is_flagged(price: float):
    result = check_actions(table((1, 100.0), (2, price)), {"S": [action(2, 5)]}, RULES)
    [issue] = result.issues
    assert (issue.check, issue.severity) == ("action_price_mismatch", Severity.ERROR)
    assert result.explained == set()


@pytest.mark.parametrize(
    ("price", "rejected"), [(100.0, True), (60.0, True), (40.0, False), (14.0, False)]
)
def test_a_split_that_did_not_happen_is_rejected(price: float, rejected: bool):
    # The split says 20. Halfway in ratio between 20 and 100 is 44.7.
    result = check_actions(table((1, 100.0), (2, price)), {"S": [action(2, 5)]}, RULES)
    assert result.mismatched == [("S", day(2))]
    assert (result.rejected == {("S", day(2))}) == rejected


def test_already_adjusted_previous_close_is_accepted():
    prices = table((1, 100.0), (2, 20.0)).with_columns(prev_close=pl.lit(20.0))
    assert check_actions(prices, {"S": [action(2, 5)]}, RULES).issues == []


def test_event_is_checked_on_the_next_trading_day():
    result = check_actions(table((1, 100.0), (4, 20.0)), {"S": [action(2, 5)]}, RULES)
    assert result.explained == {(day(4), "A")}


def test_event_with_no_price_nearby_is_reported_as_unchecked():
    result = check_actions(table((1, 100.0), (20, 3.0)), {"S": [action(2, 5)]}, RULES)
    assert [issue.check for issue in result.issues] == ["action_unchecked"]
    assert result.explained == set()


def isin_change(first_new: int = 11) -> pl.DataFrame:
    rows = [
        ("S", "A", "INE00AA01011", day(1), day(10)),
        ("S", "A", "INE00AA01029", day(first_new), day(30)),
    ]
    return pl.DataFrame(rows, schema=SPAN_SCHEMA, orient="row")


def test_isin_change_needs_a_split():
    assert check_isin_changes(isin_change(), {"S": [action(11, 5)]}, RULES) == []
    bonus = {"S": [action(11, 2, ActionKind.BONUS)]}
    for actions in ({}, bonus, {"S": [action(25, 5)]}):
        [issue] = check_isin_changes(isin_change(), actions, RULES)
        assert issue.check == "isin_change_without_split"


@pytest.mark.parametrize(
    ("last", "opened", "flagged"),
    [
        (100.0, 75.0, False),
        (100.0, 74.0, True),
        (100.0, 125.0, False),
        (100.0, 126.0, True),
        (0.10, 0.15, False),  # One price step
        (0.50, 0.70, False),
        (0.50, 0.80, True),
    ],
)
def test_large_gaps_without_a_reason_are_flagged(
    last: float, opened: float, flagged: bool
):
    prices = adjust_prices(table((1, last), (2, opened)), {})
    none = pl.DataFrame(schema={"security_id": pl.String, "date": pl.Date})
    issues, found = check_gaps(prices, none, RULES)
    assert [(i.check, i.day) for i in issues] == [("unexplained_gap", day(2))] * flagged
    assert found.rows() == [("S", day(2))] * flagged


def test_gaps_with_a_reason_are_not_flagged():
    none = pl.DataFrame(schema={"security_id": pl.String, "date": pl.Date})
    split = adjust_prices(
        table((1, 100.0), (2, 100.0), (3, 20.0)), {"S": [action(3, 5)]}
    )
    assert check_gaps(split, none, RULES)[0] == []
    demerged = adjust_prices(table((1, 100.0), (2, 20.0)), {})
    known = pl.DataFrame({"security_id": ["S"], "date": [day(2)]})
    assert check_gaps(demerged, known, RULES)[0] == []


def test_gaps_are_measured_in_rupees_of_the_day():
    # A later 1:100 split makes the adjusted gap only 0.05 rupees.
    prices = table((1, 10.0), (2, 15.0), (3, 0.15))
    none = pl.DataFrame(schema={"security_id": pl.String, "date": pl.Date})
    issues, _ = check_gaps(adjust_prices(prices, {"S": [action(3, 100)]}), none, RULES)
    assert [i.day for i in issues] == [day(2)]


def test_gaps_are_not_measured_between_stocks():
    both = pl.concat([table((1, 100.0)), table((2, 20.0), stock="T")])
    none = pl.DataFrame(schema={"security_id": pl.String, "date": pl.Date})
    assert check_gaps(adjust_prices(both, {}), none, RULES)[0] == []


def rights(number: int, text: str, face_value: int | None = 10) -> CorporateAction:
    return CorporateAction(
        symbol="A",
        ex_date=day(number),
        kind=ActionKind.RIGHTS,
        text=text,
        face_value=Decimal(face_value) if face_value else None,
    )


def split(number: int, old: int, new: int) -> CorporateAction:
    text = f"Face Value Split From Rs {old} To Rs {new}"
    return action(number, Fraction(old, new)).model_copy(update={"text": text})


def valued(prices: pl.DataFrame, *actions: CorporateAction):
    by_stock, issues = value_rights(prices, {"S": list(actions)}, RULES)
    [found] = [a for a in by_stock["S"] if a.kind is ActionKind.RIGHTS]
    [issue] = issues
    assert (issue.check == "adjusted_rights") == (found.factor is not None)
    return found.factor, issue.detail


ONE_FOR_ONE = "Rights 1:1 @ Premium Rs 40/-"


def test_rights_factor_follows_the_spec():
    # One new share at 10 + 40 = 50 for each held at 100: worth 75 each.
    prices = table((1, 100.0), (2, 75.0))
    assert valued(prices, rights(2, ONE_FOR_ONE))[0] == Fraction(3, 4)
    # Heritage Foods, January 2023, face value 5
    prices = table((1, 351.5), (2, 174.9))
    factor, _ = valued(prices, rights(2, "Rights 1:1 @ Premium Rs 0/-", 5))
    assert float(factor or 0) == pytest.approx(178.25 / 351.5)


def test_rights_use_the_ratio_the_right_way_round():
    # One new for three held: (3 x 100 + 60) / 4 = 90
    factor, _ = valued(
        table((1, 100.0), (2, 90.0)), rights(2, "Rights 1:3 @ Premium Rs 50/-")
    )
    assert factor == Fraction(9, 10)


def test_rights_use_the_prices_next_to_the_ex_date():
    prices = table((1, 160.0), (2, 100.0), (3, 75.0), (4, 40.0))
    assert valued(prices, rights(3, ONE_FOR_ONE))[0] == Fraction(3, 4)


def test_rights_priced_above_the_market_change_nothing():
    prices = table((1, 45.0), (2, 45.0))
    assert valued(prices, rights(2, ONE_FOR_ONE))[0] == 1


def test_rights_adjust_earlier_prices_and_leave_no_false_return():
    prices = table((1, 100.0), (2, 75.0))
    by_stock, _ = value_rights(prices, {"S": [rights(2, ONE_FOR_ONE)]}, RULES)
    assert adjust_prices(prices, by_stock)["adj_close"].to_list() == [75.0, 75.0]


@pytest.mark.parametrize(
    ("opened", "adjusted"), [(82.4, True), (82.6, False), (67.6, True), (67.4, False)]
)
def test_rights_must_fit_the_price(opened: float, adjusted: bool):
    factor, detail = valued(table((1, 100.0), (2, opened)), rights(2, ONE_FOR_ONE))
    assert (factor is not None) == adjusted
    assert ("from what the terms suggest" in detail) != adjusted


def test_rights_use_the_face_value_on_the_day():
    prices = table((1, 100.0), (5, 75.0), (9, 75.0))
    text = "Rights 1:1 @ Premium Rs 40/-"
    # The listed value of 1 is from after the split on day 9.
    assert valued(prices, rights(5, text, 1), split(9, 10, 1))[0] == Fraction(3, 4)
    # The latest split before the rights issue decides.
    before = [split(2, 10, 5), split(4, 5, 2), split(9, 2, 1)]
    assert valued(prices, rights(5, text, 1), *before)[0] == Fraction(71, 100)


@pytest.mark.parametrize(
    ("prices", "others", "text", "face_value", "reason"),
    [
        (table((1, 100.0), (2, 75.0)), [], "Rights 1:1", 10, "unclear"),
        (table((1, 100.0), (2, 75.0)), [], ONE_FOR_ONE, None, "face value"),
        (table((1, 100.0), (2, 75.0)), [action(2, 2)], ONE_FOR_ONE, 10, "same day"),
        (table((2, 75.0)), [], ONE_FOR_ONE, 10, "no price"),
        (table((1, 100.0), (20, 75.0)), [], ONE_FOR_ONE, 10, "no price"),
    ],
)
def test_unclear_rights_are_left_unadjusted(prices, others, text, face_value, reason):
    factor, detail = valued(prices, rights(2, text, face_value), *others)
    assert factor is None
    assert reason in detail


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Made-up prices for 5 July, and for 4 July before the splits."""
    before = csv_text(OLD).replace("05-JUL-2024", "04-JUL-2024")
    for old, new in [
        ("202,209.5,198.4,204.6,204.1,1000,120000,24500000",
         "1000,1000,1000,1000,1000,1000,100,100000"),
        ("41.2,41.2,41.2,41.2,41.2,800,90000,3708000",
         "800,800,800,800,800,800,100,80000"),
    ]:  # fmt: skip
        assert old in before
        before = before.replace(old, new)
    raw = tmp_path / "raw"
    (raw / "bhavcopy").mkdir(parents=True)
    (raw / "bhavcopy" / OLD).write_bytes(zipped(csv_text(OLD)))
    (raw / "bhavcopy" / "cm04JUL2024bhav.csv.zip").write_bytes(zipped(before))
    return tmp_path


def add_actions(data_dir: Path) -> None:
    folder = data_dir / "raw" / "corporate_actions"
    folder.mkdir()
    sample = "CF-CA-equities-sample.csv"
    (folder / sample).write_bytes((FIXTURES / sample).read_bytes())


def test_known_splits_adjust_correctly_end_to_end(data_dir: Path):
    without = prepare_prices(data_dir, CONFIG)
    crashes = [i.symbol for i in without.issues if i.check == "large_move"]
    assert crashes == ["RIVERIND", "VELVET"]

    add_actions(data_dir)
    data = prepare_prices(data_dir, CONFIG)
    assert not [i for i in data.issues if i.check == "large_move"]
    assert not [i for i in data.issues if i.severity is Severity.ERROR]
    assert data.data_version != without.data_version
    assert data.false_returns.is_empty()  # INDIGODEMO is not in the price extract

    closes = data.prices.sort("date").group_by("symbol").agg("adj_close")
    adjusted = dict(closes.iter_rows())
    assert adjusted["RIVERIND"] == pytest.approx([200, 204.6])
    assert adjusted["VELVET"] == pytest.approx([40, 41.2])


def test_events_that_distort_returns_are_listed(data_dir: Path):
    folder = data_dir / "raw" / "corporate_actions"
    folder.mkdir()
    rows = [
        '"GINGER","EQ","Rights 1:1 @ Premium Rs 0/-","05-Jul-2024"',
        '"COPPERTEX","EQ","Demerger","05-Jul-2024"',
        '"RIVERIND","EQ","Scheme Of Arrangement","05-Jul-2024"',
        '"M&NFIN","EQ","Bonus 1:1","05-Jul-2024"',
        '"VELVET","EQ","Bonus 1:1 And More","05-Jul-2024"',
        '"RIVERIND","EQ","Dividend - Rs 1 Per Share","05-Jul-2024"',
    ]
    header = '"SYMBOL","SERIES","PURPOSE","EX-DATE"'
    (folder / "x.csv").write_text("\n".join([header, *rows]))
    data = prepare_prices(data_dir, CONFIG)
    found = data.false_returns
    # The made-up bonus did not move the price, so it is not applied.
    bonus = data.prices.filter(pl.col("symbol") == "M&NFIN")
    assert bonus["adj_factor"].to_list() == [1.0, 1.0]
    assert data.actions["INE904Z01024"] == []
    assert sorted(found.select("security_id", "reason").iter_rows()) == [
        ("INE902Z01016", "demerger"),
        ("INE903Z01028", "rights"),
        ("INE904Z01024", "price mismatch"),
        ("INE906Z01023", "scheme"),
        ("INE908Z01023", "unreadable event"),
    ]


def test_rights_are_adjusted_end_to_end(data_dir: Path):
    before = prepare_prices(data_dir, CONFIG)
    folder = data_dir / "raw" / "corporate_actions"
    folder.mkdir()
    (folder / "x.csv").write_text(
        '"SYMBOL","SERIES","PURPOSE","FACE VALUE","EX-DATE"\n'
        '"M&NFIN","EQ","Rights 1:8 @ Premium Rs 192/-","2","05-Jul-2024"\n'
    )
    data = prepare_prices(data_dir, CONFIG)
    [issue] = [i for i in data.issues if i.check.endswith("_rights")]
    assert (issue.check, issue.symbol) == ("adjusted_rights", "M&NFIN")
    assert "INE904Z01024" not in data.false_returns["security_id"]

    def first_close(prices: pl.DataFrame) -> float:
        rows = prices.filter(pl.col("symbol") == "M&NFIN").sort("date")
        return rows["adj_close"][0]

    close = first_close(before.prices)
    assert first_close(data.prices) == pytest.approx((8 * close + 194) / 9)

    # The tolerance decides which rights are adjusted, so it is part of the data.
    rules = CONFIG.actions.model_copy(update={"rights_tolerance_pct": 0.01})
    stricter = CONFIG.model_copy(update={"actions": rules})
    assert prepare_prices(data_dir, stricter).data_version != data.data_version
