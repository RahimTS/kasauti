from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest
from bhavcopy import CONFIG, FIXTURES

from kasauti.config import PROJECT_ROOT
from kasauti.market_data.actions import (
    dividend_amount,
    load_actions,
    match_actions,
    parse_actions,
    parse_purpose,
    rights_terms,
    split_face_values,
)
from kasauti.market_data.history import SPAN_SCHEMA
from kasauti.market_data.models import ActionKind, CorporateAction, Severity
from kasauti.market_data.parse import ParseError

SAMPLE = "CF-CA-equities-sample.csv"
SPLIT, BONUS = ActionKind.SPLIT, ActionKind.BONUS
HEADER = '"SYMBOL","SERIES","PURPOSE","EX-DATE"\n'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            (
                "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per "
                "Share"
            ),
            [(SPLIT, 10)],
        ),
        (
            (
                "Face Value Split (Sub-Division) - From Rs10/- Per Share To Rs 5/- Per "
                "Share"
            ),
            [(SPLIT, 2)],
        ),
        ("Face Value Split - From Rs 5 To Rs 2.50", [(SPLIT, 2)]),
        (
            "Consolidation - From Re 1/- Per Share To Rs 10/- Per Share",
            [(SPLIT, Fraction(1, 10))],
        ),
        ("Bonus 1:1", [(BONUS, 2)]),
        ("Bonus 1:2", [(BONUS, Fraction(3, 2))]),
        ("Bonus 3:1/Dividend - Rs 5 Per Share", [(BONUS, 4), ("dividend", None)]),
        (
            (
                "Annual General Meeting/Dividend - Rs 3 Per Share & Special Dividend Rs 2 "
                "Per Share"
            ),
            [("meeting", None), ("dividend", None), ("dividend", None)],
        ),
        (
            "Annual General Meeting/Dividend - Rs5 Per Sh/",
            [("meeting", None)] + [("dividend", None)],
        ),
        ("Interim Dividend - Rs 5/- Per Share", [("dividend", None)]),
        ("Rights 1:4 @ Premium Rs 1.33/-", [("rights", None)]),
        ("Extra-Ordinary General Meeting", [("meeting", None)]),
        ("Buy Back", [("buyback", None)]),
        ("Demerger", [("demerger", None)]),
        # Real misspellings
        ("Bonus- 1:2", [(BONUS, Fraction(3, 2))]),
        ("Scheme Of Demerger", [("demerger", None)]),
        ("De-Merger", [("demerger", None)]),
        ("Buy-Back", [("buyback", None)]),
        ("Interm Dividned - Rs 7 Per Share", [("dividend", None)]),
        ("Int Div-Rs 0.5 Per Sh", [("dividend", None)]),
        ("Annual General Me0etingdividend - Rs 1.2", [("dividend", None)]),
        ("Agm/Spl Div- Rs.5/- Div-7.5/-", [("meeting", None), ("dividend", None)]),
        ("Extra- Ordinary General Meting", [("meeting", None)]),
        ("Annual Generalmeeting", [("meeting", None)]),
        ("Annual Book Closure", [("meeting", None)]),
        ("Buy Back-Tender Offer", [("buyback", None)]),
        # Wording from 2012 to 2019
        ("Fv Splt Frm Rs 10 To Rs 2", [(SPLIT, 5)]),
        ("Face Value Split Rs.10/- To Rs.2/-", [(SPLIT, 5)]),
        ("Face Valus Split (Sub-Division) - From Rs 10/- Per To Rs 2/-", [(SPLIT, 5)]),
        ("Face Value Split (Sub-Division): From Rs 10/- To Re 1/- Each", [(SPLIT, 10)]),
        ("Sub-Division From Rs 10/- Per Share To Rs 2/- Per Share", [(SPLIT, 5)]),
        (
            "Bonus 1:1 And Face Value Split From Rs.10/- To Re.1/-",
            [(BONUS, 2), (SPLIT, 10)],
        ),
        ("Face Value Split (Sub Division) - From Rs 10/- To Re 1/-", [(SPLIT, 10)]),
        (
            "Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share",
            [(SPLIT, Fraction(1, 10))],
        ),
        ("Bonus Issue 1 : 1", [(BONUS, 2)]),
        (
            "Bonus 1:2 And Dividend Rs.8/-",
            [(BONUS, Fraction(3, 2)), ("dividend", None)],
        ),
        (
            "Interim Div - Rs 6/- + Face Value Split Rs 10 To Rs 5",
            [("dividend", None), (SPLIT, 2)],
        ),
        ("Bonus 1:10 (Revised)", [(BONUS, Fraction(11, 10))]),
        ("Annual General Meeting (Bc Dates Revised)", [("meeting", None)]),
    ],
)
def test_known_wording(text: str, expected: list):
    assert parse_purpose(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Something New",
        "Bonus",
        "Bonus 0:1",
        "Bonus 1:0",
        "Bonus Debentures 1:1",
        "Bonus 1:1 And More",
        "Bonus 1:1 (Trust Shares)",
        "Bonus Preference Shares 21:1",
        "Capital Reduction Rs 10 To Rs 3.30 / Consolidation Rs 3.30 To Rs.10",
        "Fv Splt",
        "Face Value Split From Rs 10 To Rs 10",
        "Face Value Split From Rs 10 To Rs 0",
        "Face Value Split",
        "Capital Reduction",
        "Bonus Ncrps 1:116",
        "Sub-Division",
        "Division Of Business",
        "Dividend Pursuant To Scheme",
        "Dividend And Demerger",
        "Merger",
        "Annual General Meeting/Stock Split 1:5",
    ],
)
def test_unclear_wording_is_not_guessed(text: str):
    assert parse_purpose(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rights 1:1 @ Premium Rs 48/-", (1, 1, 48)),
        ("Rights 17:74@ Premium Rs 55 Per Share", (17, 74, 55)),
        ("Rights Issue 4:17@ Premium Rs 390/-", (4, 17, 390)),
        ("Rights 11: 50 @ Premium Rs 0/-", (11, 50, 0)),
        ("Rights 9:77 Partly Paid @ Premium Rs 100/-", (9, 77, 100)),
        ("Rights 7:10 @ Prm Rs 102/-", (7, 10, 102)),
        ("Rights 1:9 @ Premium 91", (1, 9, 91)),
        ("Rights 161:250 @ Premium Re 0.45 /-", (161, 250, Fraction("0.45"))),
        ("Annual General Meeting/Rights 1:2 @ Premium Rs 5/-", (1, 2, 5)),
        ("Rights 8:29 @ Premium Rs.315/- Per Equity Share", (8, 29, 315)),
        ("Right Issue 1:15 @ Premium Of Rs 333 Per Share", (1, 15, 333)),
        ("Rights 18:91 @ Prem Rs 740", (18, 91, 740)),
        ("Rights - 2:3@ Par", (2, 3, 0)),
        ("Rights : 24:10 At Par", (24, 10, 0)),
        ("Rights 27:47", None),  # No price
        ("Rights 0:1 @ Premium Rs 5/-", None),
        ("Rights 1:50 @ Premium Rs 175  With 6 Warrants For 50 Equity Shares", None),
        ("Rights:14 Compulosry Convertible Debentures For Every 15 Shares", None),
        ("Rights 1:2 @ Premium Rs 5/-/Rights 1:3 @ Premium Rs 5/-", None),
    ],
)
def test_rights_terms(text: str, expected: tuple | None):
    assert rights_terms(text) == expected


@pytest.mark.parametrize(
    ("text", "amount"),
    [
        ("Interim Dividend - Rs 5/- Per Share", "5"),
        ("Annual General Meeting/Dividend - Rs5.50 Per Sh/", "5.50"),
        ("Dividend - Rs 3 Per Share & Special Dividend Rs 2 Per Share", "5"),
        ("Interim Dividend - Rs 2 Per Share Special Dividend - Rs.1.25", "3.25"),
        ("Bonus 3:1/Dividend - Re 1 Per Share", "1"),
        ("Rights 1:2 @ Premium Rs 90/-/Dividend Rs -2", "2"),
        ("Dividend - Final Rs 22 + Special Rs 10", "32"),
        ("Interim Dividend", None),
        # The wordings below are NSE's own
        ("Interim Dividend 3 Per Share", "3"),
        ("Annual General Meeting/Dividend 12.50/-+Special Dividend 0.50/-", "13"),
        ("Agm/Spl Div- Rs.5/- Div-7.5/-", "12.5"),
        ("Annual General Meeting/Dividend Rs:- 5.50 Per Share", "5.50"),
        ("Dividend - Rs 6/- Per Share / Special Dividend - Rs 5/ -Per Share", "11"),
        ("Annual General Meeing/Ividend - Rs 6 Per Share", "6"),
        ("Div. Of Rs. 1.50/- Per Equity Share Of Rs. 10/- Each.", "1.50"),
        ("Interim Div. Of Re. 0.70/- Per Equity Share Re.1/- Each", "0.70"),
        ("Interim Dividend @ 12% On Equity Shares.", None),
        ("Annual General Meeting/Dividend - Rs 62..50/- Per Share", None),
        ("Dividend 2013", None),
        ("Dividend - R E 1 Per Share", None),
        ("Dividend - Rs 0 Per Share", None),
        ("Dividend - Rs 1,250 Per Share", None),
        ("Dividend - Rs.0125 Per Share", None),  # Genesys, 2019
        ("Dividend - Rs 125 Per Share Special Dividend 240 Per Share", "365"),
        ("Dividend - Rs 5 Per Share/Special Dividend 2 Per Share", "7"),
        ("Annual General Meeting", None),
    ],
)
def test_dividend_amounts(text: str, amount: str | None):
    assert dividend_amount(text) == (Decimal(amount) if amount else None)


def test_unclear_dividends_are_reported():
    actions = [event("A", 5, "Interim Dividend"), event("A", 6, "Dividend - Rs 2")]
    issues = match_actions(actions, spans(("S", "A", 1, 20))).issues
    unclear = [i for i in issues if i.check == "unclear_dividend"]
    assert [i.detail for i in unclear] == ["Interim Dividend"]


def test_face_values_of_a_split():
    text = "Bonus 1:1/Face Value Split From Rs 10/- Per Share To Rs 2.50/- Per Share"
    assert split_face_values(text) == (10, Fraction(5, 2))


@pytest.mark.parametrize(
    ("text", "value"), [("10", 10), ("2.5", Fraction(5, 2)), ("-", None), ("0", None)]
)
def test_face_value_is_read(text: str, value: Fraction | None):
    header = '"SYMBOL","SERIES","PURPOSE","EX-DATE","FACE VALUE"\n'
    row = f'"A","EQ","Bonus 1:1","05-Jul-2024","{text}"'
    [found] = parse_actions((header + row).encode(), "x.csv", CONFIG.shares).actions
    assert found.face_value == value


def test_factors_follow_the_spec():
    def factor(new: int, old: int) -> Fraction | None:
        return CorporateAction(
            symbol="A",
            ex_date=date(2024, 7, 5),
            kind=SPLIT,
            text="",
            new_shares=new,
            old_shares=old,
        ).factor

    assert factor(5, 1) == Fraction(2, 10)  # New face value 2, old 10
    assert factor(3, 2) == Fraction(2, 3)  # Bonus 1:2, so b / (a + b)


def test_sample_file():
    content = (FIXTURES / SAMPLE).read_bytes()
    parsed = parse_actions(content, SAMPLE, CONFIG.shares)
    found = [(a.symbol, a.kind, a.factor) for a in parsed.actions if a.factor]
    assert sorted(found) == [
        ("KIWI", SPLIT, Fraction(1, 2)),
        ("OLIVE", BONUS, Fraction(2, 3)),
        ("RIVERIND", SPLIT, Fraction(1, 5)),
        ("VELVET", BONUS, Fraction(1, 2)),
        ("VELVET", SPLIT, Fraction(1, 10)),
    ]
    assert parsed.excluded_rows == 1
    assert parsed.issues == []


@pytest.mark.parametrize(
    ("row", "severity", "kept"),
    [
        ('"A","EQ","Something New","05-Jul-2024"', Severity.WARNING, []),
        (
            '"A","EQ","Scheme Of Arrangement","05-Jul-2024"',
            Severity.ERROR,
            [ActionKind.SCHEME],
        ),
        (
            '"A","EQ","Bonus Debentures 1:1","05-Jul-2024"',
            Severity.ERROR,
            [ActionKind.SCHEME],
        ),
        (
            '"A","EQ","Scheme Of Arrangement/Capital Reduction","05-Jul-2024"',
            Severity.ERROR,
            [ActionKind.UNKNOWN],
        ),
        ('"A","EQ","Dividend - Rs 2 Per Share","-"', Severity.ERROR, []),
        ('"","EQ","Bonus","05-Jul-2024"', Severity.ERROR, []),
    ],
)
def test_unreadable_rows_are_reported(row: str, severity: Severity, kept: list):
    parsed = parse_actions((HEADER + row).encode(), "x.csv", CONFIG.shares)
    assert [(a.kind, a.factor) for a in parsed.actions] == [(k, None) for k in kept]
    assert [(i.check, i.severity) for i in parsed.issues] == [
        ("unparsed_action", severity)
    ]


@pytest.mark.parametrize("content", [b"", b"<html>no</html>", b'"SYMBOL","SERIES"\n'])
def test_bad_files_are_refused(content: bytes):
    with pytest.raises(ParseError):
        parse_actions(content, "x.csv", CONFIG.shares)


def test_bad_files_in_the_folder_are_reported_and_others_load(tmp_path: Path):
    (tmp_path / "a.csv").write_bytes((FIXTURES / SAMPLE).read_bytes())
    (tmp_path / "b.csv").write_bytes(b"<html>")
    (tmp_path / "c.txt").write_bytes(b"")
    loaded = load_actions(tmp_path, CONFIG.shares)
    assert loaded.actions
    assert [i.source_file for i in loaded.issues] == ["b.csv", "c.txt"]


def spans(*rows: tuple[str, str, int, int]) -> pl.DataFrame:
    """Build spans from (stock, symbol, first day, last day) in July 2024."""
    return pl.DataFrame(
        [
            (stock, symbol, None, date(2024, 7, first), date(2024, 7, last))
            for stock, symbol, first, last in rows
        ],
        schema=SPAN_SCHEMA,
        orient="row",
    )


def event(symbol: str, day: int, text: str = "Bonus 1:1") -> CorporateAction:
    events = parse_purpose(text)
    assert events
    [(kind, ratio)] = events
    return CorporateAction(
        symbol=symbol,
        ex_date=date(2024, 7, day),
        kind=kind,
        text=text,
        new_shares=ratio.numerator if ratio else None,
        old_shares=ratio.denominator if ratio else None,
    )


def test_event_listed_under_a_later_symbol_is_matched():
    history = spans(("S", "OLD", 1, 10), ("S", "NEW", 11, 20))
    matched = match_actions([event("NEW", 5)], history)
    assert list(matched.by_stock) == ["S"]
    assert matched.issues == []


def test_same_event_in_two_files_counts_once():
    history = spans(("S", "OLD", 1, 10), ("S", "NEW", 11, 20))
    actions = [event("NEW", 5), event("OLD", 5), event("NEW", 5)]
    assert len(match_actions(actions, history).by_stock["S"]) == 1


@pytest.mark.parametrize(
    ("history", "reason"),
    [
        (spans(("S", "B", 1, 20)), "no stock has"),
        (spans(("S", "A", 10, 20), ("T", "B", 1, 20)), "not trading then"),
        (spans(("S", "A", 1, 10), ("T", "C", 1, 9), ("T", "A", 11, 20)), "more than"),
    ],
)
def test_unmatched_split_or_bonus_is_an_error(history: pl.DataFrame, reason: str):
    matched = match_actions([event("A", 5)], history)
    assert matched.by_stock == {}
    [issue] = matched.issues
    assert (issue.check, issue.severity) == ("unmatched_action", Severity.ERROR)
    assert reason in issue.detail


def test_reused_symbol_goes_to_the_stock_trading_at_the_time():
    history = spans(("S", "A", 1, 10), ("T", "A", 11, 20))
    matched = match_actions([event("A", 5), event("A", 15)], history)
    assert {k: len(v) for k, v in matched.by_stock.items()} == {"S": 1, "T": 1}


def test_events_outside_the_data_are_left_alone():
    matched = match_actions([event("A", 1), event("A", 30)], spans(("S", "A", 5, 20)))
    assert (matched.by_stock, matched.issues) == ({}, [])


def test_dividends_and_demergers_are_reported_as_unadjusted():
    texts = ["Dividend - Rs 2 Per Share", "Demerger"]
    actions = [event("A", 5, text) for text in [*texts, "Annual General Meeting"]]
    issues = match_actions(actions, spans(("S", "A", 1, 20))).issues
    assert {issue.check for issue in issues} == {
        "unadjusted_dividend",
        "unadjusted_demerger",
    }


def test_full_july_file_is_fully_understood():
    name = "CF-CA-equities-01-07-2024-to-31-07-2024.csv"
    path = PROJECT_ROOT / "samples" / name
    if not path.exists():
        pytest.skip("the full NSE files are not in git")
    parsed = parse_actions(path.read_bytes(), name, CONFIG.shares)
    assert parsed.issues == []
    assert parsed.excluded_rows == 5
    assert sum(a.factor is not None for a in parsed.actions) == 11


def test_a_split_that_names_the_face_value_twice():
    text = "Bonus 1:1 / Face Value Split From 10/- To Face Value 2/-"  # Sharon Bio
    assert parse_purpose(text) == [(BONUS, Fraction(2)), (SPLIT, Fraction(5))]
