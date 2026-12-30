from datetime import date

import pytest

from kasauti.market_data import ParseError, load_index

HEADER = '"IndexName","Date","Total Returns Index","Net Total Return Index"'


def save(folder, rows, *, dates="01012021to31122021", name="NIFTY 500", kind="TR"):
    lines = [f'"{name}","{day}","{level}","1"' for day, level in rows]
    path = folder / f"{name}_Historical_{kind}_{dates}.csv"
    path.write_bytes("\r\n".join([HEADER, *lines]).encode())
    return path


def test_joins_files_in_date_order(tmp_path):
    save(tmp_path, [("04 Jan 2022", "120.5")], dates="01012022to31122022")
    save(tmp_path, [("04 Jan 2021", "1,110"), ("01 Jan 2021", "100")])
    index = load_index(tmp_path, "NIFTY 500")
    assert index.levels.rows() == [
        (date(2021, 1, 1), 100),
        (date(2021, 1, 4), 1110),
        (date(2022, 1, 4), 120.5),
    ]


def test_ignores_price_only_files_and_other_indices(tmp_path):
    save(tmp_path, [("01 Jan 2021", "100")])
    save(tmp_path, [("01 Jan 2021", "7")], kind="PR")
    save(tmp_path, [("01 Jan 2021", "8")], name="NIFTY 50")
    assert load_index(tmp_path, "NIFTY 500").levels["level"].to_list() == [100]


def test_overlapping_files_must_agree(tmp_path):
    save(tmp_path, [("01 Jan 2021", "100")])
    save(tmp_path, [("01 Jan 2021", "100.0")], dates="01012021to31012021")
    assert load_index(tmp_path, "NIFTY 500").levels.height == 1
    save(tmp_path, [("01 Jan 2021", "101")], dates="01012021to28022021")
    with pytest.raises(ParseError, match="disagree on 2021-01-01"):
        load_index(tmp_path, "NIFTY 500")


@pytest.mark.parametrize(
    "row",
    [
        ("01 Jan 2021", "0"),
        ("01 Jan 2021", "-5"),
        ("01 Jan 2021", "NaN"),
        ("01 Jan 2021", ""),
        ("01 Jan 2021", "abc"),
        ("2021-01-01", "100"),
        ("01 Jan 2022", "100"),  # Outside the dates in the file's name
        ("31 Dec 2020", "100"),
    ],
)
def test_refuses_an_unusable_row(tmp_path, row):
    save(tmp_path, [("04 Jan 2021", "100"), row])
    with pytest.raises(ParseError, match="NIFTY 500_Historical_TR"):
        load_index(tmp_path, "NIFTY 500")


def test_refuses_a_missing_level(tmp_path):
    path = save(tmp_path, [("01 Jan 2021", "100"), ("04 Jan 2021", "X")])
    path.write_text(path.read_text().replace('"X"', ""))
    with pytest.raises(ParseError, match="unusable row"):
        load_index(tmp_path, "NIFTY 500")


def test_refuses_another_index_inside_the_file(tmp_path):
    path = save(tmp_path, [("01 Jan 2021", "100"), ("04 Jan 2021", "101")])
    path.write_text(path.read_text().replace("NIFTY 500", "NIFTY 50", 1))
    with pytest.raises(ParseError, match="not for NIFTY 500"):
        load_index(tmp_path, "NIFTY 500")


def test_refuses_missing_columns_and_missing_files(tmp_path):
    with pytest.raises(ParseError, match="no total return files"):
        load_index(tmp_path, "NIFTY 500")
    path = save(tmp_path, [("01 Jan 2021", "100")])
    path.write_text(path.read_text().replace("Total Returns Index", "Close"))
    with pytest.raises(ParseError):
        load_index(tmp_path, "NIFTY 500")


def test_the_version_follows_the_contents(tmp_path):
    save(tmp_path, [("01 Jan 2021", "100")])
    before = load_index(tmp_path, "NIFTY 500").data_version
    assert load_index(tmp_path, "NIFTY 500").data_version == before
    save(tmp_path, [("01 Jan 2021", "101")])
    assert load_index(tmp_path, "NIFTY 500").data_version != before
