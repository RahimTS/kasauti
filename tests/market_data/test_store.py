from datetime import date
from pathlib import Path

import polars as pl
import pytest
from bhavcopy import CONFIG, NEW, OLD, csv_text, old_file, zipped

from kasauti.market_data import (
    PRICE_KEY,
    PRICE_SCHEMA,
    BuildReport,
    RawDataChangedError,
    Severity,
    build_prices,
    save_raw,
    scan_prices,
)


class Folders:
    def __init__(self, root: Path) -> None:
        self.raw = root / "raw"
        self.prices = root / "prices"

    def add(self, *files: tuple[str, bytes]) -> None:
        for name, content in files:
            save_raw(content, name, self.raw)

    def build(self) -> BuildReport:
        return build_prices(self.raw, self.prices, CONFIG)

    def days(self) -> list[date]:
        frame = scan_prices(self.prices).select(pl.col("date").unique().sort())
        return frame.collect()["date"].to_list()


@pytest.fixture
def folders(tmp_path: Path) -> Folders:
    return Folders(tmp_path)


def test_saving_the_same_file_twice_changes_nothing(folders: Folders):
    name, content = old_file("04JUL2024")
    assert save_raw(content, name, folders.raw) is True
    assert save_raw(content, name, folders.raw) is False


def test_a_saved_file_is_never_overwritten(folders: Folders):
    name, content = old_file("04JUL2024")
    folders.add((name, content))
    with pytest.raises(RawDataChangedError):
        save_raw(b"other", name, folders.raw)
    assert (folders.raw / name).read_bytes() == content
    assert [path.name for path in folders.raw.iterdir()] == [name]


def test_build_combines_both_formats_in_order(folders: Folders):
    folders.add((NEW, zipped(csv_text(NEW))), (OLD, zipped(csv_text(OLD))))
    report = folders.build()
    prices = scan_prices(folders.prices).collect()
    assert report.issues == ()
    assert report.rebuilt == (2024, 2026)
    assert prices.schema == PRICE_SCHEMA
    assert prices.height == sum(year.rows for year in report.years)
    assert prices.equals(prices.sort(PRICE_KEY))


def test_only_changed_years_are_rebuilt(folders: Folders):
    folders.add(old_file("29DEC2023"), old_file("04JUL2024"))
    first = folders.build()
    second = folders.build()
    assert first.rebuilt == (2023, 2024)
    assert second.rebuilt == ()
    assert second.data_version == first.data_version

    folders.add(old_file("05JUL2024"))
    third = folders.build()
    assert third.rebuilt == (2024,)
    assert third.data_version != first.data_version
    assert folders.days() == [date(2023, 12, 29), date(2024, 7, 4), date(2024, 7, 5)]


def test_rebuilding_from_scratch_gives_the_same_data(folders: Folders, tmp_path: Path):
    folders.add(old_file("04JUL2024"))
    folders.build()
    folders.add(old_file("03JUL2024"))
    stepwise = folders.build()
    fresh = build_prices(folders.raw, tmp_path / "fresh", CONFIG)
    assert fresh.data_version == stepwise.data_version
    assert (
        scan_prices(tmp_path / "fresh")
        .collect()
        .equals(scan_prices(folders.prices).collect())
    )


def test_an_unusable_file_is_reported_every_time_and_others_still_load(
    folders: Folders,
):
    folders.add(old_file("04JUL2024"), ("cm05JUL2024bhav.csv.zip", b"<html>"))
    for _ in range(2):
        report = folders.build()
        [issue] = report.issues
        assert issue.severity is Severity.ERROR
        assert issue.day == date(2024, 7, 5)
        assert folders.days() == [date(2024, 7, 4)]


def test_an_unusable_file_can_be_replaced(folders: Folders):
    name, content = old_file("05JUL2024")
    folders.add((name, b"<html>"))
    folders.build()
    (folders.raw / name).write_bytes(content)
    assert folders.build().issues == ()
    assert folders.days() == [date(2024, 7, 5)]


def test_changing_a_used_raw_file_stops_the_build(folders: Folders):
    name, _ = old_file("04JUL2024")
    folders.add(old_file("04JUL2024"))
    folders.build()
    altered = csv_text(OLD).replace("05-JUL-2024", "04-JUL-2024")
    (folders.raw / name).write_bytes(zipped(altered.replace("204.6", "204.7")))
    with pytest.raises(RawDataChangedError, match=name):
        folders.build()


@pytest.mark.parametrize("others", [[], ["05JUL2024"], ["29DEC2023"]])
def test_removing_a_used_raw_file_stops_the_build(folders: Folders, others: list[str]):
    folders.add(old_file("04JUL2024"), *(old_file(day) for day in others))
    folders.build()
    (folders.raw / old_file("04JUL2024")[0]).unlink()
    with pytest.raises(RawDataChangedError):
        folders.build()


def test_two_files_for_one_day_are_reported(folders: Folders):
    new_name = "BhavCopy_NSE_CM_0_0_0_20240705_F_0000.csv.zip"
    new_text = csv_text(NEW).replace("2026-12-29", "2024-07-05")
    folders.add((OLD, zipped(csv_text(OLD))), (new_name, zipped(new_text)))
    [issue] = folders.build().issues
    assert "already read" in issue.detail
    sources = scan_prices(folders.prices).select("source_file").unique().collect()
    assert sources.height == 1


def test_unknown_files_are_reported(folders: Folders):
    folders.add(old_file("04JUL2024"))
    (folders.raw / "notes.txt").write_text("hello")
    [issue] = folders.build().issues
    assert issue.check == "unknown_file"


def test_an_interrupted_build_is_redone(folders: Folders):
    folders.add(old_file("04JUL2024"))
    folders.build()
    (folders.prices / "2024.json").unlink()
    (folders.prices / "2024.parquet").write_bytes(b"half")
    assert folders.build().rebuilt == (2024,)
    assert folders.days() == [date(2024, 7, 4)]


def test_an_empty_folder_gives_an_empty_table(folders: Folders):
    assert folders.build().years == ()
    assert scan_prices(folders.prices).collect().schema == PRICE_SCHEMA


def test_changing_a_check_setting_does_not_rebuild(folders: Folders):
    folders.add(old_file("04JUL2024"))
    folders.build()
    checks = CONFIG.checks.model_copy(update={"large_move_pct": 50.0})
    config = CONFIG.model_copy(update={"checks": checks})
    assert build_prices(folders.raw, folders.prices, config).rebuilt == ()
