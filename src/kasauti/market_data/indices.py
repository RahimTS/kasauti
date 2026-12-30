"""Read index levels, with dividends reinvested, from files saved from NSE's site.

raw/indices/<index>_Historical_TR_<DDMMYYYY>to<DDMMYYYY>.csv
"""

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl

from kasauti.market_data.parse import ParseError
from kasauti.market_data.store import sha256

INDEX_SCHEMA = pl.Schema({"date": pl.Date, "level": pl.Float64})
FILE_NAME = re.compile(r"(?P<index>.+)_Historical_TR_(?P<first>\d{8})to(?P<last>\d{8})")
COLUMNS = ["IndexName", "Date", "Total Returns Index"]


@dataclass(frozen=True, slots=True)
class IndexHistory:
    name: str
    levels: pl.DataFrame  # INDEX_SCHEMA, one row per day in date order
    data_version: str  # Identifies the exact files


def load_index(folder: Path, name: str) -> IndexHistory:
    """Join every total return file for one index.

    Files may overlap if they agree. Raises ParseError for anything unreadable or
    contradictory, because a benchmark with a gap or a wrong level is misleading.
    """
    frames, versions = [], []
    for path in sorted(folder.glob("*.csv")):
        found = FILE_NAME.fullmatch(path.stem)
        if not found or found["index"] != name:
            continue
        content = path.read_bytes()
        frames.append(
            _parse(content, path.name, name, _day(found["first"]), _day(found["last"]))
        )
        versions.append(f"{path.name}:{sha256(content)}")
    if not frames:
        raise ParseError(f"no total return files for {name} in {folder}")
    levels = pl.concat(frames).unique().sort("date")
    if clashes := levels.filter(pl.col("date").is_duplicated())["date"].to_list():
        raise ParseError(f"{name}: files disagree on {clashes[0]}")
    return IndexHistory(name, levels, sha256("\n".join(versions).encode()))


def _parse(
    content: bytes, file_name: str, index: str, first: date, last: date
) -> pl.DataFrame:
    try:
        rows = pl.read_csv(content, infer_schema=False).select(COLUMNS)
        levels = rows.select(
            date=pl.col("Date").str.to_date("%d %b %Y"),
            level=pl.col("Total Returns Index").str.replace_all(",", "").cast(float),
        )
    except pl.exceptions.PolarsError as error:
        raise ParseError(f"{file_name}: {error}") from error
    if set(rows["IndexName"]) != {index}:
        raise ParseError(f"{file_name}: has rows that are not for {index}")
    good = pl.col("date").is_between(first, last) & (
        pl.col("level").is_finite() & (pl.col("level") > 0)
    )
    if bad := levels.filter(good.fill_null(value=False).not_()).rows():
        raise ParseError(f"{file_name}: unusable row {bad[0]}")
    return levels


def _day(text: str) -> date:
    return datetime.strptime(text, "%d%m%Y").date()
