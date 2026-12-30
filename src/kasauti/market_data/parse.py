"""Parse NSE end-of-day price files ("bhavcopy"), old and new formats."""

import io
import re
import zipfile
import zlib
from dataclasses import dataclass
from datetime import date

import polars as pl

from kasauti.market_data.models import (
    PRICE_KEY,
    PRICE_SCHEMA,
    Exclusion,
    Issue,
    MarketDataConfig,
    Severity,
    ShareRules,
)

NEW_NAME = re.compile(r"BhavCopy_NSE_CM_0_0_0_(\d{4})(\d{2})(\d{2})_F_0000\.csv\.zip")
OLD_NAME = re.compile(r"cm(\d{2})([A-Z]{3})(\d{4})bhav\.csv\.zip")
MONTHS = [
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
]
FLOATS = [name for name, kind in PRICE_SCHEMA.items() if kind == pl.Float64]


class ParseError(ValueError):
    """The file cannot be read safely. None of its rows are used."""


@dataclass(frozen=True, slots=True)
class Format:
    columns: dict[str, str]  # File column to stored column
    date_format: str
    constants: dict[str, str]  # Columns that must hold one known value
    optional: frozenset[str] = frozenset()


NEW_FORMAT = Format(
    columns={
        "TradDt": "date",
        "TckrSymb": "symbol",
        "SctySrs": "series",
        "ISIN": "isin",
        "OpnPric": "open",
        "HghPric": "high",
        "LwPric": "low",
        "ClsPric": "close",
        "PrvsClsgPric": "prev_close",
        "TtlTradgVol": "volume",
        "TtlTrfVal": "turnover",
    },
    date_format="%Y-%m-%d",
    constants={"Sgmt": "CM", "Src": "NSE", "FinInstrmTp": "STK"},
)
OLD_FORMAT = Format(
    columns={
        "TIMESTAMP": "date",
        "SYMBOL": "symbol",
        "SERIES": "series",
        "ISIN": "isin",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "CLOSE": "close",
        "PREVCLOSE": "prev_close",
        "TOTTRDQTY": "volume",
        "TOTTRDVAL": "turnover",
    },
    date_format="%d-%b-%Y",
    constants={},
    optional=frozenset({"ISIN"}),
)


@dataclass(frozen=True, slots=True)
class ParsedFile:
    prices: pl.DataFrame
    exclusions: list[Exclusion]
    issues: list[Issue]


def date_from_name(name: str) -> date:
    """Read the trading date from an NSE file name."""
    try:
        if match := NEW_NAME.fullmatch(name):
            year, month, day = map(int, match.groups())
            return date(year, month, day)
        if match := OLD_NAME.fullmatch(name):
            day, month_name, year = match.groups()
            return date(int(year), MONTHS.index(month_name) + 1, int(day))
    except ValueError as error:
        raise ParseError(f"{name}: the date in the file name is not valid") from error
    raise ParseError(f"{name}: not a known NSE price file name")


def parse_bhavcopy(content: bytes, name: str, config: MarketDataConfig) -> ParsedFile:
    """Parse one zipped price file into PRICE_SCHEMA, keeping company shares.

    Raises ParseError if any row is unreadable, so a file is used whole or not
    at all.
    """
    expected_date = date_from_name(name)
    raw = _read_csv(_unzip(content, name, config.limits.max_csv_bytes), name)
    layout = _detect_format(raw, name)
    _check_constants(raw, layout, name)
    issues = []

    if missing := layout.optional - set(raw.columns):
        raw = raw.with_columns(pl.lit(None, pl.String).alias(c) for c in missing)
        issues.append(
            Issue(
                severity=Severity.WARNING,
                check="missing_isin",
                detail="no ISIN column, so funds and rights cannot be told apart",
                day=expected_date,
                source_file=name,
            )
        )
    text = raw.select(
        pl.col(column).str.strip_chars().replace("", None).alias(stored)
        for column, stored in layout.columns.items()
    )
    may_be_null = {layout.columns[column] for column in missing}
    prices = _convert(text, layout, name, may_be_null)

    if (dates := prices["date"].unique().to_list()) != [expected_date]:
        raise ParseError(f"{name}: expected only {expected_date}, found {dates}")
    if (repeated := prices.filter(prices.select(PRICE_KEY).is_duplicated())).height:
        symbols = repeated["symbol"].unique().sort().to_list()
        raise ParseError(f"{name}: repeated symbol and series for {symbols[:5]}")

    kept, exclusions = _keep_shares(prices, config.shares)
    if kept.is_empty():
        raise ParseError(f"{name}: contains no company shares")
    return ParsedFile(kept.sort(PRICE_KEY), exclusions, issues)


def _unzip(content: bytes, name: str, max_bytes: int) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
                found = [member.filename for member in members]
                raise ParseError(f"{name}: expected one CSV inside, found {found}")
            with archive.open(members[0]) as file:
                data = file.read(max_bytes + 1)
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        NotImplementedError,
        RuntimeError,
    ) as error:
        raise ParseError(f"{name}: not a readable zip file ({error})") from error
    if len(data) > max_bytes:
        raise ParseError(f"{name}: larger than {max_bytes} bytes when unzipped")
    return data


def _read_csv(data: bytes, name: str) -> pl.DataFrame:
    try:
        frame = pl.read_csv(data, infer_schema=False)
    except pl.exceptions.PolarsError as error:
        raise ParseError(f"{name}: not a readable CSV ({error})") from error
    return frame.rename({column: column.strip() for column in frame.columns})


def _detect_format(frame: pl.DataFrame, name: str) -> Format:
    layout = NEW_FORMAT if "TradDt" in frame.columns else OLD_FORMAT
    required = (set(layout.columns) | set(layout.constants)) - layout.optional
    if missing := required - set(frame.columns):
        raise ParseError(f"{name}: missing columns {sorted(missing)}")
    return layout


def _check_constants(frame: pl.DataFrame, layout: Format, name: str) -> None:
    for column, value in layout.constants.items():
        if (found := frame[column].unique().to_list()) != [value]:
            raise ParseError(f"{name}: {column} should be {value}, found {found[:5]}")


def _convert(
    text: pl.DataFrame, layout: Format, name: str, may_be_null: set[str]
) -> pl.DataFrame:
    """Convert text to typed columns, failing on any value that does not fit."""
    typed = text.with_columns(
        # NSE wrote the year of 13 July 2020 with two digits.
        pl.col("date")
        .str.replace(r"^(\d{2}-[A-Za-z]{3})-(\d{2})$", "${1}-20${2}")
        .str.to_date(layout.date_format, strict=False),
        pl.col("volume").cast(pl.Int64, strict=False),
        pl.col(FLOATS).cast(pl.Float64, strict=False),
    ).with_columns(
        # "NaN" and "inf" are valid floats but not valid prices.
        pl.when(pl.col(FLOATS).is_finite()).then(pl.col(FLOATS))
    )
    for column in typed.columns:
        if column in may_be_null:
            continue
        bad = typed[column].is_null()
        if bad.any():
            row = text.filter(bad).row(0, named=True)
            raise ParseError(
                f"{name}: {bad.sum()} rows with a bad {column}, "
                f"such as {row[column]!r} for {row['symbol']}"
            )
    return typed.with_columns(source_file=pl.lit(name)).select(
        pl.col(column).cast(kind) for column, kind in PRICE_SCHEMA.items()
    )


def _keep_shares(
    prices: pl.DataFrame, rules: ShareRules
) -> tuple[pl.DataFrame, list[Exclusion]]:
    isin = pl.col("isin")
    reason = (
        pl.when(~pl.col("series").is_in(rules.series))
        .then(pl.lit("series"))
        .when(~isin.str.slice(0, 3).is_in(rules.isin_prefixes))
        .then(pl.lit("not a company ISIN"))
        .when(~isin.str.slice(7, 2).is_in(rules.isin_security_types))
        .then(pl.lit("not a share ISIN"))
    )
    marked = prices.with_columns(reason=reason)
    counts = (
        marked.filter(pl.col("reason").is_not_null())
        .group_by("reason", "series")
        .agg(rows=pl.len())
        .sort("reason", "series")
    )
    kept = marked.filter(pl.col("reason").is_null()).drop("reason")
    return kept, [Exclusion(**row) for row in counts.iter_rows(named=True)]
