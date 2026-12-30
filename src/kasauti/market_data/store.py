"""Keep raw downloads unchanged, and build Parquet price files from them.

raw/bhavcopy/<NSE file name>     never changed once saved
derived/prices/<year>.parquet    rebuilt when that year's raw files change
derived/prices/<year>.json       what the Parquet file was built from
"""

import hashlib
import io
import os
from collections import defaultdict
from datetime import date
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from kasauti.market_data.models import (
    PRICE_KEY,
    PRICE_SCHEMA,
    Exclusion,
    Issue,
    MarketDataConfig,
    Severity,
)
from kasauti.market_data.parse import ParseError, date_from_name, parse_bhavcopy

# Raise this when a change to the parser changes its output.
PARSER_VERSION = 2


class RawDataChangedError(RuntimeError):
    """A raw file differs from the one already used, or has gone."""


class RawFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    sha256: str
    used: bool = True  # False if the file could not be parsed


class YearReport(BaseModel):
    """What one year's prices were built from, and every problem found."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    year: int
    fingerprint: str
    rows: int
    files: tuple[RawFile, ...]
    exclusions: tuple[Exclusion, ...]
    issues: tuple[Issue, ...]


class BuildReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    years: tuple[YearReport, ...]
    rebuilt: tuple[int, ...]
    folder_issues: tuple[Issue, ...]

    @property
    def issues(self) -> tuple[Issue, ...]:
        return self.folder_issues + tuple(i for year in self.years for i in year.issues)

    @property
    def data_version(self) -> str:
        """Identifies the exact data. Save it with every backtest."""
        return sha256("\n".join(y.fingerprint for y in self.years).encode())


def save_raw(content: bytes, name: str, raw_dir: Path) -> bool:
    """Save a download. Return False if the same file is already there.

    Raises RawDataChangedError rather than replace a file with different bytes.
    """
    date_from_name(name)
    path = raw_dir / name
    if path.exists():
        if path.read_bytes() == content:
            return False
        raise RawDataChangedError(f"{name} is already saved with different contents")
    write_atomic(path, content)
    return True


def build_prices(
    raw_dir: Path, prices_dir: Path, config: MarketDataConfig
) -> BuildReport:
    """Bring the Parquet files up to date with the raw folder.

    Only years whose files changed are rebuilt. A file that cannot be parsed is
    left out and reported as an error.
    """
    by_year: defaultdict[int, list[Path]] = defaultdict(list)
    folder_issues = []
    for path in sorted(raw_dir.iterdir()) if raw_dir.exists() else []:
        if path.name.startswith(".") and path.suffix == ".tmp":
            continue  # Left by an interrupted save
        try:
            by_year[date_from_name(path.name).year].append(path)
        except ParseError as error:
            folder_issues.append(_error("unknown_file", str(error), path.name))

    previous = _load_reports(prices_dir)
    if gone := set(previous) - set(by_year):
        raise RawDataChangedError(f"no raw files are left for {sorted(gone)}")

    reports, rebuilt = [], []
    for year, paths in sorted(by_year.items()):
        hashes = {path.name: sha256(path.read_bytes()) for path in paths}
        old = previous.get(year)
        if old:
            _check_unchanged(old, hashes)
        fingerprint = _fingerprint(hashes, config)
        parquet = prices_dir / f"{year}.parquet"
        if old and old.fingerprint == fingerprint and parquet.exists():
            reports.append(old)
            continue
        reports.append(_build_year(year, paths, fingerprint, prices_dir, config))
        rebuilt.append(year)
    return BuildReport(
        years=tuple(reports), rebuilt=tuple(rebuilt), folder_issues=tuple(folder_issues)
    )


def scan_prices(prices_dir: Path) -> pl.LazyFrame:
    """Read all stored prices, in date, symbol and series order."""
    paths = sorted(prices_dir.glob("*.parquet"))
    if not paths:
        return pl.LazyFrame(schema=PRICE_SCHEMA)
    return pl.scan_parquet(paths)


def _build_year(
    year: int,
    paths: list[Path],
    fingerprint: str,
    prices_dir: Path,
    config: MarketDataConfig,
) -> YearReport:
    frames = [pl.DataFrame(schema=PRICE_SCHEMA)]
    files, issues = [], []
    excluded: defaultdict[tuple[str, str], int] = defaultdict(int)
    source_of_day: dict[date, str] = {}
    for path in paths:
        content = path.read_bytes()
        day = date_from_name(path.name)
        used = False
        try:
            if day in source_of_day:
                raise ParseError(
                    f"{path.name}: {day} was already read from {source_of_day[day]}"
                )
            parsed = parse_bhavcopy(content, path.name, config)
        except ParseError as error:
            issues.append(_error("unusable_file", str(error), path.name, day))
        else:
            used = True
            source_of_day[day] = path.name
            frames.append(parsed.prices)
            issues.extend(parsed.issues)
            for item in parsed.exclusions:
                excluded[item.reason, item.series] += item.rows
        files.append(RawFile(name=path.name, sha256=sha256(content), used=used))

    prices = pl.concat(frames).sort(PRICE_KEY)
    report = YearReport(
        year=year,
        fingerprint=fingerprint,
        rows=prices.height,
        files=tuple(files),
        exclusions=tuple(
            Exclusion(reason=reason, series=series, rows=rows)
            for (reason, series), rows in sorted(excluded.items())
        ),
        issues=tuple(issues),
    )
    # The report goes last, so an interrupted build is redone next time.
    report_path = prices_dir / f"{year}.json"
    report_path.unlink(missing_ok=True)
    buffer = io.BytesIO()
    prices.write_parquet(buffer)
    write_atomic(prices_dir / f"{year}.parquet", buffer.getvalue())
    write_atomic(report_path, report.model_dump_json(indent=2).encode())
    return report


def _load_reports(prices_dir: Path) -> dict[int, YearReport]:
    reports = [
        YearReport.model_validate_json(path.read_bytes())
        for path in prices_dir.glob("*.json")
    ]
    return {report.year: report for report in reports}


def _check_unchanged(old: YearReport, hashes: dict[str, str]) -> None:
    """Files already used must stay the same. Unusable ones may be replaced."""
    changed = [f.name for f in old.files if f.used and hashes.get(f.name) != f.sha256]
    if changed:
        raise RawDataChangedError(f"raw files changed or missing: {changed[:5]}")


def _fingerprint(hashes: dict[str, str], config: MarketDataConfig) -> str:
    # Only settings that affect the stored prices. Checks run afterwards.
    settings = config.model_dump_json(include={"shares", "limits"})
    parts = [str(PARSER_VERSION), settings]
    parts += [f"{name}:{digest}" for name, digest in sorted(hashes.items())]
    return sha256("\n".join(parts).encode())


def _error(check: str, detail: str, source_file: str, day: date | None = None) -> Issue:
    return Issue(
        severity=Severity.ERROR,
        check=check,
        detail=detail,
        day=day,
        source_file=source_file,
    )


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_atomic(path: Path, content: bytes) -> None:
    """Write through a temporary file, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
