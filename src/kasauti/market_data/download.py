"""Download NSE price files slowly, and stop if NSE does not want to serve them.

The client does not pretend to be a browser. If NSE refuses, save the files by
hand in the raw folder instead: the rest of the system treats them the same.
"""

import io
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pyreqwest.client import SyncClientBuilder
from pyreqwest.exceptions import RequestError

from kasauti.market_data.models import DownloadRules
from kasauti.market_data.parse import MONTHS
from kasauti.market_data.store import save_raw

USER_AGENT = "pyreqwest"  # Says honestly that this is a script
REFUSED_STATUSES = {401, 403, 429, 451}


class Outcome(StrEnum):
    SAVED = "saved"
    ALREADY_SAVED = "already saved"
    NOT_FOUND = "not found"  # A holiday, or not published yet
    KNOWN_MISSING = "known missing"  # Not found before, so not asked for again
    FAILED = "failed"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class Response:
    status: int
    body: bytes


class FetchError(Exception):
    """No answer: a timeout or a network problem."""


type Fetch = Callable[[str], Response]


class LogEntry(BaseModel):
    """One line of the download log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date
    outcome: Outcome
    detail: str
    at: datetime


@dataclass(slots=True)
class DownloadReport:
    results: list[tuple[date, Outcome, str]] = field(default_factory=list)
    stopped: str | None = None  # Why the run ended early

    def days(self, outcome: Outcome) -> list[date]:
        return [day for day, found, _ in self.results if found is outcome]


def file_name(day: date, rules: DownloadRules) -> str:
    if day >= rules.new_format_from:
        return f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    return f"cm{day:%d}{MONTHS[day.month - 1]}{day:%Y}bhav.csv.zip"


def file_url(day: date, rules: DownloadRules) -> str:
    folder = "cm"
    if day < rules.new_format_from:
        folder = f"historical/EQUITIES/{day:%Y}/{MONTHS[day.month - 1]}"
    return f"{rules.base_url}/{folder}/{file_name(day, rules)}"


def trading_days(first: date, last: date, rules: DownloadRules) -> Iterator[date]:
    """Yield weekdays and listed weekend sessions, oldest first."""
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        if day.weekday() < 5 or day in rules.weekend_sessions:
            yield day


def http_fetch(rules: DownloadRules) -> Fetch:
    """Return a function that makes one plain web request."""
    client = (
        SyncClientBuilder()
        .user_agent(USER_AGENT)
        .timeout(timedelta(seconds=rules.timeout_seconds))
        .follow_redirects(False)
        .build()
    )

    def fetch(url: str) -> Response:
        try:
            response = client.get(url).build().send()
            return Response(response.status, bytes(response.bytes()))
        except RequestError as error:
            raise FetchError(type(error).__name__) from error

    return fetch


def download_prices(
    first: date,
    last: date,
    raw_dir: Path,
    log_path: Path,
    rules: DownloadRules,
    *,
    fetch: Fetch | None = None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[date, Outcome, str], None] = lambda *_: None,
    today: date | None = None,
    recheck: bool = False,
) -> DownloadReport:
    """Download every missing price file between two dates.

    Files already saved are skipped. So are days recorded as not found, unless
    recheck is set.
    """
    today = today or date.today()
    if last > today:
        raise ValueError(f"{last} is in the future")
    run = _Run(rules, fetch or http_fetch(rules), sleep)
    known_missing = set() if recheck else _known_missing(log_path, rules)
    report = DownloadReport()
    failures = 0
    not_found: list[LogEntry] = []

    for day in trading_days(first, last, rules):
        name = file_name(day, rules)
        if (raw_dir / name).exists():
            outcome, detail = Outcome.ALREADY_SAVED, ""
        elif day in known_missing:
            outcome, detail = Outcome.KNOWN_MISSING, "not found on an earlier run"
        else:
            outcome, detail, body = run.get(file_url(day, rules))
            entry = LogEntry(
                day=day, outcome=outcome, detail=detail, at=datetime.now(UTC)
            )
            if outcome is Outcome.NOT_FOUND:
                # Held back: a long run of these means the address is wrong.
                not_found.append(entry)
                failures = 0
            else:
                if outcome is Outcome.SAVED:
                    save_raw(body, name, raw_dir)
                    _log(log_path, not_found)
                    not_found = []
                    failures = 0
                elif outcome is Outcome.FAILED:
                    failures += 1
                _log(log_path, [entry])
        report.results.append((day, outcome, detail))
        progress(day, outcome, detail)

        if outcome is Outcome.REFUSED:
            report.stopped = f"NSE refused the request for {day} ({detail})"
        elif failures >= rules.stop_after_failures:
            report.stopped = f"{failures} days in a row failed, so NSE may be refusing"
        elif len(not_found) >= rules.stop_after_not_found:
            report.stopped = (
                f"{len(not_found)} weekdays in a row were not found, so the "
                "address may have changed"
            )
            not_found = []
        if report.stopped:
            break
    _log(log_path, not_found)
    return report


@dataclass(slots=True)
class _Run:
    rules: DownloadRules
    fetch: Fetch
    sleep: Callable[[float], None]
    asked_before: bool = False

    def get(self, url: str) -> tuple[Outcome, str, bytes]:
        """Ask for one file, trying again after timeouts and server errors."""
        detail = ""
        for attempt in range(self.rules.max_attempts):
            if attempt:
                self.sleep(self.rules.backoff_seconds * 2 ** (attempt - 1))
            elif self.asked_before:
                self.sleep(self.rules.delay_seconds)
            self.asked_before = True
            try:
                response = self.fetch(url)
            except FetchError as error:
                detail = f"no answer: {error}"
                continue
            detail = f"status {response.status}"
            if response.status == 200:
                if _is_whole_zip(response.body):
                    return Outcome.SAVED, "", response.body
                # Trying again will not turn a web page into a price file.
                return Outcome.FAILED, "the reply was not a zip file", b""
            if response.status == 404:
                return Outcome.NOT_FOUND, detail, b""
            if response.status in REFUSED_STATUSES:
                return Outcome.REFUSED, detail, b""
            if response.status < 500:
                break
        return Outcome.FAILED, detail, b""


def _is_whole_zip(body: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            return archive.testzip() is None
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError):
        return False


def _known_missing(log_path: Path, rules: DownloadRules) -> set[date]:
    """Days that were still not found well after they should have appeared."""
    if not log_path.exists():
        return set()
    entries = [
        LogEntry.model_validate_json(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    settled = timedelta(days=rules.settled_after_days)
    return {
        entry.day
        for entry in entries
        if entry.outcome is Outcome.NOT_FOUND and entry.at.date() - entry.day >= settled
    }


def _log(log_path: Path, entries: list[LogEntry]) -> None:
    if not entries:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as file:
        file.writelines(entry.model_dump_json() + "\n" for entry in entries)
