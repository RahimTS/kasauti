import threading
from collections.abc import Iterator
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from bhavcopy import CONFIG, old_file, zipped

from kasauti import cli
from kasauti.config import Settings
from kasauti.market_data import build_prices
from kasauti.market_data.download import (
    DownloadReport,
    FetchError,
    Outcome,
    Response,
    download_prices,
    file_url,
    http_fetch,
    trading_days,
)

RULES = CONFIG.download
MON, TUE, WED, THU, FRI = (date(2024, 7, day) for day in range(1, 6))
TODAY = date(2024, 8, 30)
GOOD = Response(200, zipped("data"))
MISSING, BUSY, REFUSED = Response(404, b""), Response(503, b""), Response(403, b"")
TIMEOUT = FetchError("ReadTimeoutError")


class FakeNse:
    """Gives the listed replies for each day, repeating the last one."""

    def __init__(self, root: Path, **replies: list) -> None:
        self.root = root
        self.replies = {
            date(2024, 7, int(key[1:])): list(value) for key, value in replies.items()
        }
        self.asked: list[date] = []
        self.sleeps: list[float] = []

    def fetch(self, url: str) -> Response:
        [day] = [
            d for d in trading_days(MON, TODAY, RULES) if file_url(d, RULES) == url
        ]
        self.asked.append(day)
        replies = self.replies.get(day, [GOOD])
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def run(self, first: date = MON, last: date = FRI, **options) -> DownloadReport:
        self.asked, self.sleeps = [], []
        return download_prices(
            first,
            last,
            self.root / "raw",
            self.root / "log.jsonl",
            RULES,
            fetch=self.fetch,
            sleep=self.sleeps.append,
            today=TODAY,
            **options,
        )


def outcomes(report: DownloadReport) -> list[Outcome]:
    return [outcome for _, outcome, _ in report.results]


def test_urls_match_the_ones_that_work_in_a_browser():
    base = "https://nsearchives.nseindia.com/content"
    assert file_url(date(2024, 7, 5), RULES) == (
        f"{base}/historical/EQUITIES/2024/JUL/cm05JUL2024bhav.csv.zip"
    )
    assert file_url(date(2024, 7, 8), RULES) == (
        f"{base}/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"
    )


def test_weekends_are_skipped_unless_listed():
    saturday = date(2024, 7, 6)
    week = (FRI, date(2024, 7, 8))
    assert list(trading_days(*week, RULES)) == [FRI, date(2024, 7, 8)]
    rules = RULES.model_copy(update={"weekend_sessions": frozenset({saturday})})
    assert saturday in trading_days(*week, rules)


def test_files_are_saved_with_a_pause_between_requests(tmp_path: Path):
    nse = FakeNse(tmp_path)
    report = nse.run()
    assert outcomes(report) == [Outcome.SAVED] * 5
    assert report.stopped is None
    assert nse.sleeps == [RULES.delay_seconds] * 4
    assert (tmp_path / "raw" / "cm05JUL2024bhav.csv.zip").read_bytes() == GOOD.body


def test_saved_files_are_not_asked_for_again(tmp_path: Path):
    nse = FakeNse(tmp_path)
    nse.run(last=TUE)
    report = nse.run(last=WED)
    assert nse.asked == [WED]
    assert outcomes(report)[:2] == [Outcome.ALREADY_SAVED] * 2


def test_timeouts_and_server_errors_are_tried_again_more_slowly(tmp_path: Path):
    nse = FakeNse(tmp_path, d1=[TIMEOUT, BUSY, GOOD])
    assert outcomes(nse.run(last=MON)) == [Outcome.SAVED]
    assert nse.sleeps == [RULES.backoff_seconds, RULES.backoff_seconds * 2]


def test_one_failed_day_does_not_stop_the_run(tmp_path: Path):
    nse = FakeNse(tmp_path, d2=[TIMEOUT], d4=[TIMEOUT])
    report = nse.run()
    assert report.days(Outcome.FAILED) == [TUE, THU]
    assert report.stopped is None
    assert nse.asked.count(TUE) == RULES.max_attempts


def test_repeated_silence_stops_the_run(tmp_path: Path):
    nse = FakeNse(tmp_path, d1=[TIMEOUT], d2=[TIMEOUT])
    report = nse.run()
    assert report.stopped is not None
    assert set(nse.asked) == {MON, TUE}


@pytest.mark.parametrize("status", [401, 403, 429, 451])
def test_a_refusal_stops_at_once_without_a_second_try(tmp_path: Path, status: int):
    nse = FakeNse(tmp_path, d2=[Response(status, b"")])
    report = nse.run()
    assert nse.asked == [MON, TUE]
    assert "refused" in str(report.stopped)


@pytest.mark.parametrize("body", [b"<html>blocked</html>", b"", GOOD.body[:-30]])
def test_a_reply_that_is_not_a_whole_zip_is_not_saved(tmp_path: Path, body: bytes):
    nse = FakeNse(tmp_path, d1=[Response(200, body)])
    assert outcomes(nse.run(last=MON)) == [Outcome.FAILED]
    assert not (tmp_path / "raw").exists()


def test_a_zip_damaged_in_the_middle_is_not_saved(tmp_path: Path):
    _, body = old_file("01JUL2024")
    middle = len(body) // 2
    damaged = body[:middle] + bytes([body[middle] ^ 0xFF]) + body[middle + 1 :]
    nse = FakeNse(tmp_path, d1=[Response(200, damaged)])
    assert outcomes(nse.run(last=MON)) == [Outcome.FAILED]


def test_a_redirect_is_a_failure(tmp_path: Path):
    nse = FakeNse(tmp_path, d1=[Response(302, b"")])
    assert outcomes(nse.run(last=MON)) == [Outcome.FAILED]
    assert len(nse.asked) == 1


def test_an_old_missing_day_is_recorded_and_not_asked_for_again(tmp_path: Path):
    nse = FakeNse(tmp_path, d3=[MISSING])
    assert nse.run().days(Outcome.NOT_FOUND) == [WED]
    assert nse.run().days(Outcome.KNOWN_MISSING) == [WED]
    assert nse.asked == []
    nse.run(recheck=True)
    assert nse.asked == [WED]


def test_a_recent_missing_day_is_asked_for_again(tmp_path: Path):
    today = date.today()
    while today.weekday() > 4:
        today -= timedelta(days=1)
    asked = []

    def fetch(url: str) -> Response:
        asked.append(url)
        return MISSING

    for _ in range(2):
        download_prices(
            today, today, tmp_path / "raw", tmp_path / "log", RULES, fetch=fetch
        )
    assert len(asked) == 2


def test_a_long_run_of_missing_days_stops_and_is_not_remembered(tmp_path: Path):
    missing = {f"d{day}": [MISSING] for day in range(1, 32)}
    nse = FakeNse(tmp_path, **missing)
    for _ in range(2):
        report = nse.run(last=date(2024, 7, 31))
        assert "address may have changed" in str(report.stopped)
        assert nse.asked[0] == MON
        assert len(nse.asked) == RULES.stop_after_not_found


def test_future_dates_are_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="future"):
        FakeNse(tmp_path).run(last=TODAY + timedelta(days=1))


class Handler(BaseHTTPRequestHandler):
    agents: list[str | None] = []  # noqa: RUF012
    release = threading.Event()

    def do_GET(self) -> None:
        self.agents.append(self.headers["User-Agent"])
        if self.path == "/slow":
            self.release.wait(5)
            return
        self.send_response({"/ok": 200, "/moved": 302}.get(self.path, 404))
        self.send_header("Location", "/ok")
        self.end_headers()
        self.wfile.write(b"body")

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    Handler.agents.clear()
    Handler.release.clear()
    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{httpd.server_port}"
        Handler.release.set()
        httpd.shutdown()
        thread.join()


def test_real_requests(server: str):
    fetch = http_fetch(RULES)
    assert fetch(f"{server}/ok") == Response(200, b"body")
    assert fetch(f"{server}/none").status == 404
    assert fetch(f"{server}/moved").status == 302
    assert not any("Mozilla" in str(agent) for agent in Handler.agents)


def test_real_timeout_and_connection_failure(server: str):
    fetch = http_fetch(RULES.model_copy(update={"timeout_seconds": 0.3}))
    with pytest.raises(FetchError, match="Timeout"):
        fetch(f"{server}/slow")
    with pytest.raises(FetchError):
        fetch("http://127.0.0.1:1/")


@pytest.fixture
def cli_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KASAUTI_DATA_DIR", str(tmp_path))
    assert Settings().data_dir == tmp_path
    return tmp_path


def use_fetch(monkeypatch: pytest.MonkeyPatch, reply: Response) -> None:
    monkeypatch.setattr(
        "kasauti.market_data.download.http_fetch", lambda rules: lambda url: reply
    )


def test_command_downloads_files_the_build_can_use(
    cli_data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    use_fetch(monkeypatch, Response(200, old_file("04JUL2024")[1]))
    assert cli.main(["download", "--from", "2024-07-04", "--to", "2024-07-04"]) == 0
    assert "1 saved" in capsys.readouterr().out
    raw = cli_data / "raw" / "bhavcopy"
    assert build_prices(raw, cli_data / "prices", CONFIG).issues == ()


def test_command_explains_a_refusal(
    cli_data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    use_fetch(monkeypatch, REFUSED)
    assert cli.main(["download", "--from", "2024-07-04", "--to", "2024-07-05"]) == 1
    output = capsys.readouterr().out
    assert "NSE refused the request for 2024-07-04 (status 403)" in output
    assert "save the files by hand" in output


@pytest.mark.parametrize(
    "dates", [["--from", "2024-07-05", "--to", "2024-07-04"], ["--from", "x"]]
)
def test_command_rejects_bad_dates(dates: list[str]):
    with pytest.raises(SystemExit):
        cli.main(["download", *dates])
