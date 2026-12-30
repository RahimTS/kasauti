import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_engine import FREE, REAL, Plan, action, day, market, run

from kasauti import cli
from kasauti.backtest import (
    BacktestResult,
    HoldoutError,
    RunRecord,
    Setup,
    load_runs,
    run_and_save,
    runs,
    summarise,
    variations_tried,
)
from kasauti.backtest.engine import DAILY_SCHEMA
from kasauti.costs import Side
from kasauti.market_data.models import ActionKind
from kasauti.strategy import MarketView

D = Decimal


# Results


def result_of(values: list[tuple[date, float]], if_sold: str = "1") -> BacktestResult:
    rows = [(d, v, 0.0, 0.0, 1, 1.0, 0.0) for d, v in values]
    daily = pl.DataFrame(rows, schema=DAILY_SCHEMA, orient="row")
    return BacktestResult(daily, (), (), (), {}, (), (), D(if_sold))


def test_returns():
    summary = summarise(
        result_of(
            [
                (date(2021, 1, 1), 100),
                (date(2021, 12, 31), 110),
                (date(2022, 12, 30), 99),
                (date(2023, 1, 1), 121),
            ],
            if_sold="110.25",
        )
    )
    assert summary.total_return_pct == pytest.approx(21)
    assert summary.annual_return_pct == pytest.approx(10, abs=0.01)
    assert summary.annual_return_if_sold_pct == pytest.approx(5, abs=0.01)
    assert summary.return_by_year_pct == pytest.approx(
        {2021: 10, 2022: -10, 2023: (121 / 99 - 1) * 100}
    )


def test_a_short_run_has_no_annual_return():
    summary = summarise(result_of([(date(2021, 1, 1), 100), (date(2021, 6, 1), 120)]))
    assert summary.annual_return_pct is None
    assert summary.annual_return_if_sold_pct is None
    assert summary.total_return_pct == pytest.approx(20)


def test_drawdown_is_the_deepest_fall_from_a_peak():
    prices = [100, 90, 120, 90, 100, 130, 117, 140]
    summary = summarise(result_of([(day(n), p) for n, p in enumerate(prices, 1)]))
    assert summary.max_drawdown_pct == pytest.approx(25)
    assert (summary.drawdown_from, summary.drawdown_to) == (day(3), day(4))
    # Peak on day 3 (Wednesday), still below it on day 5 (Friday)
    assert summary.days_below_peak == 2


def test_a_run_that_loses_everything():
    days = [(date(2021, 1, 1), 100.0), (date(2022, 6, 1), 0.0), (date(2023, 6, 1), 0.0)]
    summary = summarise(result_of(days, if_sold="0"))
    assert summary.annual_return_pct == -100
    assert summary.max_drawdown_pct == 100
    assert summary.return_by_year_pct == {2021: 0, 2022: -100, 2023: 0}


def test_costs_tax_and_turnover_by_hand():
    dividend = action(3, ActionKind.DIVIDEND, "Dividend - Rs 5 Per Share")
    data = market({"A": [dividend]}, A=[100] * 5, B=[100] * 5)
    result = run(data, Plan(d1={"A": 0.5}, d3={"B": 0.5}), setup=REAL, last=5)
    summary = summarise(result)
    assert [(f.side, f.filled) for f in result.fills] == [
        (Side.BUY, 5),
        (Side.SELL, 5),
        (Side.BUY, 5),
    ]
    assert summary.slippage == D("1.50")  # 15 shares, 10 paise each
    assert summary.dividends == 25
    # The dividend at 20.8%. The loss on A does not reduce it.
    assert summary.tax == D("5.20")
    cash_out = D("500.50") - D("499.50") + D("500.50")
    left = 1000 - cash_out + 25 - summary.charges
    assert float(left) == pytest.approx(result.daily["cash"][-1], abs=0.01)
    # Selling 499.50 of about 1000 in 4 days
    average = sum(result.daily["value"].to_list()) / 5
    assert summary.turnover_pct_per_year == pytest.approx(
        499.5 / average * 100 * 365.25 / 4
    )
    assert summary.orders_not_filled == 0


def test_average_cash_leaves_out_tax_money():
    data = market(A=[100, 100, 200, 200, 200])
    result = run(data, Plan(d1={"A": 1.0}, d3={}), last=5)
    cash = [1000, 0, 0, 1844, 1844]
    value = [1000, 1000, 2000, 1844, 1844]
    assert summarise(result).average_cash_pct == pytest.approx(
        sum(cash) / sum(value) * 100
    )


# The record of every run


@dataclass(frozen=True)
class Hold:
    stock: str = "A"
    weight: float = 1.0
    since: date = date(2021, 5, 3)

    def __call__(self, view: MarketView) -> dict[str, float] | None:
        return {self.stock: self.weight} if view.day == self.since else None


@dataclass(frozen=True)
class Broken:
    by_hand: bool = False

    def __call__(self, view: MarketView) -> dict[str, float] | None:
        raise (KeyboardInterrupt if self.by_hand else RuntimeError)("oops")


DATA = market(A=[100, 100, 110, 120], B=[100] * 4)


@pytest.fixture(autouse=True)
def committed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runs, "_code_version", lambda: ("abc", False))


def save(folder: Path, strategy=None, setup: Setup = FREE, **options):
    chosen: dict[str, Any] = {
        "first": day(1),
        "last": day(4),
        "cash": D(1000),
    } | options
    return run_and_save(strategy or Hold(), DATA, setup, folder, **chosen)


def test_a_run_is_saved_with_everything_needed_to_repeat_it(tmp_path: Path):
    result, record = save(tmp_path, Hold(weight=0.5))
    assert load_runs(tmp_path) == [record]
    assert (record.strategy, record.commit, record.data_version) == ("Hold", "abc", "x")
    assert record.parameters == {"stock": "A", "weight": 0.5, "since": "2021-05-03"}
    assert (record.first, record.last, record.cash) == (day(1), day(4), 1000)
    assert record.summary == summarise(result)
    for name in ("backtest", "risk", "costs", "tax", "universe"):
        model = getattr(FREE, name)
        assert type(model).model_validate(record.settings[name]) == model


def test_the_tables_are_saved(tmp_path: Path):
    result, record = save(tmp_path)
    folder = tmp_path / record.run_id
    assert pl.read_parquet(folder / "daily.parquet").equals(result.daily)
    fills = pl.read_parquet(folder / "fills.parquet")
    assert fills.select("security_id", "side", "filled", "price").rows() == [
        ("A", "buy", 10, "100.00")
    ]
    entries = pl.read_parquet(folder / "entries.parquet")
    assert entries["kind"].to_list() == ["deposit", "buy"]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_failed_run_is_saved_and_raised(tmp_path: Path, error: type[BaseException]):
    with pytest.raises(error):
        save(tmp_path, Broken(by_hand=error is KeyboardInterrupt))
    [record] = load_runs(tmp_path)
    assert record.error == f"{error.__name__}: oops"
    assert record.summary is None


def test_a_strategy_must_state_its_parameters(tmp_path: Path):
    with pytest.raises(TypeError, match="dataclass"):
        save(tmp_path, Plan())
    assert load_runs(tmp_path) == []


def test_variations_are_counted_by_design_not_by_run(tmp_path: Path):
    save(tmp_path)
    save(tmp_path, cash=D(5000), last=day(3))
    save(tmp_path, setup=REAL)  # Only the costs differ
    assert variations_tried(load_runs(tmp_path)) == 1
    save(tmp_path, Hold(weight=0.5))
    risk = FREE.risk.model_copy(update={"turnover_days": 60})
    changed = Setup(FREE.backtest, risk, FREE.costs, FREE.tax, FREE.universe)
    save(tmp_path, setup=changed)
    with pytest.raises(RuntimeError):
        save(tmp_path, Broken())
    assert variations_tried(load_runs(tmp_path)) == 4


CRASH = market(A=[100, 100, 60, 60, *[60] * 140, *[90] * 90])


@dataclass(frozen=True)
class AlwaysA:
    def __call__(self, view: MarketView) -> dict[str, float]:
        return {"A": 1.0}


def test_a_run_that_restarts_also_shows_the_result_without(tmp_path: Path):
    result, record = run_and_save(
        AlwaysA(), CRASH, FREE, tmp_path, first=day(1), last=day(230), cash=D(1000)
    )
    assert len(result.restarted_on) == 1
    assert record.summary and record.never_restarted
    assert record.never_restarted.restarted_on == ()
    assert record.never_restarted.final_value == 600
    assert record.summary.final_value > 800
    # The whole fall counts, not only the part since the restart.
    assert record.summary.max_drawdown_pct == pytest.approx(40)
    assert load_runs(tmp_path) == [record]
    assert variations_tried([record]) == 1


def test_a_run_without_a_stop_has_no_second_result(tmp_path: Path):
    assert save(tmp_path)[1].never_restarted is None


# The holdout is used once


LOCKED = Setup(
    FREE.backtest.model_copy(update={"holdout_from": day(4)}),
    FREE.risk,
    FREE.costs,
    FREE.tax,
    FREE.universe,
)


def unlocked(folder: Path, strategy=None, **options) -> RunRecord:
    return save(folder, strategy, LOCKED, unlock_holdout=True, **options)[1]


def test_a_refused_run_is_not_a_variation(tmp_path: Path):
    with pytest.raises(HoldoutError):
        save(tmp_path, setup=LOCKED)
    assert load_runs(tmp_path) == []


def test_only_one_design_may_use_the_holdout(tmp_path: Path, monkeypatch):
    save(tmp_path, Hold("B"), LOCKED, last=day(3))
    assert unlocked(tmp_path).holdout_unlocked
    unlocked(tmp_path, cash=D(100_000))  # The same design with more money
    with pytest.raises(HoldoutError, match="already used"):
        unlocked(tmp_path, Hold("B"))
    monkeypatch.setattr(runs, "_code_version", lambda: ("changed", False))
    with pytest.raises(HoldoutError, match="already used"):
        unlocked(tmp_path)


def test_unlocking_a_run_that_ends_earlier_does_not_use_the_holdout(tmp_path: Path):
    assert not unlocked(tmp_path, last=day(3)).holdout_unlocked
    assert unlocked(tmp_path, Hold("B")).holdout_unlocked


def test_a_failed_run_does_not_use_up_the_holdout(tmp_path: Path):
    with pytest.raises(RuntimeError):
        unlocked(tmp_path, Broken())
    assert unlocked(tmp_path).holdout_unlocked


def test_the_holdout_needs_committed_code(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runs, "_code_version", lambda: ("abc", True))
    assert save(tmp_path)[1].uncommitted
    with pytest.raises(HoldoutError, match="commit"):
        unlocked(tmp_path)


def test_the_runs_command(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("KASAUTI_DATA_DIR", str(tmp_path))
    save(tmp_path / "runs")
    with pytest.raises(RuntimeError):
        save(tmp_path / "runs", Broken())
    assert cli.main(["runs"]) == 0
    first, second, total = capsys.readouterr().out.splitlines()
    assert "Hold(stock=A, weight=1.0" in first
    assert "under a year, worst fall 0.0%" in first
    assert "FAILED: RuntimeError: oops" in second
    assert total == "2 runs, 2 different variations"


def test_a_saved_run_is_plain_json(tmp_path: Path):
    _, record = save(tmp_path)
    text = (tmp_path / record.run_id / "run.json").read_text(encoding="utf-8")
    assert json.loads(text)["summary"]["value_if_sold"] == "1168.80"
