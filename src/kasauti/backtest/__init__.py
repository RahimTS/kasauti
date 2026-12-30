"""Run a strategy over past prices, one day at a time."""

from kasauti.backtest.benchmarks import (
    BenchmarkConfig,
    Fund,
    FundResult,
    hold_fund,
)
from kasauti.backtest.engine import BacktestResult, run_backtest
from kasauti.backtest.models import BacktestConfig, Fill, HoldoutError, Note, Setup
from kasauti.backtest.results import Summary, summarise
from kasauti.backtest.runs import (
    RunRecord,
    load_runs,
    run_and_save,
    variations_tried,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "BenchmarkConfig",
    "Fill",
    "Fund",
    "FundResult",
    "HoldoutError",
    "Note",
    "RunRecord",
    "Setup",
    "Summary",
    "hold_fund",
    "load_runs",
    "run_and_save",
    "run_backtest",
    "summarise",
    "variations_tried",
]
