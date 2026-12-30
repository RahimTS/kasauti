"""Save every backtest, so that none is forgotten and any can be repeated.

<runs folder>/<run id>/run.json         settings, versions and results, or the error
<runs folder>/<run id>/<table>.parquet  daily values, entries, fills and notes
"""

import dataclasses
import json
import subprocess
import time
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import polars as pl
from pydantic import BaseModel, ConfigDict
from pydantic_core import to_jsonable_python

from kasauti.backtest.engine import BacktestResult, run_backtest
from kasauti.backtest.models import HoldoutError, Setup
from kasauti.backtest.results import Summary, summarise
from kasauti.config import PROJECT_ROOT
from kasauti.market_data import MarketData
from kasauti.market_data.store import write_atomic
from kasauti.strategy import Strategy

# What decides how a run trades. Costs and tax are facts, not choices.
DESIGN_SETTINGS = ("backtest", "risk", "universe")
CODE = ("src", "config", "pyproject.toml", "uv.lock")


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    started: datetime
    seconds: float
    strategy: str
    parameters: dict[str, Any]
    first: date
    last: date
    cash: Decimal
    holdout_unlocked: bool
    settings: dict[str, Any]  # Every setting, by config name
    commit: str
    uncommitted: bool  # Code or config differed from the commit
    data_version: str
    summary: Summary | None = None
    # If the run restarted after a stop: the result had it stayed in cash for good
    never_restarted: Summary | None = None
    error: str | None = None  # Why the run failed

    @property
    def design(self) -> str:
        """Identifies the variation: the strategy, its parameters and limits."""
        chosen = {name: self.settings[name] for name in DESIGN_SETTINGS}
        return json.dumps([self.strategy, self.parameters, chosen], sort_keys=True)


def run_and_save(
    strategy: Strategy,
    data: MarketData,
    setup: Setup,
    runs_dir: Path,
    *,
    first: date,
    last: date,
    cash: Decimal,
    unlock_holdout: bool = False,
) -> tuple[BacktestResult, RunRecord]:
    """Run a backtest and save it. A run that fails is saved too, then raised.

    The strategy must be a dataclass, so its name and parameters are known.
    """
    name, parameters = _describe(strategy)
    commit, uncommitted = _code_version()
    started = datetime.now().astimezone()
    in_holdout = last >= setup.backtest.holdout_from
    record = RunRecord(
        run_id=f"{started:%Y%m%dT%H%M%S}-{uuid4().hex[:8]}",
        started=started,
        seconds=0,
        strategy=name,
        parameters=parameters,
        first=first,
        last=last,
        cash=cash,
        holdout_unlocked=in_holdout and unlock_holdout,
        settings={
            field.name: getattr(setup, field.name).model_dump(mode="json")
            for field in dataclasses.fields(setup)
        },
        commit=commit,
        uncommitted=uncommitted,
        data_version=data.data_version,
    )
    if record.holdout_unlocked:
        _check_holdout_use(record, load_runs(runs_dir))
    run = partial(
        run_backtest,
        strategy,
        data,
        first=first,
        last=last,
        cash=cash,
        unlock_holdout=unlock_holdout,
    )
    clock = time.perf_counter()
    try:
        result = run(setup)
        outcome = {"summary": summarise(result)}
        if result.restarted_on:
            outcome["never_restarted"] = summarise(run(_without_restart(setup)))
    except HoldoutError:
        raise  # Refused, so nothing was tried
    except BaseException as error:  # Also when stopped by hand
        failed = {"error": f"{type(error).__name__}: {error}"}
        _save(record, runs_dir, clock, failed)
        raise
    tables = {
        "daily": result.daily,
        "entries": _table(result.entries),
        "fills": _table(result.fills),
        "notes": _table(result.notes),
    }
    return result, _save(record, runs_dir, clock, outcome, tables)


def load_runs(runs_dir: Path) -> list[RunRecord]:
    """Every saved run, oldest first."""
    records = [
        RunRecord.model_validate_json(path.read_bytes())
        for path in runs_dir.glob("*/run.json")
    ]
    return sorted(records, key=lambda record: record.started)


def variations_tried(records: Sequence[RunRecord]) -> int:
    """How many different designs were run, including those that failed."""
    return len({record.design for record in records})


def _without_restart(setup: Setup) -> Setup:
    config = setup.backtest.model_copy(update={"restart_after_months": None})
    return dataclasses.replace(setup, backtest=config)


def _describe(strategy: Strategy) -> tuple[str, dict[str, Any]]:
    if not dataclasses.is_dataclass(strategy) or isinstance(strategy, type):
        raise TypeError("the strategy must be a dataclass, so its parameters are saved")
    return type(strategy).__name__, to_jsonable_python(dataclasses.asdict(strategy))


def _check_holdout_use(record: RunRecord, earlier: list[RunRecord]) -> None:
    """The holdout judges one design. A second one would be tuning on it."""
    if record.uncommitted:
        raise HoldoutError("commit the code and config before using the holdout")
    for used in earlier:
        same = (used.design, used.commit) == (record.design, record.commit)
        if used.holdout_unlocked and used.summary and not same:
            raise HoldoutError(f"the holdout was already used, by run {used.run_id}")


def _code_version() -> tuple[str, bool]:
    """The git commit, and whether code or config has changed since."""
    changes = _git("status", "--porcelain", "--", *CODE)
    return _git("rev-parse", "HEAD"), bool(changes)


def _git(*arguments: str) -> str:
    done = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _save(
    record: RunRecord,
    runs_dir: Path,
    clock: float,
    outcome: dict[str, Any],
    tables: dict[str, pl.DataFrame] | None = None,
) -> RunRecord:
    seconds = round(time.perf_counter() - clock, 2)
    record = record.model_copy(update={"seconds": seconds} | outcome)
    folder = runs_dir / record.run_id
    folder.mkdir(parents=True)
    for name, table in (tables or {}).items():
        table.write_parquet(folder / f"{name}.parquet")
    # Last, so a run in the list always has all its tables
    write_atomic(folder / "run.json", record.model_dump_json(indent=2).encode())
    return record


def _table(rows: Sequence[Any]) -> pl.DataFrame:
    """One row per record. Money is kept as exact text."""
    return pl.DataFrame(
        [
            {k: str(v) if isinstance(v, Decimal) else v for k, v in _fields(row)}
            for row in rows
        ],
        infer_schema_length=None,
    )


def _fields(row: Any) -> list[tuple[str, Any]]:
    return [(field.name, getattr(row, field.name)) for field in dataclasses.fields(row)]
