"""Choose settings on early years, then test them on the years that follow."""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kasauti.backtest.benchmarks import FundResult
from kasauti.backtest.models import Setup
from kasauti.backtest.results import Summary
from kasauti.backtest.runs import run_and_save
from kasauti.config import load_toml
from kasauti.market_data import MarketData, load_index, prepare_prices
from kasauti.market_data.models import MarketDataConfig
from kasauti.risk import MiddleStep, StepChange
from kasauti.strategy import (
    MarketView,
    Momentum,
    MomentumConfig,
    MomentumGrid,
    Strategy,
    Weights,
)
from kasauti.tax import add_months

GRID_FIELDS = ("rebalance_months", "holdings", "trend_filter")
MARKET_INDEX = "NIFTY 500"


class Period(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    choose_until: date
    test_until: date


class PassRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    main_fund: str
    margin_points: float = Field(ge=0)
    max_fall_pct: float = Field(gt=0, le=100)
    years_to_beat: int = Field(gt=0)
    slippage_times: int = Field(gt=1)
    market_fund: str
    start_months: int = Field(gt=0, le=12)
    starts_to_beat: int = Field(gt=0)


class WalkForwardConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    choose_from: date
    cash: Annotated[Decimal, Field(gt=0)]
    other_cash: tuple[Annotated[Decimal, Field(gt=0)], ...]
    max_fall_pct: float = Field(gt=0, le=100)
    middle_steps: tuple[MiddleStep, ...] = Field(min_length=1)
    periods: tuple[Period, ...] = Field(min_length=1)
    pass_rules: PassRules

    @model_validator(mode="after")
    def _tests_follow_on(self) -> Self:
        days = [self.choose_from]
        for period in self.periods:
            days += [period.choose_until, period.test_until]
        if any(a > b for a, b in pairwise(days)) or any(
            p.choose_until >= p.test_until for p in self.periods
        ):
            raise ValueError("every test must come after its choice")
        if any(a.test_until != b.choose_until for a, b in pairwise(self.periods)):
            raise ValueError("each test must start where the last one ended")
        return self

    @property
    def test_from(self) -> date:
        return self.periods[0].choose_until + timedelta(days=1)

    @property
    def test_until(self) -> date:
        return self.periods[-1].test_until


@dataclass(frozen=True, slots=True)
class ChangingMomentum:
    """One account that moves to newly chosen settings when each test begins.

    The change takes effect at the first rebalance under the new settings.
    """

    phases: tuple[tuple[date, Momentum], ...]  # First day and settings, in order

    def __call__(self, view: MarketView) -> Weights | None:
        current = [chosen for start, chosen in self.phases if start <= view.day]
        if not current:
            raise ValueError(f"no settings were chosen for {view.day}")
        return current[-1](view)


@dataclass(frozen=True, slots=True)
class Job:
    strategy: Strategy
    first: date
    last: date
    cash: Decimal
    steps: tuple[StepChange, ...]  # The middle step to use from each date
    slippage_times: int = 1


@dataclass(frozen=True, slots=True)
class Choice:
    """What one set of choosing years led to."""

    until: date
    results: dict[MiddleStep, dict[Momentum, Summary]]
    step: MiddleStep
    setting: Momentum


@dataclass(frozen=True, slots=True)
class Verdict:
    rule: str
    passed: bool
    detail: str


# Runs backtests, in the order given
type Runner = Callable[[Sequence[Job]], list[Summary]]


def neighbours(grid: MomentumGrid, setting: Momentum) -> list[Momentum]:
    """The settings one step away in the grid, in one direction."""
    found = []
    for name in GRID_FIELDS:
        options: Sequence = getattr(grid, name)
        position = options.index(getattr(setting, name))
        for step in (position - 1, position + 1):
            if 0 <= step < len(options):
                found.append(replace(setting, **{name: options[step]}))
    return found


def score(
    results: Mapping[Momentum, Summary], grid: MomentumGrid, setting: Momentum
) -> float:
    """The average yearly return, after tax, of a setting and its neighbours."""
    around = [setting, *neighbours(grid, setting)]
    returns = [results[item].annual_return_if_sold_pct for item in around]
    if None in returns:
        raise ValueError("choose settings on at least a year")
    return fmean(value for value in returns if value is not None)


def choose(
    results: Mapping[Momentum, Summary], grid: MomentumGrid, max_fall_pct: float
) -> Momentum:
    """Pick the setting that did best together with its neighbours.

    Settings that fell too far cannot be picked, unless all of them did.
    """
    allowed = [s for s, r in results.items() if r.max_drawdown_pct <= max_fall_pct]
    # A tie goes to the setting listed first.
    return max(allowed or results, key=lambda setting: score(results, grid, setting))


def average(results: Mapping[Momentum, Summary]) -> float:
    """The average yearly return, after tax, over every setting."""
    returns = [r.annual_return_if_sold_pct for r in results.values()]
    if None in returns:
        raise ValueError("choose settings on at least a year")
    return fmean(value for value in returns if value is not None)


def choose_step(
    results: Mapping[MiddleStep, Mapping[Momentum, Summary]],
) -> MiddleStep:
    """Pick the middle step that did best on average, not for one lucky setting."""
    return max(results, key=lambda step: average(results[step]))


def make_choices(
    config: WalkForwardConfig, momentum: MomentumConfig, run: Runner
) -> list[Choice]:
    """Choose on each period's early years, and last on all the years.

    The last choice is the design for the holdout, if the tests pass.
    """
    variations = momentum.variations()
    ends = [p.choose_until for p in config.periods] + [config.test_until]
    keys = [
        (end, s, v) for end in ends for s in config.middle_steps for v in variations
    ]
    jobs = [
        Job(v, config.choose_from, end, config.cash, _always(step))
        for end, step, v in keys
    ]
    found = dict(zip(keys, run(jobs), strict=True))
    choices = []
    for end in ends:
        results = {
            step: {v: found[end, step, v] for v in variations}
            for step in config.middle_steps
        }
        step = choose_step(results)
        setting = choose(results[step], momentum.grid, config.max_fall_pct)
        choices.append(Choice(end, results, step, setting))
    return choices


def account_job(config: WalkForwardConfig, choices: Sequence[Choice]) -> Job:
    """One account over the test years, using each choice from the day after it."""
    starts = [choice.until + timedelta(days=1) for choice in choices]
    return Job(
        ChangingMomentum(
            tuple((s, c.setting) for s, c in zip(starts, choices, strict=True))
        ),
        config.test_from,
        config.test_until,
        config.cash,
        tuple(
            StepChange(effective_from=s, step=c.step)
            for s, c in zip(starts, choices, strict=True)
        ),
    )


def neighbour_jobs(
    account: Job, choices: Sequence[Choice], grid: MomentumGrid
) -> list[Job]:
    """Every setting next to a chosen one, each kept for all the test years."""
    around = dict.fromkeys(
        near for choice in choices for near in neighbours(grid, choice.setting)
    )
    return [replace(account, strategy=setting) for setting in around]


def start_jobs(account: Job, months: int) -> list[Job]:
    """The same account, started at the beginning of each of the first months."""
    return [
        replace(account, first=add_months(account.first, number))
        for number in range(months)
    ]


def judge(
    rules: PassRules,
    account: Summary,
    funds: Mapping[str, FundResult],
    slipped: Summary,
    near: Sequence[Summary],
    starts: Sequence[tuple[Summary, FundResult]],
) -> list[Verdict]:
    """Apply every pass rule. starts pairs each start with the main fund."""
    main, market = funds[rules.main_fund], funds[rules.market_fund]
    ours = _yearly(account)
    ahead = ours - _yearly(main)
    beats_funds = all(ours > _yearly(fund) for fund in funds.values())
    years = [
        year
        for year, value in account.return_by_year_pct.items()
        if value > main.return_by_year_pct[year]
    ]
    slow = _yearly(slipped)
    good = sum(_yearly(item) > _yearly(market) for item in near)
    won = sum(_yearly(own) > _yearly(fund) for own, fund in starts)
    deepest = max(own.max_drawdown_pct for own, _ in starts)
    return [
        Verdict(
            f"Beats the {main.fund.name} by {rules.margin_points:g} points a year, "
            "and every other fund",
            ahead >= rules.margin_points and beats_funds,
            f"{ours:.1f}% a year, {ahead:+.1f} points",
        ),
        Verdict(
            f"Worst fall of {rules.max_fall_pct:g}% or less",
            account.max_drawdown_pct <= rules.max_fall_pct,
            f"{account.max_drawdown_pct:.1f}%",
        ),
        Verdict(
            f"Beats the {main.fund.name} in {rules.years_to_beat} years or more",
            len(years) >= rules.years_to_beat,
            f"{len(years)} of {len(account.return_by_year_pct)}",
        ),
        Verdict(
            f"Beats every fund with {rules.slippage_times} times the slippage",
            all(slow > _yearly(fund) for fund in funds.values()),
            f"{slow:.1f}% a year",
        ),
        Verdict(
            f"Most neighbouring settings beat the {market.fund.name}",
            good * 2 > len(near),
            f"{good} of {len(near)}",
        ),
        Verdict(
            f"Beats the {main.fund.name} from {rules.starts_to_beat} start months or "
            f"more, and never falls more than {rules.max_fall_pct:g}%",
            won >= rules.starts_to_beat and deepest <= rules.max_fall_pct,
            f"{won} of {len(starts)}, deepest fall {deepest:.1f}%",
        ),
    ]


def _yearly(result: Summary | FundResult) -> float:
    if (value := result.annual_return_if_sold_pct) is None:
        raise ValueError("too short to compare")
    return value


def _always(step: MiddleStep) -> tuple[StepChange, ...]:
    return (StepChange(effective_from=date.min, step=step),)


# Each worker loads the data once and keeps it.
_loaded: tuple[MarketData, Setup, Path] | None = None


def run_jobs(
    jobs: Sequence[Job], config_dir: Path, data_dir: Path, workers: int
) -> list[Summary]:
    """Run and save backtests side by side, judged by today's tax rules."""
    with ProcessPoolExecutor(
        min(workers, len(jobs)), initializer=_load, initargs=(config_dir, data_dir)
    ) as pool:
        return list(pool.map(_run, jobs))


def load_data(config_dir: Path, data_dir: Path) -> MarketData:
    config = load_toml(config_dir / "market_data.toml", MarketDataConfig)
    index = load_index(data_dir / "raw" / "indices", MARKET_INDEX)
    return prepare_prices(data_dir, config).with_index(index)


def _load(config_dir: Path, data_dir: Path) -> None:
    global _loaded
    setup = Setup.load(config_dir)
    setup = replace(setup, tax=setup.tax.with_latest_rules_throughout())
    _loaded = load_data(config_dir, data_dir), setup, data_dir / "runs"


def setup_for(job: Job, setup: Setup) -> Setup:
    """The usual settings with the job's middle step and slippage."""
    first, *later = job.steps
    risk = setup.risk.model_copy(
        update={"middle_step": first.step, "middle_step_changes": tuple(later)}
    )
    slippage = setup.costs.slippage
    pct = slippage.pct_per_side * job.slippage_times
    slippage = slippage.model_copy(update={"pct_per_side": pct})
    costs = setup.costs.model_copy(update={"slippage": slippage})
    return replace(setup, risk=risk, costs=costs)


def _run(job: Job) -> Summary:
    if _loaded is None:
        raise RuntimeError("the worker has no data")
    data, setup, runs_dir = _loaded
    _, record = run_and_save(
        job.strategy,
        data,
        setup_for(job, setup),
        runs_dir,
        first=job.first,
        last=job.last,
        cash=job.cash,
    )
    if record.summary is None:
        raise RuntimeError(f"run {record.run_id} has no result")
    return record.summary
