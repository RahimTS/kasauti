from dataclasses import replace
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import polars as pl
import pytest
from pydantic import ValidationError
from test_engine import REAL, day, market
from test_momentum import BASE, START, recorded, three
from test_runs import result_of

from kasauti import cli
from kasauti.backtest import Fund, FundResult, Summary, summarise
from kasauti.backtest.walk_forward import (
    ChangingMomentum,
    Choice,
    Job,
    WalkForwardConfig,
    account_job,
    average,
    choose,
    choose_step,
    judge,
    make_choices,
    neighbour_jobs,
    neighbours,
    score,
    setup_for,
    start_jobs,
)
from kasauti.config import Settings, load_toml
from kasauti.market_data import IndexHistory
from kasauti.risk import MiddleStep
from kasauti.strategy import Momentum, StrategyConfig

FOLDER = Settings().config_dir
CONFIG = load_toml(FOLDER / "walk_forward.toml", WalkForwardConfig)
MOMENTUM = load_toml(FOLDER / "strategy.toml", StrategyConfig).momentum
GRID = MOMENTUM.grid
ANY = summarise(result_of([(date(2021, 1, 1), 100), (date(2022, 12, 31), 100)]))


def setting(months: int, holdings: int, trend: bool = False) -> Momentum:
    return Momentum(months, holdings, trend, 200, (12, 6), 200)


def summary(returned: float, fall: float = 10) -> Summary:
    return ANY.model_copy(
        update={
            "annual_return_if_sold_pct": returned,
            "annual_return_pct": -99.0,
            "max_drawdown_pct": fall,
        }
    )


def results(**changed: float) -> dict[Momentum, Summary]:
    """All settings return 10 a year, except those named like m3_h10."""
    return {
        v: summary(
            10
            if v.trend_filter
            else changed.get(f"m{v.rebalance_months}_h{v.holdings}", 10)
        )
        for v in MOMENTUM.variations()
    }


def test_neighbours_are_one_step_away():
    assert set(neighbours(GRID, setting(3, 10))) == {
        setting(1, 10),
        setting(6, 10),
        setting(3, 5),
        setting(3, 15),
        setting(3, 10, trend=True),
    }
    assert set(neighbours(GRID, setting(1, 15, trend=True))) == {
        setting(3, 15, trend=True),
        setting(1, 10, trend=True),
        setting(1, 15),
    }


def test_the_score_averages_a_setting_with_its_neighbours():
    found = results(m1_h5=50, m3_h5=20, m1_h10=30, m6_h15=99)
    # Itself, two neighbours without the filter, and one with it
    assert score(found, GRID, setting(1, 5)) == pytest.approx((50 + 20 + 30 + 10) / 4)


def test_prefers_a_good_area_to_one_lucky_setting():
    found = results(m1_h5=40, m6_h10=25, m6_h15=26, m3_h15=25, m3_h10=25)
    assert choose(found, GRID, 35) == setting(6, 15)


def test_leaves_out_settings_that_fell_too_far():
    found = results(m1_h5=60)
    assert choose(found, GRID, 35) == setting(1, 5)
    found[setting(1, 5)] = summary(60, fall=35.1)
    assert choose(found, GRID, 35) != setting(1, 5)
    found[setting(1, 5)] = summary(60, fall=35)
    assert choose(found, GRID, 35) == setting(1, 5)
    everything = {
        v: summary(r.annual_return_if_sold_pct or 0, 50) for v, r in found.items()
    }
    assert choose(everything, GRID, 35) == setting(1, 5)


NONE, TIMED, MARKET = MiddleStep.NONE, MiddleStep.TIMED, MiddleStep.MARKET


def test_the_middle_step_is_chosen_on_the_average_not_the_best():
    lucky = results(m1_h5=60)  # 50 above the rest, spread over 18
    steady = {v: summary(13) for v in MOMENTUM.variations()}
    assert average(lucky) == pytest.approx(10 + 50 / 18)
    assert choose_step({NONE: lucky, TIMED: steady}) is TIMED


def test_choices_use_only_their_own_years():
    """Each block of years favours a different step and setting."""
    best = {
        date(2017, 12, 31): (TIMED, setting(6, 15)),
        date(2019, 12, 31): (NONE, setting(1, 5)),
        date(2021, 12, 31): (MARKET, setting(3, 10)),
        date(2024, 12, 31): (TIMED, setting(1, 15, trend=True)),
    }
    asked: list[Job] = []

    def run(jobs):
        asked.extend(jobs)
        found = []
        for job in jobs:
            [change] = job.steps
            step, chosen = best[job.last]
            found.append(
                summary(
                    5
                    + 5 * (change.step is step)
                    + 90 * (job.strategy == chosen and change.step is step)
                )
            )
        return found

    choices = make_choices(CONFIG, MOMENTUM, run)
    # Neighbours share in a very good setting, so compare by the step and score.
    assert [(c.until, c.step) for c in choices] == [
        (until, step) for until, (step, _) in best.items()
    ]
    for choice in choices:
        chosen = best[choice.until][1]
        assert choice.setting in [chosen, *neighbours(GRID, chosen)]
    assert len(asked) == 4 * 3 * 18
    assert {job.first for job in asked} == {date(2013, 1, 2)}
    assert all(job.last < date(2025, 1, 1) for job in asked)


def picks() -> list[Choice]:
    chosen = [(TIMED, setting(1, 5)), (NONE, setting(3, 5)), (MARKET, setting(6, 5))]
    return [
        Choice(period.choose_until, {}, step, item)
        for period, (step, item) in zip(CONFIG.periods, chosen, strict=True)
    ]


def test_choices_take_over_the_day_after_their_years():
    job = account_job(CONFIG, picks())
    starts = [date(2018, 1, 1), date(2020, 1, 1), date(2022, 1, 1)]
    assert job.strategy == ChangingMomentum(
        tuple(zip(starts, [c.setting for c in picks()], strict=True))
    )
    assert [(c.effective_from, c.step) for c in job.steps] == [
        (starts[0], TIMED),
        (starts[1], NONE),
        (starts[2], MARKET),
    ]
    assert (job.first, job.last) == (starts[0], date(2024, 12, 31))
    risk = setup_for(job, REAL).risk
    assert [risk.middle_step_on(d) for d in (*starts, date(2021, 12, 31))] == [
        TIMED,
        NONE,
        MARKET,
        NONE,
    ]


def test_extra_slippage_changes_nothing_else():
    job = account_job(CONFIG, picks())
    usual, double = (
        setup_for(job, REAL),
        setup_for(replace(job, slippage_times=2), REAL),
    )
    before = REAL.costs.slippage.pct_per_side
    assert usual.costs == REAL.costs
    assert double.costs.slippage.pct_per_side == 2 * before
    assert double.costs.rates == REAL.costs.rates
    assert double.risk == usual.risk


def test_neighbours_and_start_months():
    account = account_job(CONFIG, picks())
    near = neighbour_jobs(account, picks(), GRID)
    assert {job.strategy for job in near} == {
        setting(1, 5),
        setting(3, 5),
        setting(6, 5),
        *(setting(m, 10) for m in (1, 3, 6)),
        *(setting(m, 5, trend=True) for m in (1, 3, 6)),
    }
    assert len(near) == 9
    assert {(job.first, job.steps) for job in near} == {(account.first, account.steps)}
    starts = start_jobs(account, 12)
    assert starts[0] == account
    assert [job.first for job in starts] == [date(2018, m, 1) for m in range(1, 13)]
    assert {job.last for job in starts} == {date(2024, 12, 31)}


YEARS = range(2018, 2025)


def fund(name: str, returned: float, by_year: float = 10) -> FundResult:
    return FundResult(
        fund=Fund(name=name, index="I", yearly_cost_pct=Decimal(0), source="test"),
        first=date(2018, 1, 1),
        last=date(2024, 12, 31),
        cash=Decimal(1),
        data_version="",
        final_value=Decimal(1),
        value_if_sold=Decimal(1),
        annual_return_pct=99,
        annual_return_if_sold_pct=returned,
        return_by_year_pct=dict.fromkeys(YEARS, by_year),
        max_drawdown_pct=0,
        drawdown_from=None,
        drawdown_to=None,
        days_below_peak=0,
    )


def passing() -> dict:
    """Results that only just pass every rule."""
    main = fund("Momentum 30 fund", 16)
    ours = summary(18, fall=35).model_copy(
        update={"return_by_year_pct": {y: 11 if y < 2022 else 10 for y in YEARS}}
    )
    return {
        "account": ours,
        "funds": {f.fund.name: f for f in (main, fund("Nifty 500 fund", 13))},
        "slipped": summary(16.1),
        "near": [summary(13.1), summary(13.1), summary(13)],
        "starts": [(summary(16.1, fall=35), main)] * 9 + [(summary(16), main)] * 3,
    }


def failed(**changed) -> list[int]:
    verdicts = judge(CONFIG.pass_rules, **(passing() | changed))
    assert len(verdicts) == 6
    return [n for n, verdict in enumerate(verdicts, 1) if not verdict.passed]


def test_results_that_just_pass():
    assert failed() == []


def test_each_rule_can_fail_alone():
    good = passing()
    account, starts, funds = good["account"], good["starts"], good["funds"]
    main = funds["Momentum 30 fund"]

    def ours(**update) -> Summary:
        return account.model_copy(update=update)

    assert failed(account=ours(annual_return_if_sold_pct=17.9)) == [1]
    better = funds | {"Nifty 500 fund": fund("Nifty 500 fund", 18)}
    assert failed(funds=better, slipped=summary(18.1), near=[summary(19)]) == [1]
    assert failed(account=ours(max_drawdown_pct=35.1)) == [2]
    three = {y: 11 if y < 2021 else 10 for y in YEARS}
    assert failed(account=ours(return_by_year_pct=three)) == [3]
    assert failed(slipped=summary(16)) == [4]
    assert failed(near=[summary(13.1), summary(13)]) == [5]
    assert failed(starts=[*starts[1:], (summary(16), main)]) == [6]
    assert failed(starts=[*starts[1:], (summary(20, fall=35.1), main)]) == [6]


def test_one_account_changes_settings_on_the_day():
    one, two = replace(BASE, holdings=1), BASE
    account = ChangingMomentum(((day(START), one), (day(80), two)))
    asked, result = recorded(account, market(**three()))
    assert [(d.month, len(w)) for d, w in asked.items()] == [
        (7, 1),
        (8, 1),
        (9, 2),
        (10, 2),
    ]
    assert result.daily.height == 120 - START + 1
    with pytest.raises(ValueError, match="no settings"):
        recorded(account, market(**three()), first=START - 1)


@pytest.mark.parametrize(
    "periods",
    [
        [("2018-01-01", "2017-01-01")],
        [("2012-01-01", "2019-01-01")],
        [("2017-12-31", "2017-12-31")],
        [("2017-12-31", "2019-12-31"), ("2020-12-31", "2021-12-31")],
        [("2017-12-31", "2019-12-31"), ("2018-12-31", "2021-12-31")],
    ],
)
def test_refuses_tests_that_do_not_follow_on(periods):
    values = CONFIG.model_dump()
    values["periods"] = [{"choose_until": a, "test_until": b} for a, b in periods]
    with pytest.raises(ValidationError):
        WalkForwardConfig.model_validate(values)


def test_the_config_stays_out_of_the_holdout():
    assert CONFIG.test_until < date(2025, 1, 1)
    assert CONFIG.cash == Decimal(100000)


def test_the_command_runs_from_start_to_end(monkeypatch, capsys):
    """With made-up results: nothing is backtested."""
    days = pl.date_range(date(2017, 12, 1), date(2024, 12, 31), eager=True)
    data = SimpleNamespace(prices=pl.DataFrame({"date": days}))
    levels = pl.DataFrame({"date": days, "level": [100.0] * len(days)})
    batches = []

    def run_all(jobs, *_):
        batches.append(jobs)
        flat = dict.fromkeys(YEARS, 5.0)
        return [
            summary(
                {10_000: 1, 1_000_000: 2}.get(int(job.cash), 8 - job.slippage_times)
            ).model_copy(update={"return_by_year_pct": flat})
            for job in jobs
        ]

    monkeypatch.setattr(cli, "run_jobs", run_all)
    monkeypatch.setattr(cli, "load_data", lambda *_: data)
    monkeypatch.setattr(cli, "load_index", lambda _, n: IndexHistory(n, levels, ""))
    assert cli.main(["walk-forward"]) == 0
    # 1 account, 1 with more slippage, 2 other amounts, 11 later starts, 3 neighbours
    assert [len(jobs) for jobs in batches] == [216, 18]
    printed = capsys.readouterr().out
    assert printed.count("Chosen on") == 4
    for line in ("Rs 100,000", "7.0% a year", "Rs 10,000", "2018-12-01", "12 of 12"):
        assert line in printed
    assert "Beats every fund with 2 times the slippage: 6.0% a year" in printed
    assert printed.count("PASS") == 6
    assert printed.endswith("All passed\n")
