"""Command line entry point."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import date

from kasauti.backtest import (
    BenchmarkConfig,
    FundResult,
    RunRecord,
    Setup,
    Summary,
    hold_fund,
    load_runs,
    variations_tried,
)
from kasauti.backtest.walk_forward import (
    Choice,
    Job,
    WalkForwardConfig,
    account_job,
    average,
    judge,
    load_data,
    make_choices,
    neighbour_jobs,
    run_jobs,
    score,
    start_jobs,
)
from kasauti.config import Settings, load_toml
from kasauti.market_data import load_index
from kasauti.market_data.download import Outcome, download_prices
from kasauti.market_data.models import MarketDataConfig
from kasauti.strategy import Momentum, MomentumGrid, Strategy, StrategyConfig


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kasauti")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download missing NSE price files")
    download.add_argument(
        "--from",
        dest="first",
        type=date.fromisoformat,
        required=True,
        help="first date, such as 2024-07-01",
    )
    download.add_argument(
        "--to",
        dest="last",
        type=date.fromisoformat,
        default=date.today(),
        help="last date (default: today)",
    )
    download.add_argument(
        "--recheck",
        action="store_true",
        help="ask again for days that were not found before",
    )
    commands.add_parser("runs", help="list every saved backtest")
    research = commands.add_parser(
        "walk-forward", help="choose settings on early years and test on later ones"
    )
    research.add_argument(
        "--workers",
        type=int,
        default=4,
        help="backtests to run at once, each needing up to 3.5 GB (default: 4)",
    )
    options = parser.parse_args(arguments)
    if options.command == "runs":
        return _runs()
    if options.command == "walk-forward":
        return _walk_forward(max(1, options.workers))
    if options.first > options.last:
        parser.error("--from must not be after --to")
    if options.last > date.today():
        parser.error("--to must not be in the future")
    return _download(options.first, options.last, recheck=options.recheck)


def _download(first: date, last: date, *, recheck: bool) -> int:
    settings = Settings()
    config = load_toml(settings.config_dir / "market_data.toml", MarketDataConfig)
    raw_dir = settings.data_dir / "raw" / "bhavcopy"
    report = download_prices(
        first,
        last,
        raw_dir,
        settings.data_dir / "download_log.jsonl",
        config.download,
        progress=_show,
        recheck=recheck,
    )
    counts = [f"{len(days)} {o}" for o in Outcome if (days := report.days(o))]
    print(", ".join(counts) or "no trading days in that range")
    if report.stopped:
        print(f"Stopped early: {report.stopped}.")
        print(f"You can save the files by hand in {raw_dir}")
    failed = report.stopped or report.days(Outcome.FAILED)
    return 1 if failed else 0


def _show(day: date, outcome: Outcome, detail: str) -> None:
    if outcome not in (Outcome.ALREADY_SAVED, Outcome.KNOWN_MISSING):
        print(f"{day}  {outcome}  {detail}".rstrip(), flush=True)


def _walk_forward(workers: int) -> int:
    settings = Settings()
    folder = settings.config_dir
    config = load_toml(folder / "walk_forward.toml", WalkForwardConfig)
    momentum = load_toml(folder / "strategy.toml", StrategyConfig).momentum
    funds = load_toml(folder / "benchmarks.toml", BenchmarkConfig).funds
    setup = Setup.load(folder)
    tax = setup.tax.with_latest_rules_throughout()
    # Loading here first also rebuilds any old price files, once.
    market_days = load_data(folder, settings.data_dir).prices["date"].unique().sort()
    indices = {
        fund.name: load_index(settings.data_dir / "raw" / "indices", fund.index)
        for fund in funds
    }

    def run(jobs: Sequence[Job]) -> list[Summary]:
        return run_jobs(jobs, folder, settings.data_dir, workers)

    def hold(first: date) -> dict[str, FundResult]:
        days = market_days.filter(market_days.is_between(first, config.test_until))
        return {
            f.name: hold_fund(
                f, indices[f.name], days, config.cash, tax, setup.backtest
            )
            for f in funds
        }

    choices = make_choices(config, momentum, run)
    for choice in choices:
        _show_choice(choice, momentum.grid, config.choose_from)

    tested, rules = choices[:-1], config.pass_rules
    account = account_job(config, tested)
    others = [replace(account, cash=cash) for cash in config.other_cash]
    near = neighbour_jobs(account, tested, momentum.grid)
    later = start_jobs(account, rules.start_months)[1:]  # The first is the account
    slipped = replace(account, slippage_times=rules.slippage_times)
    results = run([account, slipped, *others, *later, *near])
    main, slow, *rest = results
    amounts, rest = rest[: len(others)], rest[len(others) :]
    starts, around = [main, *rest[: len(later)]], rest[len(later) :]

    held = hold(config.test_from)
    print(f"\nTest years, {config.test_from} to {config.test_until}")
    for cash, summary in zip(
        (config.cash, *config.other_cash), (main, *amounts), strict=True
    ):
        print(f"  Rs {cash:<29,}{_line(summary)}")
        print(f"      {_years(summary.return_by_year_pct)}")
        print(f"      stopped {', '.join(map(str, summary.stopped_on)) or 'never'}")
    for name, fund in held.items():
        print(f"  {name:32}{_line(fund)}\n      {_years(fund.return_by_year_pct)}")

    print("\nStart months")
    against = [
        hold(job.first)[rules.main_fund] for job in start_jobs(account, len(starts))
    ]
    for ours, fund in zip(starts, against, strict=True):
        print(f"  {fund.first}  {_line(ours)}, {fund.fund.name} {_line(fund)}")
    print("\nNeighbouring settings")
    for job, summary in zip(near, around, strict=True):
        print(f"  {_settings(job.strategy):32}{_line(summary)}")

    print("\nPass rules")
    pairs = list(zip(starts, against, strict=True))
    verdicts = judge(rules, main, held, slow, around, pairs)
    for verdict in verdicts:
        mark = "PASS" if verdict.passed else "FAIL"
        print(f"  {mark}  {verdict.rule}: {verdict.detail}")
    print("All passed" if all(v.passed for v in verdicts) else "Failed")
    return 0


def _show_choice(choice: Choice, grid: MomentumGrid, first: date) -> None:
    print(f"\nChosen on {first} to {choice.until}")
    for step, results in choice.results.items():
        mark = "*" if step is choice.step else " "
        print(f"{mark} {step}: {average(results):.1f}% a year on average")
        for setting, summary in results.items():
            best = step is choice.step and setting == choice.setting
            around = score(results, grid, setting)
            print(
                f"  {'*' if best else ' '} {_settings(setting):32}{_line(summary)}"
                f"  with neighbours {around:5.1f}%"
            )


def _settings(setting: Strategy) -> str:
    if not isinstance(setting, Momentum):
        return type(setting).__name__
    trend = "trend filter" if setting.trend_filter else "no filter"
    return f"{setting.rebalance_months} month, {setting.holdings} stocks, {trend}"


def _line(result: Summary | FundResult) -> str:
    annual = result.annual_return_if_sold_pct
    yearly = "    -" if annual is None else f"{annual:5.1f}%"
    return f"{yearly} a year if sold, worst fall {result.max_drawdown_pct:4.1f}%"


def _years(returns: dict[int, float]) -> str:
    return ", ".join(f"{year}: {value:.1f}%" for year, value in returns.items())


def _runs() -> int:
    records = load_runs(Settings().data_dir / "runs")
    for record in records:
        print(_describe(record))
    print(f"{len(records)} runs, {variations_tried(records)} different variations")
    return 0


def _describe(record: RunRecord) -> str:
    parameters = ", ".join(f"{k}={v}" for k, v in record.parameters.items())
    start = (
        f"{record.run_id}  {record.strategy}({parameters})  "
        f"{record.first} to {record.last}  Rs {record.cash:,}"
    )
    if (summary := record.summary) is None:
        return f"{start}  FAILED: {record.error}"
    annual = summary.annual_return_pct
    yearly = "under a year" if annual is None else f"{annual:.1f}% a year"
    if (other := record.never_restarted) and other.annual_return_pct is not None:
        yearly += f" ({other.annual_return_pct:.1f}% if never restarted)"
    marks = "  HOLDOUT" if record.holdout_unlocked else ""
    marks += "  uncommitted code" if record.uncommitted else ""
    return f"{start}  {yearly}, worst fall {summary.max_drawdown_pct:.1f}%{marks}"
