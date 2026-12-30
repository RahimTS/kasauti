from datetime import date
from decimal import Decimal

import polars as pl
import pytest

from kasauti.backtest import BenchmarkConfig, Fund, HoldoutError, Setup, hold_fund
from kasauti.config import Settings, load_toml
from kasauti.market_data import IndexHistory
from kasauti.market_data.indices import INDEX_SCHEMA

D = Decimal
FOLDER = Settings().config_dir
SETUP = Setup.load(FOLDER)
TODAY = SETUP.tax.with_latest_rules_throughout()
FREE = Fund(name="Free fund", index="INDEX", yearly_cost_pct=D(0), source="test")


def index_of(*levels: tuple[date, float]) -> IndexHistory:
    frame = pl.DataFrame(levels, schema=INDEX_SCHEMA, orient="row")
    return IndexHistory("INDEX", frame, "v1")


def hold(index, *, fund=FREE, cash="100000", tax=TODAY, days=None, unlock=False):
    days = index.levels["date"] if days is None else pl.Series(days)
    return hold_fund(
        fund, index, days, D(cash), tax, SETUP.backtest, unlock_holdout=unlock
    )


def test_a_long_holding_is_taxed_above_the_exemption():
    held = hold(index_of((date(2020, 1, 1), 100), (date(2024, 1, 1), 400)))
    assert held.final_value == 400_000
    # 12.5% of (3,00,000 - 1,25,000), plus 4% cess
    assert held.value_if_sold == 400_000 - 22_750
    assert held.annual_return_pct == pytest.approx(41.42, abs=0.01)
    assert held.annual_return_if_sold_pct == pytest.approx(39.37, abs=0.01)


def test_a_short_holding_is_taxed_in_full():
    held = hold(index_of((date(2023, 1, 2), 100), (date(2023, 6, 1), 110)))
    assert held.value_if_sold == 110_000 - 2_080
    assert held.annual_return_pct is None


def test_a_loss_is_not_taxed():
    held = hold(index_of((date(2020, 1, 1), 100), (date(2024, 1, 1), 60)))
    assert held.value_if_sold == held.final_value == 60_000


def test_rules_of_the_time_use_the_2018_value():
    index = index_of(
        (date(2015, 1, 1), 100), (date(2018, 1, 31), 300), (date(2020, 1, 1), 500)
    )
    # 10% of (2,00,000 - 1,00,000), plus 4% cess
    assert hold(index, tax=SETUP.tax).value_if_sold == 500_000 - 10_400
    # 12.5% of (4,00,000 - 1,25,000), plus 4% cess
    assert hold(index).value_if_sold == 500_000 - 35_750


def test_the_yearly_cost_is_taken_steadily():
    fund = FREE.model_copy(update={"yearly_cost_pct": D(1)})
    index = index_of(
        (date(2020, 1, 1), 100), (date(2022, 1, 1), 100), (date(2024, 1, 1), 100)
    )
    held = hold(index, fund=fund)
    assert float(held.final_value) == pytest.approx(100_000 * 0.99**4, abs=1)
    assert held.annual_return_pct == pytest.approx(-1)
    assert held.return_by_year_pct[2022] == pytest.approx(-1.99, abs=0.01)


def test_yearly_returns_and_the_worst_fall():
    held = hold(
        index_of(
            (date(2021, 1, 1), 100),
            (date(2021, 12, 31), 120),
            (date(2022, 6, 1), 90),
            (date(2022, 12, 30), 132),
        )
    )
    assert held.return_by_year_pct == pytest.approx({2021: 20, 2022: 10})
    assert held.max_drawdown_pct == pytest.approx(25)
    assert (held.drawdown_from, held.drawdown_to) == (
        date(2021, 12, 31),
        date(2022, 6, 1),
    )


def test_uses_only_the_days_asked_for():
    index = index_of(
        (date(2021, 1, 1), 50),
        (date(2021, 1, 4), 100),
        (date(2021, 1, 5), 110),
        (date(2021, 1, 6), 999),
    )
    held = hold(index, days=[date(2021, 1, 4), date(2021, 1, 5)])
    assert held.final_value == 110_000
    assert (held.first, held.last) == (date(2021, 1, 4), date(2021, 1, 5))


def test_refuses_a_day_without_a_level():
    index = index_of((date(2021, 1, 1), 100), (date(2021, 1, 5), 110))
    days = [date(2021, 1, 1), date(2021, 1, 4), date(2021, 1, 5)]
    with pytest.raises(ValueError, match="no level on 1 days, first 2021-01-04"):
        hold(index, days=days)


def test_refuses_the_wrong_index():
    fund = FREE.model_copy(update={"index": "OTHER"})
    with pytest.raises(ValueError, match="follows OTHER, not INDEX"):
        hold(index_of((date(2021, 1, 1), 100)), fund=fund)


def test_the_holdout_stays_locked():
    index = index_of((date(2024, 12, 31), 100), (date(2025, 1, 1), 110))
    with pytest.raises(HoldoutError):
        hold(index)
    assert hold(index, unlock=True).final_value == 110_000


def test_the_config_loads():
    funds = load_toml(FOLDER / "benchmarks.toml", BenchmarkConfig).funds
    assert {fund.index for fund in funds} == {"NIFTY 500", "NIFTY200 MOMENTUM 30"}
