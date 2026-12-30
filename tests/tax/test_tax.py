from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from kasauti.config import Settings, load_toml
from kasauti.tax import (
    CarriedLoss,
    RealisedGain,
    TaxConfig,
    financial_year,
    tax_by_year,
    tax_for_year,
)

CONFIG = load_toml(Settings().config_dir / "tax.toml", TaxConfig)


def realised(amount: int | Decimal, sold: date, *, long: bool = False) -> RealisedGain:
    """A gain or loss of the given amount, held for about 2 years or 1 month."""
    acquired = date(sold.year - 2, 2, 1) if long else sold.replace(day=1)
    base = Decimal(10_000_000)
    return RealisedGain("X", acquired, sold, 1, base + amount, base)


def short(amount: int | Decimal, sold: date = date(2025, 6, 10)) -> RealisedGain:
    return realised(amount, sold)


def long(amount: int | Decimal, sold: date = date(2025, 6, 10)) -> RealisedGain:
    return realised(amount, sold, long=True)


@pytest.mark.parametrize(
    ("day", "year"),
    [(date(2025, 3, 31), 2024), (date(2025, 4, 1), 2025), (date(2026, 1, 1), 2025)],
)
def test_financial_year(day: date, year: int):
    assert financial_year(day) == year


@pytest.mark.parametrize(
    ("acquired", "sold", "is_long"),
    [
        (date(2025, 1, 15), date(2026, 1, 15), False),  # Exactly 12 months
        (date(2025, 1, 15), date(2026, 1, 16), True),
        (date(2024, 2, 29), date(2025, 2, 28), False),
        (date(2024, 2, 29), date(2025, 3, 1), True),
    ],
)
def test_holding_period(acquired: date, sold: date, is_long: bool):
    assert CONFIG.is_long_term(acquired, sold) is is_long


def test_short_term_tax_with_cess():
    result = tax_for_year([short(100_000)], 2025, CONFIG)
    assert result.tax == 20_000
    assert result.cess == 800
    assert result.total == 20_800


@pytest.mark.parametrize(
    ("gain", "total"), [(125_000, 0), (125_001, "0.13"), (225_000, 13_000)]
)
def test_long_term_exemption(gain: int, total: int | str):
    assert tax_for_year([long(gain)], 2025, CONFIG).total == Decimal(total)


def test_rates_change_on_23_july_2024():
    before, after = date(2024, 7, 22), date(2024, 7, 23)
    gains = [short(100_000, before), short(100_000, after)]
    assert tax_for_year(gains, 2024, CONFIG).tax == 15_000 + 20_000


def test_2024_exemption_covers_the_year_and_uses_the_higher_rate_first():
    gains = [long(100_000, date(2024, 7, 22)), long(100_000, date(2024, 7, 23))]
    result = tax_for_year(gains, 2024, CONFIG)
    assert result.exemption_used == 125_000
    assert result.tax == 7_500  # 75,000 left, all at 10%


def test_older_exemption_is_one_lakh():
    result = tax_for_year([long(150_000, date(2023, 6, 10))], 2023, CONFIG)
    assert result.tax == 5_000


def test_short_term_loss_offsets_any_gain():
    result = tax_for_year(
        [short(-300_000), short(100_000), long(400_000)], 2025, CONFIG
    )
    assert result.taxable_short_term == 0
    assert result.taxable_long_term == 75_000
    assert result.carried_forward == ()


def test_long_term_loss_does_not_offset_short_term_gain():
    result = tax_for_year([long(-50_000), short(100_000)], 2025, CONFIG)
    assert result.tax == 20_000
    assert result.carried_forward == (CarriedLoss(2025, Decimal(0), Decimal(50_000)),)


def test_long_term_loss_is_used_before_short_term_loss_on_long_term_gain():
    gains = [long(100_000), long(-60_000), short(-80_000)]
    result = tax_for_year(gains, 2025, CONFIG)
    assert result.carried_forward == (CarriedLoss(2025, Decimal(40_000), Decimal(0)),)


def test_losses_are_used_before_the_exemption():
    brought = [CarriedLoss(2024, Decimal(0), Decimal(100_000))]
    result = tax_for_year([long(100_000)], 2025, CONFIG, brought)
    assert result.exemption_used == 0
    assert result.carried_forward == ()


def test_oldest_brought_forward_loss_is_used_first():
    brought = [
        CarriedLoss(2024, Decimal(50), Decimal(0)),
        CarriedLoss(2022, Decimal(50), Decimal(0)),
    ]
    result = tax_for_year([short(70)], 2025, CONFIG, brought)
    assert result.carried_forward == (CarriedLoss(2024, Decimal(30), Decimal(0)),)


@pytest.mark.parametrize(("sale_year", "tax"), [(2028, 0), (2029, 20_000)])
def test_losses_expire_after_eight_years(sale_year: int, tax: int):
    gains = [
        short(-100_000, date(2020, 6, 10)),
        short(100_000, date(sale_year, 6, 10)),
    ]
    summaries = tax_by_year(gains, CONFIG)
    assert [s.year for s in summaries] == list(range(2020, sale_year + 1))
    assert summaries[-1].tax == tax


def test_year_end_separates_gains():
    gains = [short(-100, date(2026, 3, 31)), short(100, date(2026, 4, 1))]
    first, second = tax_by_year(gains, CONFIG)
    assert first.short_term_net == -100
    assert second.short_term_net == 100
    assert second.tax == 0


def test_no_sales_means_no_years():
    assert tax_by_year([], CONFIG) == []


def test_sale_from_another_year_is_refused():
    with pytest.raises(ValueError, match="not in financial year"):
        tax_for_year([short(100)], 2024, CONFIG)


def old_shares(sold: date, proceeds: int, cost: int, value: int | None) -> RealisedGain:
    fair_value = None if value is None else Decimal(value)
    bought = date(2018, 1, 31)
    return RealisedGain(
        "X", bought, sold, 1, Decimal(proceeds), Decimal(cost), fair_value
    )


@pytest.mark.parametrize(
    ("proceeds", "cost", "value", "net"),
    [
        (900, 100, 600, 300),  # The value in January 2018 becomes the cost
        (900, 700, 600, 200),  # Unless the real cost was higher
        (500, 100, 600, 0),  # It cannot turn a gain into a loss
        (500, 700, 600, -200),  # A real loss stays
    ],
)
def test_grandfathered_cost(proceeds: int, cost: int, value: int, net: int):
    gain = old_shares(date(2019, 6, 10), proceeds, cost, value)
    assert tax_for_year([gain], 2019, CONFIG).long_term_net == net


def test_grandfathering_is_only_for_long_term_sales():
    gain = old_shares(date(2018, 6, 11), 900, 100, 600)
    assert tax_for_year([gain], 2018, CONFIG).short_term_net == 800


def test_a_grandfathered_sale_needs_the_old_value():
    with pytest.raises(ValueError, match="2018-01-31 is needed"):
        tax_for_year([old_shares(date(2025, 6, 10), 2, 1, None)], 2025, CONFIG)


MARCH_2018 = date(2018, 3, 20)


def test_long_term_gains_and_losses_did_not_count_before_april_2018():
    gains = [long(500_000, MARCH_2018), short(1000, MARCH_2018)]
    result = tax_for_year(gains, 2017, CONFIG)
    assert result.total == Decimal("154.5")  # 15% and 3% cess, on 1000
    losses = tax_for_year([long(-500_000, MARCH_2018)], 2017, CONFIG)
    assert losses.carried_forward == ()


def test_exempt_gains_do_not_use_up_short_term_losses():
    gains = [long(5000, MARCH_2018), short(-1000, MARCH_2018)]
    [carried] = tax_for_year(gains, 2017, CONFIG).carried_forward
    assert carried.short_term == 1000


@pytest.mark.parametrize(("year", "tax"), [(2017, "0"), (2019, "0"), (2020, "20.8")])
def test_dividends_are_taxed_from_april_2020(year: int, tax: str):
    assert CONFIG.dividend_tax(Decimal(100), year) == Decimal(tax)


def test_todays_rules_can_be_used_for_every_year():
    config = CONFIG.with_latest_rules_throughout()
    gains = [long(500_000, MARCH_2018), short(1000, MARCH_2018)]
    now = [long(500_000), short(1000)]
    then_tax = tax_for_year(gains, 2017, config).total
    assert then_tax == tax_for_year(now, 2025, CONFIG).total
    assert config.dividend_tax(Decimal(100), 2012) == Decimal("20.8")


def test_sale_before_the_first_rules_is_refused():
    with pytest.raises(LookupError):
        tax_by_year([short(100, date(2008, 3, 31))], CONFIG)


@pytest.mark.parametrize("section", ["rates", "years"])
def test_config_rejects_unordered_entries(section: str):
    data = CONFIG.model_dump()
    with pytest.raises(ValidationError, match="order"):
        TaxConfig.model_validate(data | {section: data[section][::-1]})


gain_lists = st.lists(
    st.builds(
        realised,
        st.integers(-1_000_000, 1_000_000),
        st.dates(date(2020, 4, 1), date(2032, 3, 31)),
        long=st.booleans(),
    ),
    max_size=12,
)


@given(gain_lists)
def test_tax_is_never_negative_nor_above_the_top_rate(gains: list[RealisedGain]):
    profit = sum(max(g.gain, Decimal(0)) for g in gains)
    total = sum(s.total for s in tax_by_year(gains, CONFIG))
    assert 0 <= total <= profit * Decimal("0.208")


@given(
    gain_lists, st.integers(1, 1_000_000), st.dates(date(2020, 4, 1), date(2032, 3, 31))
)
def test_an_extra_loss_never_raises_the_same_years_tax(
    gains: list[RealisedGain], loss: int, day: date
):
    year = financial_year(day)
    this_year = [g for g in gains if financial_year(g.sold) == year]
    before = tax_for_year(this_year, year, CONFIG)
    after = tax_for_year([*this_year, short(-loss, day)], year, CONFIG)
    assert after.total <= before.total


def test_a_loss_in_its_last_year_is_not_carried_further():
    brought = [CarriedLoss(2020, Decimal(100), Decimal(0))]
    assert tax_for_year([], 2027, CONFIG, brought).carried_forward == tuple(brought)
    assert tax_for_year([], 2028, CONFIG, brought).carried_forward == ()
