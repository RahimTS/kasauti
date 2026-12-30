"""Data models for capital gains tax."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from itertools import pairwise
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Percent = Annotated[Decimal, Field(ge=0, le=100)]


def financial_year(day: date) -> int:
    """Return the year in which the financial year starts, 1 April."""
    return day.year if day.month >= 4 else day.year - 1


def add_months(day: date, months: int) -> date:
    """Move a date forward, using the month's last day if it is too short."""
    years, month = divmod(day.month - 1 + months, 12)
    year, month = day.year + years, month + 1
    return date(year, month, min(day.day, monthrange(year, month)[1]))


@dataclass(slots=True)
class Lot:
    """Shares acquired together. Cost includes deductible buying charges."""

    acquired: date
    quantity: int
    cost: Decimal
    # Total value on the grandfathering date, if bought by then
    fair_value: Decimal | None = None


@dataclass(frozen=True, slots=True)
class RealisedGain:
    """The part of a sale matched to one lot."""

    security_id: str
    acquired: date
    sold: date
    quantity: int
    proceeds: Decimal
    cost: Decimal
    fair_value: Decimal | None = None  # As in Lot, for the part sold

    @property
    def gain(self) -> Decimal:
        return self.proceeds - self.cost


@dataclass(frozen=True, slots=True)
class CarriedLoss:
    """An unused loss, as a positive amount, from an earlier year."""

    year: int
    short_term: Decimal
    long_term: Decimal


@dataclass(frozen=True, slots=True)
class TaxYearSummary:
    year: int
    short_term_net: Decimal  # This year's gains less losses, before any set-off
    long_term_net: Decimal
    taxable_short_term: Decimal  # After set-off
    taxable_long_term: Decimal  # After set-off and the exemption
    exemption_used: Decimal
    tax: Decimal
    cess: Decimal
    carried_forward: tuple[CarriedLoss, ...]  # Usable from next year

    @property
    def total(self) -> Decimal:
        return self.tax + self.cess


class TaxRates(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_from: date
    short_term_pct: Percent
    long_term_pct: Percent
    source: str


class YearRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_year: int
    long_term_exemption: Annotated[Decimal, Field(ge=0)]
    cess_pct: Percent
    long_term_taxed: bool = True
    dividends_taxed: bool = True
    source: str


class TaxConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    long_term_after_months: int = Field(gt=0)
    loss_carry_forward_years: int = Field(ge=0)
    dividend_pct: Percent
    grandfathered_until: date | None  # None if there is no such rule
    rates: tuple[TaxRates, ...] = Field(min_length=1)
    years: tuple[YearRules, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _entries_ascend(self) -> Self:
        if any(a.effective_from >= b.effective_from for a, b in pairwise(self.rates)):
            raise ValueError("rates must be in date order with no repeated dates")
        if any(a.from_year >= b.from_year for a, b in pairwise(self.years)):
            raise ValueError("years must be in order with no repeats")
        return self

    def with_latest_rules_throughout(self) -> Self:
        """Apply the newest rules to every year, to judge a strategy for today."""
        return self.model_copy(
            update={
                "rates": (
                    self.rates[-1].model_copy(update={"effective_from": date.min}),
                ),
                "years": (self.years[-1].model_copy(update={"from_year": 0}),),
                "grandfathered_until": None,
            }
        )

    def rates_on(self, day: date) -> TaxRates:
        for rates in reversed(self.rates):
            if rates.effective_from <= day:
                return rates
        raise LookupError(f"no tax rates for {day}")

    def rules_for(self, year: int) -> YearRules:
        for rules in reversed(self.years):
            if rules.from_year <= year:
                return rules
        raise LookupError(f"no tax rules for financial year {year}")

    def dividend_tax(self, amount: Decimal, year: int) -> Decimal:
        """Tax on dividends, which capital losses cannot reduce."""
        rules = self.rules_for(year)
        if not rules.dividends_taxed:
            return Decimal(0)
        cess = 1 + rules.cess_pct / 100
        return amount * self.dividend_pct / 100 * cess

    def is_long_term(self, acquired: date, sold: date) -> bool:
        return sold > add_months(acquired, self.long_term_after_months)
