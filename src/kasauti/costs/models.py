"""Data models for trading costs."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNegative = Annotated[Decimal, Field(ge=0)]
Percent = Annotated[Decimal, Field(ge=0, le=100)]


class Side(StrEnum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True, slots=True)
class Trade:
    """One filled delivery trade. The price is raw, never adjusted."""

    date: date
    security_id: str
    side: Side
    quantity: int
    price: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.price, Decimal):
            raise TypeError("price must be a Decimal")
        if not self.price.is_finite() or self.price <= 0:
            raise ValueError(f"price must be above zero, got {self.price}")
        if not isinstance(self.quantity, int) or self.quantity <= 0:
            raise ValueError(
                f"quantity must be a whole number above zero, got {self.quantity}"
            )

    @property
    def value(self) -> Decimal:
        return self.price * self.quantity


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Costs of one trade in rupees, unrounded."""

    brokerage: Decimal
    stt: Decimal
    exchange: Decimal
    sebi: Decimal
    stamp_duty: Decimal
    gst: Decimal
    dp_charge: Decimal
    slippage: Decimal

    @property
    def charges(self) -> Decimal:
        """What the broker bills. Excludes slippage."""
        return (
            self.brokerage
            + self.stt
            + self.exchange
            + self.sebi
            + self.stamp_duty
            + self.gst
            + self.dp_charge
        )

    @property
    def total(self) -> Decimal:
        """Charges plus slippage. Do not use if the fill price includes slippage."""
        return self.charges + self.slippage


class CostRates(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_from: date
    brokerage_pct: Percent
    stt_pct: Percent
    exchange_pct: Percent
    sebi_per_crore: NonNegative
    stamp_duty_pct: Percent  # On buys
    stamp_duty_sell_pct: Percent = Decimal(0)  # Only before July 2020
    gst_pct: Percent
    dp_charge: NonNegative
    source: str
    unconfirmed: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _unconfirmed_names_exist(self) -> Self:
        if unknown := set(self.unconfirmed) - set(type(self).model_fields):
            raise ValueError(f"unconfirmed lists unknown fields: {sorted(unknown)}")
        return self


class Slippage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pct_per_side: Percent


class CostConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slippage: Slippage
    rates: tuple[CostRates, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _dates_ascend(self) -> Self:
        if any(a.effective_from >= b.effective_from for a, b in pairwise(self.rates)):
            raise ValueError("rates must be in date order with no repeated dates")
        return self

    def rates_on(self, day: date) -> CostRates:
        """Return the rates in force on a day, or raise if none are known."""
        for rates in reversed(self.rates):
            if rates.effective_from <= day:
                return rates
        raise LookupError(
            f"no cost rates for {day}; the earliest are from "
            f"{self.rates[0].effective_from}"
        )
