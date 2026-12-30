"""Settings for portfolio limits."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Percent = Annotated[Decimal, Field(gt=0, lt=100)]


class MiddleStep(StrEnum):
    """How a cut in exposure, made before the stop, ends."""

    RECOVERY = "recovery"  # When the fall is small again
    NONE = "none"  # There is no cut, only the stop
    TIMED = "timed"  # After a fixed time
    MARKET = "market"  # When the market is no longer below its average


class StepChange(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_from: date
    step: MiddleStep


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reduce_at_drawdown_pct: Percent
    reduced_exposure_pct: Percent
    middle_step: MiddleStep
    # Later changes of rule. Only walk-forward tests use these.
    middle_step_changes: tuple[StepChange, ...] = ()
    restore_below_drawdown_pct: Percent  # For the recovery step
    restore_after_months: int = Field(gt=0)  # For the timed step
    market_average_days: int = Field(gt=0)  # For the market step
    stop_at_drawdown_pct: Percent
    max_order_turnover_pct: Percent
    turnover_days: int = Field(gt=0)

    @model_validator(mode="after")
    def _limits_ascend(self) -> Self:
        if not (
            self.restore_below_drawdown_pct
            < self.reduce_at_drawdown_pct
            < self.stop_at_drawdown_pct
        ):
            raise ValueError("drawdown limits must rise: restore, reduce, stop")
        days = [change.effective_from for change in self.middle_step_changes]
        if any(a >= b for a, b in pairwise(days)):
            raise ValueError("changes must be in date order with no repeated dates")
        return self

    def middle_step_on(self, day: date) -> MiddleStep:
        for change in reversed(self.middle_step_changes):
            if change.effective_from <= day:
                return change.step
        return self.middle_step
