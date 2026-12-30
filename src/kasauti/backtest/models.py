"""Settings and records for backtests."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kasauti.config import load_toml
from kasauti.costs import CostConfig, Side
from kasauti.market_data import MarketDataConfig
from kasauti.market_data.models import UniverseRules
from kasauti.risk import RiskConfig
from kasauti.tax import TaxConfig


class HoldoutError(ValueError):
    """The run would use data set aside for the final check."""


class Worthless(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    last_day: date


class BacktestConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    holdout_from: date
    locked_move_pct: float = Field(gt=0)
    buy_days: int = Field(gt=0)
    price_limits_pct: tuple[float, ...]
    scheme_drop_pct: float = Field(gt=0)
    closed_after_days: int = Field(gt=0)
    restart_after_months: int | None = Field(default=None, gt=0)  # None is never
    worthless: tuple[Worthless, ...] = ()

    def check_holdout(self, last: date, *, unlocked: bool) -> None:
        if last >= self.holdout_from and not unlocked:
            raise HoldoutError(
                f"{last} is in the holdout, which starts on {self.holdout_from}"
            )


@dataclass(frozen=True, slots=True)
class Setup:
    """Every setting a backtest uses."""

    backtest: BacktestConfig
    risk: RiskConfig
    costs: CostConfig
    tax: TaxConfig
    universe: UniverseRules

    @classmethod
    def load(cls, folder: Path) -> "Setup":
        return cls(
            load_toml(folder / "backtest.toml", BacktestConfig),
            load_toml(folder / "risk.toml", RiskConfig),
            load_toml(folder / "costs.toml", CostConfig),
            load_toml(folder / "tax.toml", TaxConfig),
            load_toml(folder / "market_data.toml", MarketDataConfig).universe,
        )


@dataclass(frozen=True, slots=True)
class Fill:
    """What happened to an order on one day. Zero filled is a failed attempt."""

    day: date
    security_id: str
    side: Side
    ordered: int
    filled: int
    price: Decimal | None  # Includes slippage
    slippage: Decimal = Decimal(0)  # What it cost in total
    reason: str = ""  # Why less than ordered was filled


@dataclass(frozen=True, slots=True)
class Note:
    """Something in a run that needs a look, such as an estimated value."""

    day: date
    security_id: str
    text: str
