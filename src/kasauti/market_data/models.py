"""Data models for market data."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import Self

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

PRICE_SCHEMA = pl.Schema(
    {
        "date": pl.Date,
        "symbol": pl.String,
        "series": pl.String,
        "isin": pl.String,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "prev_close": pl.Float64,  # As published: not adjusted for splits
        "volume": pl.Int64,
        "turnover": pl.Float64,
        "source_file": pl.String,
    }
)
PRICE_KEY = ["date", "symbol", "series"]


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"  # Handled automatically, listed so it can be reviewed


class Issue(BaseModel):
    """A problem found in the data. Problems are reported, never repaired."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    severity: Severity
    check: str
    detail: str
    day: date | None = None
    symbol: str | None = None
    source_file: str | None = None


class Exclusion(BaseModel):
    """Rows left out of the stored prices, counted by series and reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str
    series: str
    rows: int


class ActionKind(StrEnum):
    SPLIT = "split"  # Also consolidations, where new_shares is the smaller number
    BONUS = "bonus"
    DIVIDEND = "dividend"
    RIGHTS = "rights"
    DEMERGER = "demerger"
    SCHEME = "scheme"  # Perhaps a demerger, or bonus debentures
    BUYBACK = "buyback"
    MEETING = "meeting"
    UNKNOWN = "unreadable event"  # May have changed the number of shares


class CorporateAction(BaseModel):
    """One event. A file row that names two events becomes two of these."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str  # NSE lists past events under later symbols
    ex_date: date
    kind: ActionKind
    text: str
    # Splits and bonuses only: old_shares become new_shares
    new_shares: int | None = Field(default=None, gt=0)
    old_shares: int | None = Field(default=None, gt=0)
    # As NSE lists it, which may be the value after a later split
    face_value: Decimal | None = Field(default=None, gt=0)
    # Rights only, once valued. The number of shares held does not change.
    rights_factor: Fraction | None = Field(default=None, gt=0, le=1)

    @property
    def factor(self) -> Fraction | None:
        """What to multiply earlier prices by, if the event needs adjusting."""
        if self.rights_factor is not None:
            return self.rights_factor
        if self.new_shares is None or self.old_shares is None:
            return None
        return Fraction(self.old_shares, self.new_shares)


class ShareRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    series: tuple[str, ...] = Field(min_length=1)
    isin_prefixes: tuple[str, ...] = Field(min_length=1)
    isin_security_types: tuple[str, ...] = Field(min_length=1)


class Limits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_csv_bytes: int = Field(gt=0)


class CheckRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    large_move_pct: float = Field(gt=0)
    average_price_tolerance_pct: float = Field(ge=0)
    prev_close_tolerance: float = Field(ge=0)


class ConfirmedRename(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    date: date
    old_symbol: str
    new_symbol: str


class HistoryRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_gap_without_isin_days: int = Field(gt=0)
    rename_window_days: int = Field(gt=0)
    confirmed_renames: tuple[ConfirmedRename, ...] = ()


class ActionRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    price_tolerance_pct: float = Field(gt=0)
    rights_tolerance_pct: float = Field(gt=0)
    price_check_window_days: int = Field(ge=0)
    unexplained_gap_pct: float = Field(gt=0)
    unexplained_gap_rupees: float = Field(ge=0)
    isin_change_window_days: int = Field(ge=0)


class DownloadRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str = Field(pattern=r"^https://[^/].*[^/]$")
    new_format_from: date
    delay_seconds: float = Field(ge=1)
    timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1, le=5)
    backoff_seconds: float = Field(ge=1)
    stop_after_failures: int = Field(ge=1)
    stop_after_not_found: int = Field(ge=1)
    settled_after_days: int = Field(ge=1)
    weekend_sessions: frozenset[date] = frozenset()


class UniverseRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    series: tuple[str, ...] = Field(min_length=1)
    history_days: int = Field(gt=0)
    min_traded_pct: float = Field(gt=0, le=100)
    turnover_days: int = Field(gt=0)
    min_median_turnover: float = Field(ge=0)
    max_stocks: int = Field(gt=0)
    exclude_after_event_days: int = Field(ge=0)

    @model_validator(mode="after")
    def _turnover_fits_history(self) -> Self:
        if self.turnover_days > self.history_days:
            raise ValueError("turnover_days must not be more than history_days")
        return self


class MarketDataConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shares: ShareRules
    limits: Limits
    checks: CheckRules
    history: HistoryRules
    actions: ActionRules
    download: DownloadRules
    universe: UniverseRules
