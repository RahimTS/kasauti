"""Cut exposure as the portfolio falls from its highest value."""

from datetime import date
from decimal import Decimal

from kasauti.risk.models import MiddleStep, RiskConfig
from kasauti.tax import add_months

FULL = Decimal(1)


class DrawdownGuard:
    """Turns portfolio values into the share of the target to keep invested.

    Give it one value per day, with deposits and withdrawals stripped out.
    After a stop, exposure stays at zero until restart is called. In live trading
    only the owner may do that.
    """

    def __init__(self, config: RiskConfig) -> None:
        self._config = config
        self._clear()

    def _clear(self) -> None:
        self._peak = Decimal(0)
        # The timed and market steps start measuring again after each cut ends.
        # The stop is always measured from the true peak.
        self._step_peak = Decimal(0)
        self._cut_on: date | None = None
        self.drawdown = Decimal(0)  # 0.15 is a fall of 15%
        self.exposure = FULL
        self.stopped = False

    def restart(self) -> None:
        """Start again after a stop, measuring falls from the next value."""
        self._clear()

    def waits_for_market(self, day: date) -> bool:
        """Whether update needs to know if the market has recovered."""
        waiting = self._cut_on is not None and not self.stopped
        return waiting and self._config.middle_step_on(day) is MiddleStep.MARKET

    def update(
        self, day: date, value: Decimal, *, market_recovered: bool = False
    ) -> Decimal:
        """Record a day's value and return the exposure to use from now on."""
        self._peak = max(self._peak, value)
        self._step_peak = max(self._step_peak, value)
        if self._peak <= 0:
            raise ValueError("the portfolio has never been worth anything")
        self.drawdown = 1 - value / self._peak
        step = self._config.middle_step_on(day)
        if self.stopped or self.drawdown * 100 >= self._config.stop_at_drawdown_pct:
            self.stopped = True
            self.exposure = Decimal(0)
        elif self._cut_on is None:
            fall = (1 - value / self._step_peak) * 100
            if (
                step is not MiddleStep.NONE
                and fall >= self._config.reduce_at_drawdown_pct
            ):
                self._cut_on = day
                self.exposure = self._config.reduced_exposure_pct / 100
        elif self._cut_is_over(day, step, self._cut_on, market_recovered):
            self._cut_on = None
            self.exposure = FULL
            if step is not MiddleStep.RECOVERY:
                self._step_peak = value
        return self.exposure

    def _cut_is_over(
        self, day: date, step: MiddleStep, cut_on: date, market_recovered: bool
    ) -> bool:
        match step:
            case MiddleStep.RECOVERY:
                return self.drawdown * 100 < self._config.restore_below_drawdown_pct
            case MiddleStep.TIMED:
                return day >= add_months(cut_on, self._config.restore_after_months)
            case MiddleStep.MARKET:
                return market_recovered
            case MiddleStep.NONE:
                return True  # The rule changed while a cut was in force
