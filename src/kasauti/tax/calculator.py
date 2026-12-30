"""Capital gains tax by financial year."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from decimal import Decimal

from kasauti.tax.models import (
    CarriedLoss,
    RealisedGain,
    TaxConfig,
    TaxYearSummary,
    financial_year,
)

ZERO = Decimal(0)
HUNDRED = Decimal(100)

type GainsByRate = dict[Decimal, Decimal]


def _use(amount: Decimal, gains: GainsByRate) -> Decimal:
    """Take an amount off gains, highest tax rate first. Return what is left."""
    for rate in sorted(gains, reverse=True):
        used = min(amount, gains[rate])
        gains[rate] -= used
        amount -= used
    return amount


def _tax(gains: GainsByRate) -> Decimal:
    return sum((gain * rate / HUNDRED for rate, gain in gains.items()), ZERO)


def _long_term_gain(item: RealisedGain, config: TaxConfig) -> Decimal:
    """The gain, with the cost raised to the grandfathered value if that is higher.

    The raised cost never exceeds the sale, so it cannot create a loss.
    """
    until = config.grandfathered_until
    if until is None or item.acquired > until:
        return item.gain
    if item.fair_value is None:
        raise ValueError(
            f"{item.security_id} was bought on {item.acquired}, so its value on "
            f"{until} is needed"
        )
    return item.proceeds - max(item.cost, min(item.fair_value, item.proceeds))


def tax_for_year(
    gains: Iterable[RealisedGain],
    year: int,
    config: TaxConfig,
    brought_forward: Sequence[CarriedLoss] = (),
) -> TaxYearSummary:
    """Work out one financial year's tax.

    This year's losses are used first, then older ones, oldest first. Long-term
    gains absorb long-term losses first, because those have no other use. All
    losses are used before the long-term exemption, as the law requires.
    """
    rules = config.rules_for(year)
    short: GainsByRate = defaultdict(lambda: ZERO)
    long: GainsByRate = defaultdict(lambda: ZERO)
    short_loss = long_loss = ZERO

    for item in gains:
        if financial_year(item.sold) != year:
            raise ValueError(f"sale on {item.sold} is not in financial year {year}")
        rates = config.rates_on(item.sold)
        is_long = config.is_long_term(item.acquired, item.sold)
        if is_long and not rules.long_term_taxed:
            continue
        gain = _long_term_gain(item, config) if is_long else item.gain
        if gain >= 0:
            bucket = long if is_long else short
            bucket[rates.long_term_pct if is_long else rates.short_term_pct] += gain
        elif is_long:
            long_loss -= gain
        else:
            short_loss -= gain

    short_net = sum(short.values(), ZERO) - short_loss
    long_net = sum(long.values(), ZERO) - long_loss

    carried = []
    current = CarriedLoss(year, short_loss, long_loss)
    usable = [
        loss
        for loss in sorted(brought_forward, key=lambda loss: loss.year)
        if year - loss.year <= config.loss_carry_forward_years
    ]
    for loss in (current, *usable):
        long_left = _use(loss.long_term, long)
        short_left = _use(_use(loss.short_term, short), long)
        expires_now = year - loss.year >= config.loss_carry_forward_years
        if (short_left or long_left) and not expires_now:
            carried.append(CarriedLoss(loss.year, short_left, long_left))

    exemption_used = rules.long_term_exemption - _use(rules.long_term_exemption, long)
    tax = _tax(short) + _tax(long)
    return TaxYearSummary(
        year=year,
        short_term_net=short_net,
        long_term_net=long_net,
        taxable_short_term=sum(short.values(), ZERO),
        taxable_long_term=sum(long.values(), ZERO),
        exemption_used=exemption_used,
        tax=tax,
        cess=tax * rules.cess_pct / HUNDRED,
        carried_forward=tuple(sorted(carried, key=lambda loss: loss.year)),
    )


def tax_by_year(
    gains: Iterable[RealisedGain], config: TaxConfig
) -> list[TaxYearSummary]:
    """Work out tax for every year from the first sale to the last."""
    by_year: defaultdict[int, list[RealisedGain]] = defaultdict(list)
    for item in gains:
        by_year[financial_year(item.sold)].append(item)
    if not by_year:
        return []
    summaries = []
    losses: tuple[CarriedLoss, ...] = ()
    for year in range(min(by_year), max(by_year) + 1):
        summary = tax_for_year(by_year.get(year, []), year, config, losses)
        losses = summary.carried_forward
        summaries.append(summary)
    return summaries
