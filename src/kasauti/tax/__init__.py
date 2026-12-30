"""Capital gains tax by financial year."""

from kasauti.tax.calculator import tax_by_year, tax_for_year
from kasauti.tax.lots import LotBook
from kasauti.tax.models import (
    CarriedLoss,
    Lot,
    RealisedGain,
    TaxConfig,
    TaxYearSummary,
    add_months,
    financial_year,
)

__all__ = [
    "CarriedLoss",
    "Lot",
    "LotBook",
    "RealisedGain",
    "TaxConfig",
    "TaxYearSummary",
    "add_months",
    "financial_year",
    "tax_by_year",
    "tax_for_year",
]
