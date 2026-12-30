from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kasauti.config import Settings, load_toml
from kasauti.costs import CostConfig, Side, Trade
from kasauti.ledger import EntryKind, InsufficientCashError, Ledger
from kasauti.tax import TaxConfig

FOLDER = Settings().config_dir
COSTS = load_toml(FOLDER / "costs.toml", CostConfig)
TAX = load_toml(FOLDER / "tax.toml", TaxConfig)
# Hand-worked cases are easier to follow without charges.
FREE = COSTS.model_copy(
    update={
        "rates": tuple(
            rates.model_copy(
                update=dict.fromkeys(
                    (
                        "brokerage_pct",
                        "stt_pct",
                        "exchange_pct",
                        "sebi_per_crore",
                        "stamp_duty_pct",
                        "gst_pct",
                        "dp_charge",
                    ),
                    Decimal(0),
                )
            )
            for rates in COSTS.rates
        )
    }
)
D = Decimal
MAY, JUN, JUL = date(2025, 5, 1), date(2025, 6, 2), date(2025, 7, 1)
APRIL = date(2026, 4, 1)  # The next financial year
PAISA = D("0.000001")


def buy(day: date, quantity: int, price: str, stock: str = "X") -> Trade:
    return Trade(day, stock, Side.BUY, quantity, D(price))


def sell(day: date, quantity: int, price: str, stock: str = "X") -> Trade:
    return Trade(day, stock, Side.SELL, quantity, D(price))


def account(cash: str = "10000", costs: CostConfig = FREE) -> Ledger:
    ledger = Ledger(costs, TAX)
    ledger.deposit(MAY, D(cash))
    return ledger


def holding(quantity: int = 10, price: str = "100") -> Ledger:
    ledger = account()
    ledger.trade([buy(MAY, quantity, price)])
    return ledger


def test_charges_match_the_spec():
    ledger = account(costs=COSTS)
    day = date(2026, 12, 30)
    ledger.trade([buy(day, 2, "1000")])
    assert ledger.cash == D(10000) - D("2002.374812")
    ledger.trade([sell(day + timedelta(1), 2, "1000")])
    assert ledger.cash == D(10000) - D("2.374812") - D("17.414812")
    assert ledger.holdings == {}


def test_selling_first_can_pay_for_buying():
    ledger = holding(100)
    assert ledger.cash == 0
    ledger.trade([sell(JUN, 50, "100"), buy(JUN, 50, "100", "Y")])
    assert ledger.holdings == {"X": 50, "Y": 50}
    assert ledger.cash == 0


@pytest.mark.parametrize(
    ("trades", "error"),
    [
        ([sell(JUN, 5, "100"), buy(JUN, 100, "100", "Y")], InsufficientCashError),
        ([buy(JUN, 5, "100", "Y"), sell(JUN, 11, "100")], ValueError),
        ([buy(JUN, 1, "100", "Y"), sell(JUL, 1, "100")], ValueError),
    ],
)
def test_a_day_that_cannot_be_traded_changes_nothing(trades, error):
    ledger = holding()
    before = (ledger.cash, ledger.holdings, ledger.entries, ledger.tax_owed())
    with pytest.raises(error):
        ledger.trade(trades)
    assert (ledger.cash, ledger.holdings, ledger.entries, ledger.tax_owed()) == before
    ledger.trade([sell(MAY + timedelta(1), 1, "100")])  # The date did not move


def test_dividend_is_credited_and_taxed():
    ledger = holding()
    ledger.dividend(JUN, "X", D(5))
    assert ledger.cash == 9000 + 50
    assert ledger.tax_owed() == D("10.4")  # 20.8% of 50
    ledger.dividend(JUN, "Y", D(5))  # Not held
    assert ledger.cash == 9050


def test_losses_do_not_reduce_dividend_tax():
    ledger = holding()
    ledger.dividend(JUN, "X", D(5))
    ledger.trade([sell(JUL, 10, "50")])
    assert ledger.tax_owed() == D("10.4")


def test_split_changes_shares_but_not_value():
    ledger = holding()
    ledger.split(JUN, "X", new_shares=5, old_shares=1, price=D(20))
    assert ledger.holdings == {"X": 50}
    assert ledger.value({"X": D(20)}) == 10000


def test_consolidation_pays_for_part_shares():
    ledger = holding(15)
    ledger.split(JUN, "X", new_shares=1, old_shares=10, price=D(1000))
    assert ledger.holdings == {"X": 1}
    assert ledger.cash == 8500 + 500
    assert ledger.tax_owed() == 0  # Half a share cost 500 too


def test_consolidation_can_end_a_small_holding():
    ledger = holding(5)
    ledger.split(JUN, "X", new_shares=1, old_shares=10, price=D(1000))
    assert ledger.holdings == {}
    assert ledger.cash == 10000


def test_bonus_adds_shares_and_pays_for_the_part():
    ledger = holding(5)
    ledger.bonus(JUN, "X", bonus_shares=1, held_shares=2, price=D(66))
    assert ledger.holdings == {"X": 7}
    assert ledger.cash == 9500 + 33
    assert ledger.tax_owed() == D(33) * D("0.208")


def test_rights_are_sold_for_the_value_the_price_lost():
    # One new share at 50 for each held at 100: the price should fall to 75.
    ledger = holding()
    ledger.rights(JUN, "X", last_close=D(100), factor=Fraction(3, 4))
    assert ledger.cash == 9000 + 250
    assert ledger.holdings == {"X": 10}
    assert ledger.tax_owed() == D(250) * D("0.208")
    assert ledger.value({"X": D(75)}) == 10000 - 52


def test_worthless_rights_change_nothing():
    ledger = holding()
    ledger.rights(JUN, "X", last_close=D(100), factor=Fraction(1))
    assert ledger.cash == 9000


def test_demerger_credits_the_price_drop_and_moves_the_cost():
    ledger = holding(10, "80")
    ledger.demerger(JUN, "X", last_close=D(100), price=D(60))
    assert ledger.cash == 9200 + 400
    # 40% of the cost of 800 went with it, so the gain is 80.
    assert abs(ledger.tax_owed() - D(80) * D("0.208")) < PAISA
    ledger.trade([sell(JUL, 10, "48")])  # The rest cost 480
    assert abs(ledger.tax_owed() - D(80) * D("0.208")) < PAISA


def test_demerger_without_a_drop_changes_nothing():
    ledger = holding()
    ledger.demerger(JUN, "X", last_close=D(100), price=D(101))
    assert ledger.cash == 9000


@pytest.mark.parametrize(("price", "tax"), [("0", "0"), ("150", "104")])
def test_closing_a_holding_that_stopped_trading(price: str, tax: str):
    ledger = holding()
    ledger.close(JUN, "X", D(price))
    assert ledger.holdings == {}
    assert ledger.cash == 9000 + 10 * D(price)
    assert ledger.tax_owed() == D(tax)
    assert ledger.entries[-1].quantity == 10


def test_corporate_actions_on_other_stocks_do_nothing():
    ledger = holding()
    ledger.split(JUN, "Y", new_shares=5, old_shares=1, price=D(1))
    ledger.bonus(JUN, "Y", bonus_shares=1, held_shares=1, price=D(1))
    ledger.rights(JUN, "Y", last_close=D(2), factor=Fraction(1, 2))
    ledger.demerger(JUN, "Y", last_close=D(2), price=D(1))
    ledger.close(JUN, "Y", D(1))
    assert ledger.holdings == {"X": 10}
    assert ledger.cash == 9000


def test_tax_is_owed_at_once_and_paid_after_the_year_ends():
    ledger = holding()
    ledger.trade([sell(JUN, 10, "200")])
    assert ledger.tax_owed() == 208  # 20.8% of 1000
    assert ledger.value({}) == 11000 - 208
    assert ledger.settle_tax(date(2026, 3, 31)) == 0
    assert ledger.settle_tax(APRIL) == 208
    assert ledger.cash == 11000 - 208
    assert ledger.tax_owed() == 0
    assert ledger.settle_tax(APRIL) == 0
    assert [e.kind for e in ledger.entries].count(EntryKind.TAX) == 1


@pytest.mark.parametrize("settle", [True, False])
def test_losses_carry_into_later_years(settle: bool):
    ledger = holding(50)
    ledger.trade([sell(JUN, 20, "50")])  # Lose 1000
    if settle:
        ledger.settle_tax(APRIL)
    ledger.trade([sell(date(2026, 4, 2), 10, "250")])  # Gain 1500
    assert ledger.tax_owed() == D(500) * D("0.208")


def test_tax_needs_cash():
    ledger = holding()
    ledger.trade([sell(JUN, 10, "200"), buy(JUN, 110, "100", "Y")])
    with pytest.raises(InsufficientCashError):
        ledger.settle_tax(APRIL)
    assert ledger.tax_owed() == 208
    ledger.trade([sell(JUL, 3, "100", "Y")])  # The date did not move
    assert ledger.settle_tax(APRIL) == 208


def test_withdrawals_need_cash():
    ledger = account()
    ledger.withdraw(JUN, D(4000))
    assert ledger.cash == 6000
    with pytest.raises(InsufficientCashError):
        ledger.withdraw(JUN, D(6001))


def test_entries_must_be_in_date_order():
    ledger = holding()
    ledger.dividend(JUN, "X", D(1))
    for action in (
        lambda: ledger.deposit(MAY, D(1)),
        lambda: ledger.trade([buy(MAY, 1, "1")]),
        lambda: ledger.dividend(MAY, "X", D(1)),
        lambda: ledger.settle_tax(MAY),
    ):
        with pytest.raises(ValueError, match="before the last entry"):
            action()


@pytest.mark.parametrize(
    "action",
    [
        lambda book: book.deposit(JUN, D(0)),
        lambda book: book.withdraw(JUN, D(-1)),
        lambda book: book.dividend(JUN, "X", D(-1)),
        lambda book: book.rights(JUN, "X", last_close=D(1), factor=Fraction(2)),
        lambda book: book.demerger(JUN, "X", last_close=D(0), price=D(1)),
        lambda book: book.close(JUN, "X", D(-1)),
    ],
)
def test_impossible_amounts_are_refused(action):
    ledger = holding()
    with pytest.raises(ValueError):
        action(ledger)
    assert ledger.cash == 9000


steps = st.lists(
    st.tuples(
        st.sampled_from(["buy", "sell", "dividend", "split", "bonus", "demerger"]),
        st.sampled_from(["X", "Y"]),
        st.integers(1, 40),
        st.integers(1, 200),
    ),
    max_size=25,
)


@settings(deadline=None)
@given(steps)
def test_cash_and_shares_always_add_up(steps: list):
    """Replay the entries by hand and reach the same cash and holdings."""
    ledger = account("100000", COSTS)
    held = {"X": 0, "Y": 0}
    day = MAY
    for kind, stock, number, price in steps:
        day += timedelta(20)
        money = D(price)
        try:
            if kind == "buy":
                ledger.trade([buy(day, number, str(price), stock)])
                held[stock] += number
            elif kind == "sell":
                ledger.trade([sell(day, number, str(price), stock)])
                held[stock] -= number
            elif kind == "dividend":
                ledger.dividend(day, stock, money)
            elif kind == "split":
                ledger.split(day, stock, new_shares=number, old_shares=1, price=money)
                held[stock] *= number
            elif kind == "bonus":
                ledger.bonus(
                    day, stock, bonus_shares=1, held_shares=number, price=money
                )
                held[stock] += held[stock] // number
            else:
                ledger.demerger(day, stock, last_close=money + 1, price=money)
        except ValueError:
            pass  # Too few shares or too little cash
        assert ledger.holdings == {s: n for s, n in held.items() if n}
        assert ledger.cash == sum(entry.amount for entry in ledger.entries)
        assert ledger.cash >= 0
        assert ledger.tax_owed() >= 0


def test_tax_from_two_unpaid_years_adds_up():
    ledger = holding()
    ledger.dividend(JUN, "X", D(5))
    ledger.dividend(APRIL, "X", D(10))
    assert ledger.tax_owed() == D("10.4") + D("20.8")
