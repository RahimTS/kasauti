from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kasauti.config import Settings, load_toml
from kasauti.costs import CostConfig, Side, Trade, trade_costs
from kasauti.tax import Lot, LotBook, RealisedGain

COSTS = load_toml(Settings().config_dir / "costs.toml", CostConfig)
JAN, FEB, MAR = date(2025, 1, 1), date(2025, 2, 3), date(2025, 3, 3)


def record(
    book: LotBook, day: date, side: Side, quantity: int, price: str = "100"
) -> list[RealisedGain]:
    trade = Trade(day, "X", side, quantity, Decimal(price))
    return book.record(trade, trade_costs(trade, COSTS))


def shape(lots: list[Lot]) -> list[tuple[date, int]]:
    return [(lot.acquired, lot.quantity) for lot in lots]


def test_stt_is_not_deductible_but_other_charges_are():
    book = LotBook()
    trade = Trade(date(2026, 12, 30), "X", Side.BUY, 2, Decimal(1000))
    book.record(trade, trade_costs(trade, COSTS))
    assert book.lots("X")[0].cost == Decimal("2000.374812")
    sale = Trade(date(2026, 12, 31), "X", Side.SELL, 2, Decimal(1000))
    [gain] = book.record(sale, trade_costs(sale, COSTS))
    assert gain.proceeds == Decimal("1984.585188")


def test_sales_use_the_oldest_lots_first():
    book = LotBook()
    record(book, JAN, Side.BUY, 10, "100")
    record(book, FEB, Side.BUY, 10, "200")
    gains = record(book, MAR, Side.SELL, 15, "300")
    assert [(g.acquired, g.quantity) for g in gains] == [(JAN, 10), (FEB, 5)]
    assert shape(book.lots("X")) == [(FEB, 5)]


def test_overselling_is_refused_and_changes_nothing():
    book = LotBook()
    record(book, JAN, Side.BUY, 10)
    with pytest.raises(ValueError, match="only 10 held"):
        record(book, FEB, Side.SELL, 11)
    assert book.quantity("X") == 10


def test_events_must_be_in_date_order():
    book = LotBook()
    record(book, FEB, Side.BUY, 10)
    with pytest.raises(ValueError, match="before the last event"):
        record(book, JAN, Side.BUY, 10)


def test_split_keeps_cost_and_purchase_date():
    book = LotBook()
    record(book, JAN, Side.BUY, 10)
    cost = book.lots("X")[0].cost
    book.split("X", FEB, new_shares=5, old_shares=1)
    assert book.lots("X") == [Lot(JAN, 50, cost)]


def test_split_that_leaves_part_shares_is_refused():
    book = LotBook()
    record(book, JAN, Side.BUY, 10)
    record(book, JAN, Side.BUY, 5)
    with pytest.raises(ValueError, match="part shares"):
        book.split("X", FEB, new_shares=1, old_shares=10)
    assert book.quantity("X") == 15


def test_part_shares_are_sold_when_there_is_a_price():
    book = LotBook()
    record(book, JAN, Side.BUY, 15)
    record(book, FEB, Side.BUY, 5)
    costs = [lot.cost for lot in book.lots("X")]
    gains = book.split("X", MAR, new_shares=1, old_shares=10, price=Decimal(1100))
    # 15 become 1 and a half, and 5 become a half.
    assert [(g.acquired, g.quantity, g.proceeds) for g in gains] == [
        (JAN, 0, 550),
        (FEB, 0, 550),
    ]
    assert [g.cost for g in gains] == [costs[0] / 3, costs[1]]
    assert book.lots("X") == [Lot(JAN, 1, costs[0] - costs[0] / 3)]


def test_spin_off_moves_part_of_the_cost():
    book = LotBook()
    record(book, JAN, Side.BUY, 10)
    cost = book.lots("X")[0].cost
    [gain] = book.spin_off("X", FEB, per_share=Decimal(30), part=Fraction(1, 4))
    assert (gain.acquired, gain.proceeds, gain.cost) == (JAN, 300, cost / 4)
    assert book.lots("X") == [Lot(JAN, 10, cost - cost / 4)]


@pytest.mark.parametrize("part", [Fraction(0), Fraction(1), Fraction(-1, 2)])
def test_spin_off_needs_a_part_of_the_value(part: Fraction):
    with pytest.raises(ValueError, match="between 0 and 1"):
        LotBook().spin_off("X", FEB, per_share=Decimal(1), part=part)


@pytest.mark.parametrize("price", ["0", "120"])
def test_close_ends_every_lot(price: str):
    book = LotBook()
    record(book, JAN, Side.BUY, 10)
    record(book, FEB, Side.BUY, 5)
    gains = book.close("X", MAR, Decimal(price))
    assert [(g.acquired, g.quantity, g.proceeds) for g in gains] == [
        (JAN, 10, 10 * Decimal(price)),
        (FEB, 5, 5 * Decimal(price)),
    ]
    assert book.quantity("X") == 0


def test_bonus_shares_have_zero_cost_and_their_own_date():
    book = LotBook()
    record(book, JAN, Side.BUY, 5)
    assert book.bonus("X", FEB, bonus_shares=1, held_shares=2) == 2
    assert shape(book.lots("X")) == [(JAN, 5), (FEB, 2)]
    assert book.lots("X")[1].cost == 0


def test_split_and_bonus_on_one_day_like_vertoz():
    book = LotBook()
    record(book, JAN, Side.BUY, 1, "686.5")
    book.split("X", FEB, new_shares=10, old_shares=1)
    book.bonus("X", FEB, bonus_shares=1, held_shares=1)
    assert book.quantity("X") == 20


amounts = st.decimals("1", "5000", places=2)


@given(
    st.lists(st.tuples(st.integers(1, 500), amounts), min_size=1, max_size=6),
    amounts,
    st.data(),
)
def test_shares_and_money_are_conserved(buys, sale_price, data):
    book = LotBook()
    for quantity, price in buys:
        record(book, JAN, Side.BUY, quantity, str(price))
    bought, cost = book.quantity("X"), sum(lot.cost for lot in book.lots("X"))
    sold = data.draw(st.integers(1, bought))
    sale = Trade(FEB, "X", Side.SELL, sold, sale_price)
    costs = trade_costs(sale, COSTS)
    gains = book.record(sale, costs)

    tolerance = Decimal("1e-15")
    assert sum(g.quantity for g in gains) == sold
    assert book.quantity("X") == bought - sold
    left = sum(lot.cost for lot in book.lots("X"))
    assert abs(sum(g.cost for g in gains) + left - cost) < tolerance
    net = sale.value - costs.charges + costs.stt
    assert abs(sum(g.proceeds for g in gains) - net) < tolerance


def test_the_fair_value_is_shared_out_like_the_cost():
    book = LotBook()
    record(book, JAN, Side.BUY, 9)
    book.set_fair_values({"X": Decimal(400), "Y": Decimal(1)})
    [sold] = record(book, FEB, Side.SELL, 4, "500")
    assert sold.fair_value == 1600
    [part] = book.split("X", FEB, new_shares=1, old_shares=2, price=Decimal(1000))
    assert part.fair_value == pytest.approx(Decimal(400))  # Half a new share
    [spun] = book.spin_off("X", FEB, per_share=Decimal(1), part=Fraction(1, 4))
    assert spun.fair_value == pytest.approx(Decimal(400))
    book.bonus("X", FEB, bonus_shares=1, held_shares=1)
    record(book, FEB, Side.BUY, 1)
    ended = book.close("X", MAR, Decimal(1))
    assert ended[0].fair_value == pytest.approx(Decimal(1200))
    assert [gain.fair_value for gain in ended[1:]] == [None, None]
