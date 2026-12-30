# Kasauti

**Can a simple stock-picking strategy beat an index fund in India, after costs and tax?**
I built this to find out before risking real money. For the strategy I tested, the answer was no.

*Kasauti* is Hindi for touchstone, the stone used to test whether gold is real.

![₹1 lakh invested in January 2018 grew to ₹3.08 lakh in the Momentum 30 fund, ₹2.47 lakh in the Nifty 500 fund and ₹1.51 lakh in the strategy by December 2024](docs/result.svg)

## The result

₹1 lakh (₹100,000) over 2018–2024, after costs and tax:

| | Return per year | Worst fall |
|---|---|---|
| Nifty200 Momentum 30 index fund | 16.8% | 34.0% |
| Nifty 500 index fund | 13.6% | 38.2% |
| **This strategy** | **6.1%** | **51.7%** |

The strategy failed all six pass rules, so it was never traded. The project cannot place orders.

## The idea

Momentum: stocks that have risen steadily over the past 6 to 12 months tend to keep rising.
The strategy ranks the 200 most traded NSE stocks this way and holds the top 5, 10 or 15.

## How I kept the test honest

- **Rules came first.** I fixed what counts as a pass before seeing the results it would judge.
- **No looking ahead.** A decision uses only what was known at that day's close, and trades the next day at the earliest.
- **Dead companies are included.** Testing only the companies that survived makes a strategy look better than it was.
- **Settings were chosen on earlier years** and tested on later ones.
- **Real-world friction is counted:** charges, price slippage, tax, whole shares, splits, bonuses and rights issues.
- **Every variation counts.** I tried about 84, including the failures.
- **2025 and 2026 are still locked away.** Only a strategy that passed could be tested on them, and none did.

## Two attempts

1. **First attempt: 14.8% a year.** It beat the Nifty 500 fund but not the Momentum 30 fund. My rule of halving
   the investment after a 15% fall kept it partly in cash for long periods.
2. **Second attempt: 6.1% a year.** I tested three replacements for that rule, having agreed beforehand that
   this was the last try. It did worse, so I stopped.

## What I learned

- **Costs and tax take a lot.** One version made 34.5% a year before them and 25.5% after, over 2013–2024.
- **Loss limits can cost more than they save.** They cut that same version from 25.5% to 14.2% a year.
- **Small accounts suffer most.** With ₹10,000 the final strategy lost about 5% a year, partly because fixed
  charges weigh more.
- **A good backtest is easy to find.** Three of 54 variations beat the Momentum 30 fund over 2013–2024, all with
  falls above my 35% limit.

## Limits

- This is a simulation. Slippage (0.1% a trade), the tax rate on dividends, the funds' yearly
  costs and some older charges are assumptions.
- Today's tax rules are applied to every year.
- The Momentum 30 index was launched in August 2020. Its earlier returns were worked out afterwards by NSE, so they
  may flatter it.
- The results cover one strategy and one period. They do not show that momentum never works.

## Running it

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

The tests run without the full market data. To repeat the backtests, you need NSE's files, which are not included:

| Data | How to get it |
|---|---|
| Daily prices | `uv run kasauti download --from 2012-01-01` |
| Corporate actions | Save the CSV files from NSE's website in `data/raw/corporate_actions/` |
| Index levels with dividends | Save the "Historical TR" CSV files from NSE's index website in `data/raw/indices/` |

```bash
uv run kasauti walk-forward   # Repeat the full test. Each worker needs up to 3.5 GB of memory
uv run kasauti runs           # List every saved backtest
```

## How it is built

Python, with Polars and Parquet for the data and Pydantic for settings. Rates, limits and settings are in `config/`.

I built this with an AI coding assistant. I made the decisions on goals, risk limits and when to stop.

*This is a personal research project, not investment advice.*
