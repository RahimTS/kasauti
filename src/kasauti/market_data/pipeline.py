"""Turn the raw folders into checked, adjusted prices."""

from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl

from kasauti.market_data.actions import load_actions, match_actions
from kasauti.market_data.adjust import (
    adjust_prices,
    check_actions,
    check_gaps,
    check_isin_changes,
    drop_rejected,
    value_rights,
)
from kasauti.market_data.checks import check_prices
from kasauti.market_data.history import build_history
from kasauti.market_data.indices import IndexHistory
from kasauti.market_data.models import (
    ActionKind,
    CorporateAction,
    Issue,
    MarketDataConfig,
)
from kasauti.market_data.store import build_prices, scan_prices, sha256
from kasauti.market_data.universe import EVENT_SCHEMA

# Events that leave a false return in the adjusted prices, unless adjusted for
FALSE_RETURN_KINDS = {
    ActionKind.RIGHTS,
    ActionKind.DEMERGER,
    ActionKind.SCHEME,
    ActionKind.UNKNOWN,
}


@dataclass(frozen=True, slots=True)
class MarketData:
    prices: pl.DataFrame  # Raw and adjusted, with a security_id
    actions: dict[str, list[CorporateAction]]  # By security_id, as applied
    false_returns: pl.DataFrame  # EVENT_SCHEMA: events that distort returns
    issues: list[Issue]
    data_version: str  # Save this with every backtest
    index: pl.DataFrame | None = None  # INDEX_SCHEMA: the market index, if used

    def with_index(self, index: IndexHistory) -> "MarketData":
        """Add the market index that strategies may look at."""
        version = sha256(f"{self.data_version}\n{index.data_version}".encode())
        return replace(self, index=index.levels, data_version=version)


def prepare_prices(data_dir: Path, config: MarketDataConfig) -> MarketData:
    """Build, link, adjust and check all prices.

    data_dir holds raw/bhavcopy and raw/corporate_actions.
    """
    prices_dir = data_dir / "derived" / "prices"
    actions_dir = data_dir / "raw" / "corporate_actions"
    build = build_prices(data_dir / "raw" / "bhavcopy", prices_dir, config)
    raw = scan_prices(prices_dir).collect()
    history = build_history(raw, config.history)
    prices = history.add_ids(raw)

    loaded = load_actions(actions_dir, config.shares)
    matched = match_actions(loaded.actions, history.spans)
    by_stock, rights_issues = value_rights(prices, matched.by_stock, config.actions)
    checked = check_actions(prices, by_stock, config.actions)
    false_returns = pl.DataFrame(
        [
            (security_id, action.ex_date, action.kind.value)
            for security_id, actions in by_stock.items()
            for action in actions
            if action.kind in FALSE_RETURN_KINDS and action.factor is None
        ]
        + [(name, day, "price mismatch") for name, day in checked.mismatched],
        schema=EVENT_SCHEMA,
        orient="row",
    )
    applied = drop_rejected(by_stock, checked.rejected)
    adjusted = adjust_prices(prices, applied)
    gap_issues, gaps = check_gaps(adjusted, false_returns, config.actions)
    issues = [
        *build.issues,
        *(
            issue
            for issue in check_prices(raw, config.checks)
            if issue.check != "large_move"
            or (issue.day, issue.symbol) not in checked.explained
        ),
        *history.issues,
        *loaded.issues,
        *matched.issues,
        *rights_issues,
        *checked.issues,
        *gap_issues,
        *check_isin_changes(history.spans, by_stock, config.actions),
    ]
    return MarketData(
        prices=adjusted,
        actions=applied,
        false_returns=pl.concat(
            [false_returns, gaps.with_columns(reason=pl.lit("unexplained gap"))]
        ),
        issues=issues,
        data_version=_data_version(build.data_version, actions_dir, config),
    )


def _data_version(prices: str, actions_dir: Path, config: MarketDataConfig) -> str:
    """Identify everything that affects the adjusted prices."""
    parts = [prices, config.history.model_dump_json()]
    parts.append(config.actions.model_dump_json())
    if actions_dir.exists():
        parts += [
            f"{path.name}:{sha256(path.read_bytes())}"
            for path in sorted(actions_dir.iterdir())
        ]
    return sha256("\n".join(parts).encode())
