"""Read NSE corporate action files, and match each event to a stock."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import polars as pl

from kasauti.market_data.models import (
    ActionKind,
    CorporateAction,
    Issue,
    Severity,
    ShareRules,
)
from kasauti.market_data.parse import ParseError

COLUMNS = ["SYMBOL", "SERIES", "PURPOSE", "EX-DATE"]

_MONEY = r"(?:Face Value\s+)?(?:R[se]\.?\s*)?(\d+(?:\.\d+)?)(?:\s+(?:Per(?:\s+Share)?|Each))?"
_SPLIT = re.compile(
    r"(?:Face Valu[es] Split|Fv Splt|Consolidation|Sub[\s-]?Division)"
    r"(?:\s*\(Sub[\s-]?Division\)|\s+Of Equity Shares)?[\s:-]*(?:(?:From|Frm)\s*)?"
    rf"{_MONEY}\s+To\s+{_MONEY}",
    re.IGNORECASE,
)
_RIGHTS = re.compile(
    r"Rights?(?:\s+Issue)?[\s:-]*(\d+)\s*:\s*(\d+)(?:\s+Partly Paid)?\s*(?:@|At)\s*"
    r"(?:Par|(?:Premium|Prem|Prm)(?:\s+Of)?\s+(?:R[se]\.?\s*)?(\d+(?:\.\d+)?)"
    r"(?:\s+Per(?:\s+Equity)?\s+Share)?)",
    re.IGNORECASE,
)
# "Rs 5" or "Rs -5". Not "Rs 1,250", which would be misread as 1, or "Rs.0125",
# which NSE once wrote for 0.125.
_AMOUNT = re.compile(
    r"\bR[se]\.?\s*(?::-)?\s*-?\s*((?:0|[1-9]\d*)(?:\.\d+)?)(?![\d.,])", re.IGNORECASE
)
# "Dividend 3 Per Share" and "Special Dividend 0.50/-", with no "Rs"
_BARE_AMOUNT = re.compile(
    r"(\bdiv(?:idend)?\b\.?[\s-]*)(?=\d+(?:\.\d+)?\s*(?:/-|Per\b|\+))", re.IGNORECASE
)
# "Per Share Of Rs. 10/- Each" gives the face value, not a payment.
_FACE_VALUE = re.compile(
    r"(?<=share)\s+(?:of\s+)?R[se]\.?\s*\d+\s*(?:/-)?\s*each\b", re.IGNORECASE
)
_BONUS = re.compile(r"Bonus(?:\s+Issue)?\s*-?\s*(\d+)\s*:\s*(\d+)", re.IGNORECASE)
# NSE misspells these often, such as "Interm Dividned". They change no share
# counts, so loose patterns are safe. The first kind that fits is used.
_OTHER_KINDS = {
    ActionKind.RIGHTS: re.compile(r"Rights?\b.*", re.IGNORECASE),
    ActionKind.DEMERGER: re.compile(r"(Scheme Of )?De-?merger", re.IGNORECASE),
    ActionKind.BUYBACK: re.compile(r"Buy[\s-]?Back\b.*", re.IGNORECASE),
    ActionKind.DIVIDEND: re.compile(
        r"(?!.*(rights|merger|scheme|arrang)).*div(?!is).*", re.IGNORECASE
    ),
    ActionKind.MEETING: re.compile(
        r"AGM|.*Gen\w*\s*Me\w*|(Annual )?(Book )?Closure|(.* )?E-Voting|Change In Rd",
        re.IGNORECASE,
    ),
}
# Any text with one of these must be understood exactly, or reported.
_CHANGES_SHARE_COUNT = re.compile(
    r"spli?t|bonus|consolidat|sub.?division|face valu|\bfv\b|capital reduction",
    re.IGNORECASE,
)
# Unreadable text with one of these may also leave a false return.
_MAY_MOVE_PRICE = re.compile(
    r"scheme|arrange|merger|amalgam|\bncrps\b|debenture|preference", re.IGNORECASE
)
# Of those, texts that may also change the number of shares held
_MAY_CHANGE_SHARES = re.compile(
    r"spli?t|consolidat|sub.?division|face valu|capital reduction", re.IGNORECASE
)
# Events that move the price but are left unadjusted.
_UNADJUSTED = {
    ActionKind.DIVIDEND: Severity.INFO,
    ActionKind.RIGHTS: Severity.WARNING,
    ActionKind.DEMERGER: Severity.WARNING,
}


@dataclass(slots=True)
class ActionFile:
    actions: list[CorporateAction]
    excluded_rows: int  # Rows for bonds, trusts and other non-shares
    issues: list[Issue]


@dataclass(slots=True)
class MatchedActions:
    """Events by stock. Only these are safe to use."""

    by_stock: dict[str, list[CorporateAction]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)


def parse_purpose(text: str) -> list[tuple[ActionKind, Fraction | None]] | None:
    """Read NSE's description of an event. Return None if any part is unclear.

    The fraction is new shares over old shares, for splits and bonuses.
    """
    events = []
    for part in _parts(text):
        if match := _SPLIT.fullmatch(part):
            old_value, new_value = map(Fraction, match.groups())
            if not old_value or not new_value or old_value == new_value:
                return None
            events.append((ActionKind.SPLIT, old_value / new_value))
        elif match := _BONUS.fullmatch(part):
            added, held = map(int, match.groups())
            if not added or not held:
                return None
            events.append((ActionKind.BONUS, Fraction(added + held, held)))
        elif _CHANGES_SHARE_COUNT.search(part):
            return None
        else:
            kinds = [k for k, regex in _OTHER_KINDS.items() if regex.fullmatch(part)]
            if not kinds:
                return None
            events.append((kinds[0], None))
    return events or None


def _parts(text: str) -> list[str]:
    text = re.sub(r"\([^()]*\bRevised\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bIvidend", "Dividend", text, flags=re.IGNORECASE)
    # "Rs 10/-" is a price, but any other "/" separates two events.
    text = re.sub(r"(\d)/\s*-?\s*(?=Per\b)", r"\1/- ", text, flags=re.IGNORECASE)
    parts = re.split(
        r"/|\s&\s|\s(?:And|\+)\s+(?=Face Value|Bonus|Rights|Dividend)",
        text.replace("/-", " "),
        flags=re.IGNORECASE,
    )
    return [" ".join(part.split()) for part in parts if part.strip()]


def split_face_values(text: str) -> tuple[Fraction, Fraction]:
    """Return the face values before and after a split."""
    [match] = [m for part in _parts(text) if (m := _SPLIT.fullmatch(part))]
    old_value, new_value = map(Fraction, match.groups())
    return old_value, new_value


def rights_terms(text: str) -> tuple[int, int, Fraction] | None:
    """Return the new shares, shares held and premium, or None if unclear."""
    matches = [_RIGHTS.fullmatch(p) for p in _parts(text) if "right" in p.lower()]
    if len(matches) != 1 or matches[0] is None:
        return None
    new, held, premium = matches[0].groups()
    if not int(new) or not int(held):
        return None
    return int(new), int(held), Fraction(premium or 0)  # None at par


def dividend_amount(text: str) -> Decimal | None:
    """Return the total dividend per share, or None if any amount is unclear."""
    total = Decimal(0)
    text = _BARE_AMOUNT.sub(r"\1 Rs ", _FACE_VALUE.sub("", text))
    for part in _parts(text):
        named = len(re.findall(r"div(?!is)", part, re.IGNORECASE))
        amounts = _AMOUNT.findall(part) if named else []
        # "Final Rs 3 + Special Rs 2" names the dividend once for two amounts.
        if named == 1 and len(amounts) == part.count("+") + 1:
            named = len(amounts)
        if len(amounts) != named or not all(Decimal(amount) for amount in amounts):
            return None
        total += sum(map(Decimal, amounts))
    return total or None


def parse_actions(content: bytes, name: str, rules: ShareRules) -> ActionFile:
    """Parse one CSV from NSE's corporate actions page."""
    try:
        frame = pl.read_csv(content, infer_schema=False)
    except pl.exceptions.PolarsError as error:
        raise ParseError(f"{name}: not a readable CSV ({error})") from error
    frame = frame.rename({column: column.strip() for column in frame.columns})
    if missing := set(COLUMNS) - set(frame.columns):
        raise ParseError(f"{name}: missing columns {sorted(missing)}")

    if "FACE VALUE" not in frame.columns:
        frame = frame.with_columns(pl.lit("").alias("FACE VALUE"))

    result = ActionFile([], 0, [])
    for symbol, series, purpose, ex_text, face_text in frame.select(
        pl.col([*COLUMNS, "FACE VALUE"]).str.strip_chars().fill_null("")
    ).iter_rows():
        if series not in rules.series:
            result.excluded_rows += 1
            continue
        ex_date = _parse_date(ex_text)
        events = parse_purpose(purpose)
        if not symbol or ex_date is None or events is None:
            serious = (
                ex_date is None
                or _CHANGES_SHARE_COUNT.search(purpose)
                or _MAY_MOVE_PRICE.search(purpose)
            )
            result.issues.append(
                Issue(
                    severity=Severity.ERROR if serious else Severity.WARNING,
                    check="unparsed_action",
                    detail=f"cannot read {purpose!r} with ex-date {ex_text!r}",
                    day=ex_date,
                    symbol=symbol,
                    source_file=name,
                )
            )
            if not (serious and symbol and ex_date):
                continue
            # Keep a trace, so that the stock can be left out of the universe.
            scheme = _MAY_MOVE_PRICE.search(purpose)
            if scheme and not _MAY_CHANGE_SHARES.search(purpose):
                events = [(ActionKind.SCHEME, None)]
            else:
                events = [(ActionKind.UNKNOWN, None)]
        for kind, ratio in events:
            result.actions.append(
                CorporateAction(
                    symbol=symbol,
                    ex_date=ex_date,
                    kind=kind,
                    text=purpose,
                    new_shares=ratio.numerator if ratio else None,
                    old_shares=ratio.denominator if ratio else None,
                    face_value=_parse_face_value(face_text),
                )
            )
    return result


def load_actions(folder: Path, rules: ShareRules) -> ActionFile:
    """Parse every CSV in the corporate actions folder."""
    total = ActionFile([], 0, [])
    for path in sorted(folder.iterdir()) if folder.exists() else []:
        try:
            if path.suffix.lower() != ".csv":
                raise ParseError(f"{path.name}: not a CSV file")
            parsed = parse_actions(path.read_bytes(), path.name, rules)
        except ParseError as error:
            total.issues.append(
                Issue(
                    severity=Severity.ERROR,
                    check="unusable_file",
                    detail=str(error),
                    source_file=path.name,
                )
            )
            continue
        total.actions += parsed.actions
        total.excluded_rows += parsed.excluded_rows
        total.issues += parsed.issues
    return total


def match_actions(
    actions: list[CorporateAction], spans: pl.DataFrame
) -> MatchedActions:
    """Match events to stocks.

    NSE lists a past event under the company's later symbol, so any symbol a
    stock has ever had will match, if the stock was trading around the ex-date.
    """
    result = MatchedActions()
    if spans.is_empty():
        return result
    life = spans.group_by("security_id").agg(
        pl.col("first_date").min(), pl.col("last_date").max()
    )
    lifetimes = {name: (first, last) for name, first, last in life.iter_rows()}
    by_symbol: defaultdict[str, set[str]] = defaultdict(set)
    for security_id, symbol in spans.select("security_id", "symbol").iter_rows():
        by_symbol[symbol].add(security_id)
    data_start = min(first for first, _ in lifetimes.values())
    data_end = max(last for _, last in lifetimes.values())

    matched: defaultdict[str, list[CorporateAction]] = defaultdict(list)
    seen = set()
    for action in sorted(actions, key=lambda a: (a.ex_date, a.symbol, a.text, a.kind)):
        if not data_start <= action.ex_date <= data_end:
            continue  # Nothing to adjust, or not yet in effect
        known = by_symbol.get(action.symbol, set())
        trading = [
            security_id
            for security_id in known
            if lifetimes[security_id][0] <= action.ex_date <= lifetimes[security_id][1]
        ]
        if len(trading) != 1:
            if issue := _unmatched(action, len(known), len(trading)):
                result.issues.append(issue)
            continue
        [security_id] = trading
        # Files can overlap, and list one event under an old and a new symbol.
        ratio = (action.new_shares, action.old_shares)
        key = (security_id, action.ex_date, action.kind, ratio, action.text)
        if key in seen:
            continue
        seen.add(key)
        matched[security_id].append(action)
        if action.kind is ActionKind.DIVIDEND and dividend_amount(action.text) is None:
            result.issues.append(
                _issue(Severity.WARNING, "unclear_dividend", action.text, action)
            )
        severity = _UNADJUSTED.get(action.kind)
        if severity and action.kind is not ActionKind.RIGHTS:  # Valued later
            result.issues.append(
                _issue(severity, f"unadjusted_{action.kind}", action.text, action)
            )
    result.by_stock = dict(matched)
    return result


def _unmatched(action: CorporateAction, known: int, trading: int) -> Issue | None:
    if action.factor is None and action.kind not in _UNADJUSTED:
        return None  # Meetings and buybacks do not matter for prices
    if trading > 1:
        reason = "more than one stock used this symbol"
    elif known:
        reason = "the stock with this symbol was not trading then"
    else:
        reason = "no stock has this symbol"
    severity = Severity.WARNING if action.factor is None else Severity.ERROR
    return _issue(severity, "unmatched_action", f"{action.text}: {reason}", action)


def _issue(
    severity: Severity, check: str, detail: str, action: CorporateAction
) -> Issue:
    return Issue(
        severity=severity,
        check=check,
        detail=detail,
        day=action.ex_date,
        symbol=action.symbol,
    )


def _parse_face_value(text: str) -> Decimal | None:
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() and value > 0 else None


def _parse_date(text: str) -> date | None:
    try:
        return datetime.strptime(text, "%d-%b-%Y").date()
    except ValueError:
        return None
