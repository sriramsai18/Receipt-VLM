"""Value normalisation shared by training targets, validation and scoring.

The same functions are used for gold labels and model predictions, so a
receipt that prints "Rp 45.000" and a model that answers 45000 compare equal.
"""
from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

from dateutil import parser as _dparser

_MONTH_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b", re.I
)
_CURRENCY_ALIASES = {
    "RM": "MYR", "MYR": "MYR",
    "RP": "IDR", "IDR": "IDR",
    "₹": "INR", "RS": "INR", "RS.": "INR", "INR": "INR",
    "$": "USD", "US$": "USD", "USD": "USD",
    "€": "EUR", "EUR": "EUR",
    "£": "GBP", "GBP": "GBP",
    "S$": "SGD", "SGD": "SGD",
}


def parse_amount(value) -> Decimal | None:
    """Parse a printed money/quantity value into a Decimal.

    Handles currency prefixes, thousands separators in either convention
    ("1,234.56", "1.234,56", "45.000", "45,000"), trailing/leading minus and
    accounting parentheses. Returns None when no number is present.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, Decimal)):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    s = str(value).strip()
    if not s:
        return None
    negative = (
        s.startswith("-") or s.endswith("-")
        or (s.startswith("(") and s.endswith(")"))
        or bool(re.match(r"^[^\d]*-\s*\d", s))
    )
    # "45 000" / "45'000" -> "45000" (space or apostrophe used as thousands sep)
    s = re.sub(r"(?<=\d)[\s\u00a0'](?=\d{3}(?:\D|$))", "", s)
    m = re.search(r"[.,]?\d[\d.,]*", s)
    if not m:
        return None
    num = m.group(0).rstrip(".,")
    if num[0] in ".,":
        num = "0" + num
    if "." in num and "," in num:
        dec = "." if num.rfind(".") > num.rfind(",") else ","
        thou = "," if dec == "." else "."
        num = num.replace(thou, "").replace(dec, ".")
    elif "," in num or "." in num:
        sep = "," if "," in num else "."
        parts = num.split(sep)
        if len(parts) > 2:
            num = "".join(parts)  # 1.234.567 -> thousands separators
        elif len(parts[1]) == 3 and parts[0] not in ("0", ""):
            num = "".join(parts)  # 45.000 / 45,000 -> 45000
        else:
            num = f"{parts[0] or '0'}.{parts[1]}"
    try:
        d = Decimal(num)
    except InvalidOperation:
        return None
    return -d if negative else d


def parse_date(value) -> dt.date | None:
    """Parse a printed date. Day-first is assumed for ambiguous numeric dates
    (Malaysia, Indonesia, India, UK); an impossible month (>12) is swapped."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    s = str(value).strip()
    if not s:
        return None
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = (int(g) for g in m.groups())
        return _safe_date(y, mo, d)
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?!\d)", s)
    if m:
        d, mo, y = (int(g) for g in m.groups())
        if y < 100:
            y += 2000
        if mo > 12 and d <= 12:
            d, mo = mo, d
        return _safe_date(y, mo, d)
    if _MONTH_RE.search(s):
        try:
            return _dparser.parse(s, dayfirst=True, fuzzy=True,
                                  default=dt.datetime(1900, 1, 1)).date()
        except (ValueError, OverflowError):
            return None
    return None


def _safe_date(y: int, mo: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, mo, d)
    except ValueError:
        return None


def parse_currency(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip().upper()
    if not s:
        return None
    if re.fullmatch(r"[A-Z]{3}", s):
        return s
    return _CURRENCY_ALIASES.get(s)


def norm_text(value) -> str | None:
    """Canonical text for comparison: upper-case, single spaces, no edge punctuation."""
    if value is None:
        return None
    s = re.sub(r"\s+", " ", str(value).upper()).strip(" .,:;-")
    return s or None


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_similarity(a: str | None, b: str | None) -> float:
    """1 - normalised edit distance on canonical text (ANLS-style)."""
    a, b = norm_text(a), norm_text(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def decimal_to_json(d: Decimal | None):
    """Decimal -> int/float for JSON targets and API responses."""
    if d is None:
        return None
    if d == d.to_integral_value():
        return int(d)
    return float(round(d, 4))
