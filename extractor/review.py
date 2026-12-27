"""Decide which fields a human should check before the data is posted."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal

from .schema import Document, ReviewFlag, SchemaError

DEFAULT_CONF_THRESHOLD = 0.80


def _close(a: Decimal, b: Decimal, rel: float = 0.01, abs_tol: float = 0.05) -> bool:
    return abs(a - b) <= max(Decimal(str(abs_tol)), abs(b) * Decimal(str(rel)))


def review(doc: Document,
           confidence: dict[str, float] | None = None,
           schema_errors: list[SchemaError] | None = None,
           threshold: float = DEFAULT_CONF_THRESHOLD,
           today: dt.date | None = None,
           required: tuple[str, ...] = ("total",)) -> list[ReviewFlag]:
    flags: list[ReviewFlag] = []
    today = today or dt.date.today()

    for err in schema_errors or []:
        flags.append(ReviewFlag(field=err.path, reason="schema_repair",
                                detail=f"model value dropped: {err.message}"))

    for name in required:
        if getattr(doc, name) is None:
            flags.append(ReviewFlag(field=name, reason="missing_required",
                                    detail=f"{name} not found", severity="error"))

    for path, p in sorted((confidence or {}).items()):
        if p < threshold:
            flags.append(ReviewFlag(field=path, reason="low_confidence",
                                    detail=f"model confidence {p:.2f} < {threshold:.2f}"))

    st, tax, total = doc.subtotal, doc.tax, doc.total
    if st is not None and total is not None:
        expected = st + (tax or Decimal(0))
        if not _close(expected, total) and not (tax is None and total >= st):
            # tax None and total > subtotal is normal (service charge, unlisted tax)
            flags.append(ReviewFlag(field="total", reason="totals_mismatch",
                                    detail=f"subtotal {st} + tax {tax or 0} = {expected}, total says {total}"))

    amounts = [li.amount for li in doc.line_items if li.amount is not None]
    if amounts and len(amounts) == len(doc.line_items):
        s = sum(amounts, Decimal(0))
        target_name, target = ("subtotal", st) if st is not None else ("total", total)
        if target is not None and not _close(s, target) and not (target_name == "total" and s <= target):
            flags.append(ReviewFlag(field="line_items", reason="line_items_mismatch",
                                    detail=f"line items sum to {s}, {target_name} is {target}"))

    for i, li in enumerate(doc.line_items):
        if li.quantity is not None and li.unit_price is not None and li.amount is not None:
            if not _close(li.quantity * li.unit_price, li.amount):
                flags.append(ReviewFlag(field=f"line_items[{i}].amount", reason="line_item_math",
                                        detail=f"{li.quantity} x {li.unit_price} != {li.amount}"))

    if doc.date is not None and (doc.date > today + dt.timedelta(days=1) or doc.date.year < 2000):
        flags.append(ReviewFlag(field="date", reason="implausible_date",
                                detail=f"{doc.date.isoformat()} is in the future or before 2000"))

    for name in ("subtotal", "tax", "total"):
        v = getattr(doc, name)
        if v is not None and v < 0:
            flags.append(ReviewFlag(field=name, reason="negative_amount", detail=str(v)))

    for name in ("vendor_name", "invoice_number"):
        v = getattr(doc, name)
        if v is not None and len(v.strip()) < 2:
            flags.append(ReviewFlag(field=name, reason="suspicious_text", detail=repr(v)))
    return flags
