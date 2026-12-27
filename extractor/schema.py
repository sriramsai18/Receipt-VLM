"""Output schema for receipts and invoices, plus strict/lenient validation."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import (BaseModel, ConfigDict, Field, PlainSerializer,
                      ValidationError, field_validator)

from .normalize import (decimal_to_json, parse_amount, parse_currency,
                        parse_date)

Money = Annotated[Decimal, PlainSerializer(decimal_to_json, when_used="json")]

SCALAR_FIELDS = [
    "vendor_name", "vendor_address", "invoice_number", "date",
    "currency", "subtotal", "tax", "total",
]
TEXT_FIELDS = {"vendor_name", "vendor_address", "invoice_number"}
AMOUNT_FIELDS = {"subtotal", "tax", "total"}
LINE_ITEM_FIELDS = ["description", "quantity", "unit_price", "amount"]
ALL_KEYS = SCALAR_FIELDS[:4] + ["currency", "line_items", "subtotal", "tax", "total"]


def _amount(v: Any):
    if v is None or v == "":
        return None
    d = parse_amount(v)
    if d is None:
        raise ValueError(f"not a number: {v!r}")
    return d


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    quantity: Money | None = None
    unit_price: Money | None = None
    amount: Money | None = None

    @field_validator("quantity", "unit_price", "amount", mode="before")
    @classmethod
    def _money(cls, v):
        return _amount(v)

    @field_validator("description", mode="before")
    @classmethod
    def _desc(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            v = str(v)
        if not isinstance(v, str):
            raise ValueError("expected text")
        return " ".join(v.split()) or None


class Document(BaseModel):
    """One receipt or invoice. Every field is optional because documents vary;
    the review step decides which missing values matter."""
    model_config = ConfigDict(extra="forbid")

    vendor_name: str | None = Field(None, description="Seller / store / company name")
    vendor_address: str | None = None
    invoice_number: str | None = Field(None, description="Invoice or receipt number")
    date: dt.date | None = Field(None, description="Document date, ISO 8601")
    currency: str | None = Field(None, description="ISO 4217 code, e.g. INR, MYR, IDR")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Money | None = None
    tax: Money | None = None
    total: Money | None = None

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def _money(cls, v):
        return _amount(v)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v):
        if v is None or v == "":
            return None
        d = parse_date(v)
        if d is None:
            raise ValueError(f"not a date: {v!r}")
        return d

    @field_validator("currency", mode="before")
    @classmethod
    def _currency(cls, v):
        if v is None or v == "":
            return None
        c = parse_currency(v)
        if c is None:
            raise ValueError(f"unknown currency: {v!r}")
        return c

    @field_validator("vendor_name", "vendor_address", "invoice_number", mode="before")
    @classmethod
    def _text(cls, v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            v = str(v)
        if not isinstance(v, str):
            raise ValueError("expected text")
        v = " ".join(v.split())
        return v or None

    @field_validator("line_items", mode="before")
    @classmethod
    def _items(cls, v):
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        return v


class SchemaError(BaseModel):
    path: str
    message: str


def _loc_to_path(loc: tuple) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += ("." if out else "") + str(part)
    return out


def validate_document(obj: Any) -> tuple[bool, Document, list[SchemaError]]:
    """Validate model output.

    Returns (strict_ok, document, errors). strict_ok is True only when the raw
    object validates as-is (this is the "schema-valid" metric). When it does
    not, a lenient pass drops unknown keys and nulls unparseable values so the
    caller still gets a usable Document, with every repair listed in errors.
    """
    if not isinstance(obj, dict):
        return False, Document(), [SchemaError(path="$", message="top level is not an object")]
    try:
        return True, Document.model_validate(obj), []
    except ValidationError as exc:
        errors = [SchemaError(path=_loc_to_path(e["loc"]) or "$", message=e["msg"])
                  for e in exc.errors()]

    clean: dict[str, Any] = {}
    for key, val in obj.items():
        if key not in Document.model_fields:
            continue
        if key == "line_items":
            items = val if isinstance(val, list) else ([val] if isinstance(val, dict) else [])
            kept = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                row = {}
                for k, v in it.items():
                    if k not in LineItem.model_fields:
                        continue
                    try:
                        LineItem.model_validate({k: v})
                        row[k] = v
                    except ValidationError:
                        row[k] = None
                kept.append(row)
            clean[key] = kept
            continue
        try:
            Document.model_validate({key: val})
            clean[key] = val
        except ValidationError:
            clean[key] = None
    return False, Document.model_validate(clean), errors


Severity = Literal["warn", "error"]
FlagReason = Literal[
    "unparseable_json", "schema_repair", "missing_required", "low_confidence",
    "totals_mismatch", "line_items_mismatch", "line_item_math", "implausible_date",
    "negative_amount", "suspicious_text", "model_numeric_error",
]


class ReviewFlag(BaseModel):
    field: str
    reason: FlagReason
    detail: str = ""
    severity: Severity = "warn"


class ExtractionResult(BaseModel):
    schema_valid: bool
    needs_review: bool
    data: Document | None
    flags: list[ReviewFlag] = Field(default_factory=list)
    field_confidence: dict[str, float] = Field(default_factory=dict)
    raw_output: str | None = None
