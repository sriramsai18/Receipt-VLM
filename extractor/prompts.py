"""Prompts. The key list is part of the prompt so each training source only
asks for the fields it actually annotates (CORD has no vendor name, SROIE has
no line items). That avoids teaching the model to answer null for fields that
are printed but were never labelled. At inference we ask for every key."""
from __future__ import annotations

from .schema import ALL_KEYS

SYSTEM_PROMPT = (
    "You read receipts and invoices and return their data as one JSON object. "
    "Output JSON only, with no commentary and no code fences."
)

_KEY_HELP = {
    "vendor_name": "seller or store name as printed",
    "vendor_address": "seller address as printed, on one line",
    "invoice_number": "invoice / bill / receipt number",
    "date": "document date as YYYY-MM-DD",
    "currency": "ISO 4217 code such as INR, MYR, IDR, USD",
    "line_items": "list of {description, quantity, unit_price, amount}; amount is the line total",
    "subtotal": "amount before tax and service",
    "tax": "total tax amount",
    "total": "final amount payable",
}

SOURCE_KEYS = {
    "cord": ["line_items", "subtotal", "tax", "total"],
    "sroie": ["vendor_name", "vendor_address", "date", "total"],
}


def build_prompt(keys: list[str] | None = None) -> str:
    keys = [k for k in ALL_KEYS if k in set(keys or ALL_KEYS)]
    lines = "\n".join(f'- "{k}": {_KEY_HELP[k]}' for k in keys)
    return (
        "Extract the following fields from this document and return a JSON object "
        "with exactly these keys:\n"
        f"{lines}\n"
        "Rules: use null when a value is not printed; copy text exactly as printed; "
        "write amounts as plain numbers without currency symbols or thousands "
        "separators (Rp 45.000 -> 45000, RM 4.95 -> 4.95)."
    )


def build_messages(prompt: str) -> list[dict]:
    """Chat messages for Qwen2.5-VL. The image goes first so the text tokens
    that follow can attend to it."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]
