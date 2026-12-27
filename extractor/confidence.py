"""Per-field confidence from token probabilities.

The model's probability for each generated token is mapped onto the
characters it produced; a field's confidence is the lowest probability among
the tokens that wrote its value. A single unsure digit in a total is exactly
what a reviewer should look at, so min beats mean here.
"""
from __future__ import annotations

from typing import Callable, Sequence

from .parsing import json_leaf_spans


def token_char_offsets(ids: Sequence[int], decode: Callable[[Sequence[int]], str]
                       ) -> tuple[str, list[tuple[int, int]]]:
    """Incremental detokenisation. Returns (text, [(start, end) per token]).

    Tokens that only complete a multi-byte character together (byte-level BPE)
    all receive the span of the character they finish. Cost is linear in the
    number of tokens, unlike decoding every prefix.
    """
    text = ""
    offsets: list[tuple[int, int]] = []
    pending: list[int] = []
    prefix, read = 0, 0
    for i in range(len(ids)):
        prev = decode(ids[prefix:read])
        cur = decode(ids[prefix:i + 1])
        pending.append(i)
        if len(cur) > len(prev) and not cur.endswith("\ufffd"):
            delta = cur[len(prev):]
            span = (len(text), len(text) + len(delta))
            text += delta
            offsets.extend([span] * len(pending))
            pending = []
            prefix, read = read, i + 1
    if pending:  # trailing incomplete bytes
        offsets.extend([(len(text), len(text))] * len(pending))
    return text, offsets


def field_confidence(text: str, offsets: Sequence[tuple[int, int]],
                     token_probs: Sequence[float]) -> dict[str, float]:
    spans = json_leaf_spans(text)
    out: dict[str, float] = {}
    for path, (a, b) in spans.items():
        probs = [p for (s, e), p in zip(offsets, token_probs) if s < b and e > a]
        if probs:
            out[path] = round(min(probs), 4)
    return out
