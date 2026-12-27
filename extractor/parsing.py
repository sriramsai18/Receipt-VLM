"""Pull one JSON object out of raw model text, and map JSON values to their
character spans (used for per-field confidence)."""
from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.M)


def find_json_bounds(text: str) -> tuple[int, int] | None:
    """Index of the first '{' and one past its matching '}' (string-aware)."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
    return None


def parse_json_object(text: str) -> tuple[dict | None, str | None]:
    """Return (object, error). Tries a few cheap repairs before giving up."""
    if not text or not text.strip():
        return None, "empty output"
    bounds = find_json_bounds(text)
    if bounds is None:
        return None, "no complete JSON object (output truncated or not JSON)"
    chunk = text[bounds[0]:bounds[1]]
    candidates = [chunk]
    repaired = re.sub(r",\s*([}\]])", r"\1", chunk)           # trailing commas
    repaired = re.sub(r"\bNone\b", "null", repaired)
    repaired = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", repaired))
    if repaired != chunk:
        candidates.append(repaired)
    err = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError as e:
            err = f"invalid JSON: {e.msg} at char {e.pos}"
            continue
        if isinstance(obj, dict):
            return obj, None
        err = "JSON is not an object"
    return None, err


class _SpanParser:
    """Minimal JSON parser that records the [start, end) span of every leaf."""

    def __init__(self, s: str, pos: int):
        self.s, self.i = s, pos
        self.spans: dict[str, tuple[int, int]] = {}

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def value(self, path: str):
        self.ws()
        c = self.s[self.i]
        if c == "{":
            self.obj(path)
        elif c == "[":
            self.arr(path)
        elif c == '"':
            _, a, b = self.string()
            # inner span (no quotes); fall back to the quotes for ""
            self.spans[path] = (a + 1, b - 1) if b - a > 2 else (a, b)
        else:
            m = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null").match(self.s, self.i)
            if not m:
                raise ValueError(f"bad token at {self.i}")
            self.spans[path] = (m.start(), m.end())
            self.i = m.end()

    def string(self) -> tuple[str, int, int]:
        a = self.i
        self.i += 1
        while self.s[self.i] != '"':
            self.i += 2 if self.s[self.i] == "\\" else 1
        self.i += 1
        return json.loads(self.s[a:self.i]), a, self.i

    def obj(self, path: str):
        self.i += 1
        self.ws()
        if self.s[self.i] == "}":
            self.i += 1
            return
        while True:
            self.ws()
            key, _, _ = self.string()
            self.ws()
            self.i += 1  # ':'
            self.value(f"{path}.{key}" if path else key)
            self.ws()
            if self.s[self.i] == ",":
                self.i += 1
                continue
            self.i += 1  # '}'
            return

    def arr(self, path: str):
        self.i += 1
        self.ws()
        if self.s[self.i] == "]":
            self.i += 1
            return
        n = 0
        while True:
            self.value(f"{path}[{n}]")
            n += 1
            self.ws()
            if self.s[self.i] == ",":
                self.i += 1
                continue
            self.i += 1  # ']'
            return


def json_leaf_spans(text: str) -> dict[str, tuple[int, int]]:
    """{"total": (s, e), "line_items[0].amount": (s, e), ...} for the first JSON
    object in text. Returns {} if the object is malformed."""
    bounds = find_json_bounds(text)
    if bounds is None:
        return {}
    p = _SpanParser(text, bounds[0])
    try:
        p.value("")
    except (ValueError, IndexError, json.JSONDecodeError):
        return {}
    return p.spans
