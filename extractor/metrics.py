"""Field-level precision / recall / F1.

Per document and per annotated field:
  gold value, prediction matches      -> TP
  gold value, prediction wrong        -> FP + FN
  gold value, prediction null         -> FN
  gold null,  prediction non-null     -> FP
Fields a source does not annotate (e.g. vendor_name on CORD) are skipped.
Line items are paired greedily by description similarity + amount, then each
sub-field is scored the same way; unpaired items count as FN / FP.
Text fields are scored two ways: exact (after upper-casing and whitespace
clean-up) and fuzzy (normalised edit similarity >= 0.8, ANLS-style).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from .normalize import (norm_text, parse_amount, parse_currency, parse_date,
                        text_similarity)
from .schema import AMOUNT_FIELDS, LINE_ITEM_FIELDS, SCALAR_FIELDS, TEXT_FIELDS, Document

FUZZY_THRESHOLD = 0.8


def _norm(field: str, v: Any):
    if v is None:
        return None
    if field in AMOUNT_FIELDS or field in ("quantity", "unit_price", "amount"):
        return parse_amount(v)
    if field == "date":
        return parse_date(v)
    if field == "currency":
        return parse_currency(v)
    return norm_text(v)


def _equal(field: str, g, p, fuzzy: bool) -> bool:
    if field in TEXT_FIELDS or field == "description":
        return (text_similarity(g, p) >= FUZZY_THRESHOLD) if fuzzy else g == p
    return g == p


class Counts:
    def __init__(self):
        self.c: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    def add(self, field: str, g, p, fuzzy: bool):
        tp_fp_fn = self.c[field]
        if g is None and p is None:
            return
        if g is None:
            tp_fp_fn[1] += 1
        elif p is None:
            tp_fp_fn[2] += 1
        elif _equal(field, g, p, fuzzy):
            tp_fp_fn[0] += 1
        else:
            tp_fp_fn[1] += 1
            tp_fp_fn[2] += 1

    def merge(self, other: "Counts"):
        for k, v in other.c.items():
            for i in range(3):
                self.c[k][i] += v[i]

    def report(self) -> dict:
        def prf(tp, fp, fn):
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f = 2 * p * r / (p + r) if p + r else 0.0
            return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                    "tp": tp, "fp": fp, "fn": fn}
        per_field = {k: prf(*v) for k, v in sorted(self.c.items())}
        tot = [sum(v[i] for v in self.c.values()) for i in range(3)]
        micro = prf(*tot)
        macro = (sum(x["f1"] for x in per_field.values()) / len(per_field)) if per_field else 0.0
        return {"micro": micro, "macro_f1": round(macro, 4), "fields": per_field}


def _doc_dict(pred: Document | dict | None) -> dict:
    if pred is None:
        return {}
    if isinstance(pred, Document):
        return pred.model_dump(mode="json")
    return pred


def _pair_items(gold: list[dict], pred: list[dict]) -> list[tuple[int, int]]:
    cands = []
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            s = text_similarity(g.get("description"), p.get("description"))
            ga, pa = _norm("amount", g.get("amount")), _norm("amount", p.get("amount"))
            if ga is not None and ga == pa:
                s += 1.0
            if s >= 0.5:
                cands.append((s, i, j))
    used_g, used_p, pairs = set(), set(), []
    for s, i, j in sorted(cands, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            pairs.append((i, j))
    return pairs


def score_document(gold: dict, keys: Iterable[str], pred: Document | dict | None,
                   fuzzy: bool = False) -> Counts:
    counts = Counts()
    pd = _doc_dict(pred)
    keys = set(keys)
    for f in SCALAR_FIELDS:
        if f in keys:
            counts.add(f, _norm(f, gold.get(f)), _norm(f, pd.get(f)), fuzzy)
    if "line_items" in keys:
        g_items = gold.get("line_items") or []
        p_items = pd.get("line_items") or []
        pairs = _pair_items(g_items, p_items)
        pg = {i for i, _ in pairs}
        pp = {j for _, j in pairs}
        for i, j in pairs:
            for sub in LINE_ITEM_FIELDS:
                g = _norm(sub, g_items[i].get(sub))
                if g is None and sub != "description" and sub != "amount":
                    continue  # quantity / unit_price often unlabelled: don't punish extras
                counts.add(f"line_items.{sub}", g, _norm(sub, p_items[j].get(sub)), fuzzy)
        for i, g in enumerate(g_items):
            if i not in pg:
                for sub in LINE_ITEM_FIELDS:
                    if g.get(sub) is not None:
                        counts.add(f"line_items.{sub}", _norm(sub, g[sub]), None, fuzzy)
        for j, p in enumerate(p_items):
            if j not in pp:
                for sub in ("description", "amount"):
                    if p.get(sub) is not None:
                        counts.add(f"line_items.{sub}", None, _norm(sub, p[sub]), fuzzy)
    return counts


def evaluate(records: Iterable[dict], fuzzy: bool = False) -> dict:
    """records: [{"source", "gold", "keys", "pred" (Document | dict | None)}].
    Returns overall and per-source reports."""
    overall, by_source = Counts(), defaultdict(Counts)
    for r in records:
        c = score_document(r["gold"], r["keys"], r.get("pred"), fuzzy=fuzzy)
        overall.merge(c)
        by_source[r["source"]].merge(c)
    return {"overall": overall.report(),
            "by_source": {k: v.report() for k, v in sorted(by_source.items())}}


def field_correctness(gold: dict, keys: Iterable[str], pred: Document | dict | None,
                      fuzzy: bool = True) -> dict[str, bool]:
    """For calibrating the review threshold: was each predicted scalar right?"""
    pd = _doc_dict(pred)
    out = {}
    for f in SCALAR_FIELDS:
        if f in set(keys) and pd.get(f) is not None:
            out[f] = _equal(f, _norm(f, gold.get(f)), _norm(f, pd.get(f)), fuzzy) \
                if gold.get(f) is not None else False
    return out


def review_calibration(rows: Iterable[tuple[float, bool]],
                       thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    """rows: (confidence, correct). For each threshold, the share of fields
    flagged and the share of wrong fields that the flags catch."""
    rows = list(rows)
    n = len(rows)
    wrong = sum(1 for _, ok in rows if not ok)
    out = []
    for t in thresholds:
        flagged = [(c, ok) for c, ok in rows if c < t]
        caught = sum(1 for _, ok in flagged if not ok)
        out.append({"threshold": t,
                    "flag_rate": round(len(flagged) / n, 4) if n else 0.0,
                    "error_recall": round(caught / wrong, 4) if wrong else 1.0,
                    "flag_precision": round(caught / len(flagged), 4) if flagged else 0.0})
    return out


__all__ = ["evaluate", "score_document", "field_correctness", "review_calibration", "Counts"]
