"""Raw model text (+ optional token probabilities) -> validated, reviewed result.
Pure Python, so the API, the demo and the evaluation all share it and it can
be unit-tested without a GPU."""
from __future__ import annotations

from typing import Sequence

from .confidence import field_confidence
from .parsing import parse_json_object
from .review import DEFAULT_CONF_THRESHOLD, review
from .schema import ExtractionResult, ReviewFlag, validate_document


def postprocess(raw_text: str,
                token_probs: Sequence[float] | None = None,
                token_offsets: Sequence[tuple[int, int]] | None = None,
                threshold: float = DEFAULT_CONF_THRESHOLD,
                numeric_error: bool = False,
                keep_raw: bool = True) -> ExtractionResult:
    obj, err = parse_json_object(raw_text)
    if obj is None:
        flags = [ReviewFlag(field="$", reason="unparseable_json", detail=err or "", severity="error")]
        if numeric_error:
            flags.append(ReviewFlag(field="$", reason="model_numeric_error",
                                    detail="NaN/inf logits during generation (fp16 overflow)",
                                    severity="error"))
        return ExtractionResult(schema_valid=False, needs_review=True, data=None,
                                flags=flags, raw_output=raw_text if keep_raw else None)

    strict_ok, doc, errors = validate_document(obj)
    conf = {}
    if token_probs is not None and token_offsets is not None:
        conf = field_confidence(raw_text, token_offsets, token_probs)
    flags = review(doc, conf, errors, threshold=threshold)
    if numeric_error:
        flags.append(ReviewFlag(field="$", reason="model_numeric_error",
                                detail="NaN/inf logits during generation (fp16 overflow)",
                                severity="error"))
    return ExtractionResult(schema_valid=strict_ok, needs_review=bool(flags), data=doc,
                            flags=flags, field_confidence=conf,
                            raw_output=raw_text if keep_raw else None)
