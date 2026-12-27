"""Inference backends and the one-call `extract()` used by the API and demo."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

from PIL import Image

from .datasets import prepare_image
from .model import Generation, ModelConfig
from .pipeline import postprocess
from .prompts import build_prompt
from .review import DEFAULT_CONF_THRESHOLD
from .schema import ExtractionResult

MOCK_OUTPUT = {
    "vendor_name": "SAMPLE STORE SDN BHD",
    "vendor_address": "12 JALAN CONTOH, 50450 KUALA LUMPUR",
    "invoice_number": "INV-0042",
    "date": "2018-03-23",
    "currency": "MYR",
    "line_items": [
        {"description": "NOTEBOOK A5", "quantity": 2, "unit_price": 4.5, "amount": 9.0},
        {"description": "BALL PEN", "quantity": 3, "unit_price": 1.2, "amount": 3.6},
    ],
    "subtotal": 12.6,
    "tax": 0.76,
    "total": 13.36,
}


class MockBackend:
    """No model: returns a fixed answer one character per "token". Used by the
    tests, CI and the CPU Docker image so the service can be exercised anywhere."""
    name = "mock"

    def __init__(self, output: dict | None = None, prob: float = 0.97):
        self.output, self.prob = output or MOCK_OUTPUT, prob

    def generate(self, image: Image.Image, prompt: str) -> Generation:
        text = json.dumps(self.output)
        return Generation(text=text, token_probs=[self.prob] * len(text),
                          offsets=[(i, i + 1) for i in range(len(text))],
                          n_new_tokens=len(text))


class QwenBackend:
    name = "qwen"

    def __init__(self, cfg: ModelConfig | None = None):
        from .model import load_model, load_processor
        self.cfg = cfg or ModelConfig.from_env()
        self.processor = load_processor(self.cfg)
        self.model = load_model(self.cfg)
        self._lock = threading.Lock()  # one generation at a time per GPU

    def generate(self, image: Image.Image, prompt: str) -> Generation:
        from .model import generate
        with self._lock:
            return generate(self.model, self.processor, image, prompt,
                            max_new_tokens=self.cfg.max_new_tokens)


def make_backend(name: str | None = None):
    name = name or os.environ.get("EXTRACTOR_BACKEND", "qwen")
    if name == "mock":
        return MockBackend()
    if name == "qwen":
        return QwenBackend()
    raise ValueError(f"unknown backend {name!r}")


@dataclass
class Timed:
    result: ExtractionResult
    timings_ms: dict = field(default_factory=dict)
    n_new_tokens: int = 0
    truncated: bool = False


def extract(image: Image.Image, backend, keys: list[str] | None = None,
            threshold: float = DEFAULT_CONF_THRESHOLD, keep_raw: bool = True) -> Timed:
    t0 = time.perf_counter()
    img = prepare_image(image)
    t1 = time.perf_counter()
    gen = backend.generate(img, build_prompt(keys))
    t2 = time.perf_counter()
    res = postprocess(gen.text, gen.token_probs, gen.offsets, threshold=threshold,
                      numeric_error=gen.numeric_error, keep_raw=keep_raw)
    t3 = time.perf_counter()
    return Timed(result=res, n_new_tokens=gen.n_new_tokens, truncated=gen.truncated,
                 timings_ms={"preprocess": round((t1 - t0) * 1000, 1),
                             "inference": round((t2 - t1) * 1000, 1),
                             "postprocess": round((t3 - t2) * 1000, 1),
                             "total": round((t3 - t0) * 1000, 1)})
