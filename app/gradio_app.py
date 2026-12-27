"""Gradio demo: upload a receipt or invoice, get JSON and the fields to check.

Locally (mock, no GPU):   EXTRACTOR_BACKEND=mock python app/gradio_app.py
Locally (real model):     EXTRACTOR_ADAPTER=<hf-user>/<adapter> python app/gradio_app.py
Hugging Face ZeroGPU Space: scripts/build_space.sh assembles the Space folder; the
model loads in bf16 at start-up and each request borrows a GPU via @spaces.GPU.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT if (ROOT / "extractor").exists() else ROOT.parent))

import gradio as gr  # noqa: E402

from extractor.backends import extract, make_backend  # noqa: E402

try:  # present on Hugging Face Spaces
    import spaces
    gpu = spaces.GPU(duration=int(os.environ.get("GPU_DURATION", 90)))
except ImportError:
    def gpu(fn):
        return fn

backend = make_backend()  # on ZeroGPU this must happen at import time


@gpu
def run(image):
    if image is None:
        return "Upload an image first.", None, [], ""
    timed = extract(image, backend)
    res = timed.result
    conf = res.field_confidence
    rows = [[f.field, f.reason, f.detail, f"{conf[f.field]:.2f}" if f.field in conf else ""]
            for f in res.flags]
    verdict = "schema-valid" if res.schema_valid else "repaired / invalid output"
    review = f"{len(res.flags)} item(s) to check" if res.flags else "nothing to check"
    status = f"**{verdict}** · {review} · {timed.timings_ms['total'] / 1000:.1f} s · {timed.n_new_tokens} tokens"
    data = res.data.model_dump(mode="json") if res.data else None
    return status, data, rows, res.raw_output or ""


examples = sorted(str(p) for p in (ROOT / "examples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) \
    if (ROOT / "examples").exists() else []

with gr.Blocks(title="Receipt & invoice to JSON") as demo:
    gr.Markdown(
        "# Receipt & invoice → JSON\n"
        "Qwen2.5-VL-7B fine-tuned with QLoRA on CORD v2 + SROIE. Output is validated against a "
        "Pydantic schema; fields with low model confidence or failing arithmetic checks are listed for review.")
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Receipt or invoice", sources=["upload", "clipboard"])
            button = gr.Button("Extract", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=image)
        with gr.Column(scale=1):
            status = gr.Markdown()
            data = gr.JSON(label="Extracted data")
            flags = gr.Dataframe(headers=["field", "reason", "detail", "confidence"],
                                 label="Check these fields", wrap=True)
            with gr.Accordion("Raw model output", open=False):
                raw = gr.Code(language="json")
    button.click(run, inputs=image, outputs=[status, data, flags, raw])

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
