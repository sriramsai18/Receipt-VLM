"""Run the model over a manifest and write one prediction per line.

Resumable: ids already present in --out are skipped, so a crashed or timed-out
run continues where it stopped.

  python scripts/predict.py --manifest data/test.jsonl --out results/finetuned.jsonl \
      --adapter your-hf-user/qwen25vl-7b-receipts-qlora
  python scripts/predict.py --manifest data/test.jsonl --out results/zeroshot.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from extractor.backends import MockBackend, QwenBackend, extract  # noqa: E402
from extractor.datasets import read_jsonl  # noqa: E402
from extractor.model import ModelConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter (Hub id or folder); omit for zero-shot")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--mode", default="t4-4bit")
    ap.add_argument("--prompt-keys", choices=["all", "source"], default="all",
                    help="all = production prompt (every field); source = only annotated fields")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--backend", choices=["qwen", "mock"], default="qwen",
                    help="mock = dry run of the pipeline without a model")
    args = ap.parse_args()

    cfg = ModelConfig.from_env()
    cfg.adapter, cfg.mode, cfg.max_new_tokens = args.adapter, args.mode, args.max_new_tokens
    if args.model_id:
        cfg.model_id = args.model_id
    rows = read_jsonl(args.manifest)[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return

    backend = QwenBackend(cfg) if args.backend == "qwen" else MockBackend()
    t_start = time.time()
    with out.open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            keys = r["keys"] if args.prompt_keys == "source" else None
            timed = extract(Image.open(r["image"]), backend, keys=keys)
            res = timed.result
            f.write(json.dumps({
                "id": r["id"], "source": r["source"],
                "schema_valid": res.schema_valid, "needs_review": res.needs_review,
                "data": res.data.model_dump(mode="json") if res.data else None,
                "field_confidence": res.field_confidence,
                "flags": [fl.model_dump() for fl in res.flags],
                "raw": res.raw_output, "latency_ms": timed.timings_ms["total"],
                "n_new_tokens": timed.n_new_tokens, "truncated": timed.truncated,
            }, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                rate = (time.time() - t_start) / n
                print(f"[{os.environ.get('CUDA_VISIBLE_DEVICES', '?')}] {n}/{len(todo)} "
                      f"{rate:.1f}s/doc, ~{rate * (len(todo) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
