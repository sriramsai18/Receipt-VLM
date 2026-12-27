"""Score prediction files against a manifest.

  python scripts/score.py --manifest data/test.jsonl \
      --run zero-shot=results/zeroshot.jsonl --run qlora=results/finetuned.jsonl \
      --out results/report

Writes <out>.json and <out>.md with: field-level micro-F1 (exact and fuzzy),
per-source and per-field scores, schema-valid rate, latency p50/p95 and how
well the review flags catch wrong fields.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extractor.datasets import read_jsonl  # noqa: E402
from extractor.metrics import evaluate, field_correctness, review_calibration  # noqa: E402


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def score_run(manifest: dict[str, dict], preds: list[dict]) -> dict:
    recs, calib = [], []
    for p in preds:
        g = manifest.get(p["id"])
        if g is None:
            continue
        recs.append({"source": g["source"], "gold": g["gold"], "keys": g["keys"], "pred": p["data"]})
        for field, ok in field_correctness(g["gold"], g["keys"], p["data"]).items():
            if field in p.get("field_confidence", {}):
                calib.append((p["field_confidence"][field], ok))
    lat = [p["latency_ms"] / 1000 for p in preds]
    return {
        "n": len(recs),
        "exact": evaluate(recs, fuzzy=False),
        "fuzzy": evaluate(recs, fuzzy=True),
        "schema_valid_rate": round(sum(p["schema_valid"] for p in preds) / len(preds), 4) if preds else 0,
        "truncated_rate": round(sum(p.get("truncated", False) for p in preds) / len(preds), 4) if preds else 0,
        "needs_review_rate": round(sum(p["needs_review"] for p in preds) / len(preds), 4) if preds else 0,
        "latency_s": {"p50": round(percentile(lat, 0.5), 2), "p95": round(percentile(lat, 0.95), 2),
                      "mean": round(statistics.fmean(lat), 2) if lat else None},
        "review_calibration": review_calibration(calib),
    }


def to_markdown(results: dict[str, dict]) -> str:
    names = list(results)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(results[n]) for n in names) + " |")

    row("documents", lambda r: str(r["n"]))
    row("field micro-F1 (exact)", lambda r: f"{r['exact']['overall']['micro']['f1']:.3f}")
    row("field micro-F1 (fuzzy text)", lambda r: f"{r['fuzzy']['overall']['micro']['f1']:.3f}")
    sources = sorted({s for r in results.values() for s in r["exact"]["by_source"]})
    for s in sources:
        row(f"  {s} F1 (exact)", lambda r, s=s: f"{r['exact']['by_source'].get(s, {}).get('micro', {}).get('f1', float('nan')):.3f}")
    row("schema-valid outputs", lambda r: f"{100 * r['schema_valid_rate']:.1f}%")
    row("truncated outputs", lambda r: f"{100 * r['truncated_rate']:.1f}%")
    row("latency p50 / p95 (s)", lambda r: f"{r['latency_s']['p50']} / {r['latency_s']['p95']}")
    out = "\n".join(lines)

    last = names[-1]
    fields = results[last]["exact"]["overall"]["fields"]
    out += f"\n\nPer-field F1 (exact), {last}:\n\n| field | P | R | F1 |\n|---|---|---|---|\n"
    out += "\n".join(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |"
                     for k, v in fields.items())
    out += f"\n\nReview flags vs. wrong fields, {last} (scalar fields with a value):\n\n"
    out += "| threshold | fields flagged | wrong fields caught | flag precision |\n|---|---|---|---|\n"
    out += "\n".join(f"| {c['threshold']} | {100 * c['flag_rate']:.1f}% | {100 * c['error_recall']:.1f}% | "
                     f"{100 * c['flag_precision']:.1f}% |" for c in results[last]["review_calibration"])
    return out + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=predictions.jsonl")
    ap.add_argument("--out", default="results/report")
    args = ap.parse_args()
    manifest = {r["id"]: r for r in read_jsonl(args.manifest)}
    results = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        results[name] = score_run(manifest, read_jsonl(path))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(results, indent=2))
    md = to_markdown(results)
    Path(args.out + ".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
