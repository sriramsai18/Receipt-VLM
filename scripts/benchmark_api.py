"""Send documents to a running API and report schema-valid rate and latency.

  python scripts/benchmark_api.py --url http://127.0.0.1:8000 --manifest data/test.jsonl --n 100

Latency is measured client-side (upload + inference + validation), which is
what a caller sees. Requests are sent one at a time: the service runs one
generation per GPU, so concurrency would only measure queueing.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score import percentile  # noqa: E402


def post_file(url: str, path: str, timeout: float = 300) -> tuple[int, dict, float]:
    boundary = uuid.uuid4().hex
    data = Path(path).read_bytes()
    ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{Path(path).name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode() + data + \
        f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, payload = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        status, payload = e.code, {"detail": e.read().decode(errors="ignore")}
    return status, payload, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--manifest", help="jsonl with an 'image' column")
    ap.add_argument("--dir", help="or a folder of images / PDFs")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="results/api_benchmark.json")
    args = ap.parse_args()

    if args.manifest:
        files = [json.loads(l)["image"] for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    elif args.dir:
        files = sorted(str(p) for p in Path(args.dir).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".pdf"})
    else:
        sys.exit("pass --manifest or --dir")
    files = files[: args.n + args.warmup]

    endpoint = args.url.rstrip("/") + "/v1/extract"
    lat, valid, review, errors = [], 0, 0, 0
    for i, f in enumerate(files):
        status, payload, dt = post_file(endpoint, f)
        if i < args.warmup:
            continue
        lat.append(dt)
        if status == 200:
            valid += payload["schema_valid"]
            review += payload["needs_review"]
        else:
            errors += 1
        print(f"{i - args.warmup + 1}/{len(files) - args.warmup} {dt:.2f}s status={status}", flush=True)

    n = len(lat)
    report = {"n": n, "http_errors": errors,
              "schema_valid_pct": round(100 * valid / n, 1) if n else None,
              "needs_review_pct": round(100 * review / n, 1) if n else None,
              "latency_s": {"p50": round(percentile(lat, 0.5), 2), "p95": round(percentile(lat, 0.95), 2),
                            "max": round(max(lat), 2) if lat else None}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
