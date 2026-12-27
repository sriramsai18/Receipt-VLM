"""Build train / val / test manifests from CORD v2 (Hugging Face Hub), SROIE
(local folder, e.g. the Kaggle dataset urbikn/sroie-datasetv2) and optional
hand-labelled invoices.

  python scripts/prepare_data.py --out /kaggle/working/data \
      --sroie-root /kaggle/input/sroie-datasetv2 \
      --invoices /kaggle/input/my-invoices/labels.jsonl
"""
from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extractor.datasets import (build_target, iter_cord, iter_invoices,  # noqa: E402
                                iter_sroie, split_off, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sroie-root", required=True)
    ap.add_argument("--invoices", default=None, help="labels.jsonl of real invoices (test only)")
    ap.add_argument("--cord-val", type=int, default=50)
    ap.add_argument("--sroie-val", type=int, default=40)
    ap.add_argument("--sroie-test", type=int, default=150, help="0 = all 347")
    ap.add_argument("--max-target-chars", type=int, default=2500,
                    help="drop training receipts whose JSON answer is longer (very long CORD receipts)")
    args = ap.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    cord_train = list(iter_cord("train", img_dir))
    cord_val = list(iter_cord("validation", img_dir))[: args.cord_val]
    cord_test = list(iter_cord("test", img_dir))

    sroie = list(iter_sroie(args.sroie_root, img_dir))
    sroie_train = [r for r in sroie if r["split"] == "train"]
    sroie_test = [r for r in sroie if r["split"] == "test"]
    if not sroie_train:
        sys.exit(f"no SROIE entities/*.txt found under {args.sroie_root}")
    if not sroie_test:
        print("WARNING: no SROIE test entities found; holding out 100 train receipts as test")
        sroie_train, sroie_test = split_off(sroie_train, 100, seed=7)
    sroie_train, sroie_val = split_off(sroie_train, args.sroie_val)
    for r in sroie_val:
        r["split"] = "val"
    if args.sroie_test and len(sroie_test) > args.sroie_test:
        sroie_test = random.Random(0).sample(sroie_test, args.sroie_test)

    train = [r for r in cord_train + sroie_train
             if len(build_target(r["gold"], r["keys"])) <= args.max_target_chars]
    dropped = len(cord_train) + len(sroie_train) - len(train)
    random.Random(1).shuffle(train)
    val = cord_val + sroie_val
    test = cord_test + sroie_test
    if args.invoices:
        test += list(iter_invoices(args.invoices))

    for name, rows in (("train", train), ("val", val), ("test", test)):
        write_jsonl(out / f"{name}.jsonl", rows)
        print(f"{name:5s} {len(rows):5d}  {dict(collections.Counter(r['source'] for r in rows))}")
    print(f"dropped {dropped} training receipts with answers over {args.max_target_chars} chars")


if __name__ == "__main__":
    main()
