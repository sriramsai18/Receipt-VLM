"""Convert CORD v2, SROIE and hand-labelled invoices into one manifest format:

{"id", "source", "split", "image": "<path>", "keys": [...], "gold": {...}}

gold is a Document dumped to JSON (amounts as numbers, date as ISO string).
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image, ImageOps

from .normalize import decimal_to_json, parse_amount
from .prompts import SOURCE_KEYS
from .schema import ALL_KEYS, validate_document

MAX_SIDE = 1600  # images are stored at most this big; the processor caps pixels further


def prepare_image(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


def _text(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, list):
        v = " ".join(str(x) for x in v if x is not None)
    if isinstance(v, dict):
        return None
    v = " ".join(str(v).split())
    return v or None


def _amt(v):
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        return None
    return decimal_to_json(parse_amount(v))


def _as_dict(v) -> dict:
    if isinstance(v, list):
        v = next((x for x in v if isinstance(x, dict)), {})
    return v if isinstance(v, dict) else {}


def _clean_gold(raw: dict) -> dict:
    ok, doc, _ = validate_document(raw)
    return doc.model_dump(mode="json")


# ---------------------------------------------------------------- CORD v2
def cord_gold(ground_truth: str | dict) -> dict:
    """Map a CORD v2 `ground_truth` (JSON string) onto our schema."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    parse = gt.get("gt_parse", gt)
    menu = parse.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    items = []
    for m in menu:
        if not isinstance(m, dict):
            continue
        row = {"description": _text(m.get("nm")), "quantity": _amt(m.get("cnt")),
               "unit_price": _amt(m.get("unitprice")), "amount": _amt(m.get("price"))}
        if row["description"] is None and row["amount"] is None:
            continue
        items.append(row)
    sub, tot = _as_dict(parse.get("sub_total")), _as_dict(parse.get("total"))
    return _clean_gold({"line_items": items,
                        "subtotal": _amt(sub.get("subtotal_price")),
                        "tax": _amt(sub.get("tax_price")),
                        "total": _amt(tot.get("total_price"))})


def iter_cord(split: str, out_dir: str | Path, limit: int | None = None,
              dataset_id: str = "naver-clova-ix/cord-v2") -> Iterator[dict]:
    from datasets import load_dataset  # imported lazily: only needed on Kaggle
    ds = load_dataset(dataset_id, split=split)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ex in enumerate(ds):
        if limit is not None and i >= limit:
            break
        path = out_dir / f"cord_{split}_{i:04d}.jpg"
        if not path.exists():
            prepare_image(ex["image"]).save(path, quality=92)
        yield {"id": f"cord-{split}-{i}", "source": "cord",
               "split": "val" if split == "validation" else split,
               "image": str(path), "keys": SOURCE_KEYS["cord"],
               "gold": cord_gold(ex["ground_truth"])}


# ---------------------------------------------------------------- SROIE
def sroie_gold(entities: dict) -> tuple[dict, list[str]]:
    raw = {"vendor_name": entities.get("company"),
           "vendor_address": entities.get("address"),
           "date": entities.get("date"),
           "total": entities.get("total")}
    ok, doc, errors = validate_document(raw)
    keys = list(SOURCE_KEYS["sroie"])
    # an annotated value we cannot parse would unfairly count model answers as wrong
    for e in errors:
        if e.path in keys:
            keys.remove(e.path)
    return doc.model_dump(mode="json"), keys


def iter_sroie(root: str | Path, out_dir: str | Path) -> Iterator[dict]:
    """Walk an ICDAR-2019 SROIE folder (e.g. the Kaggle dataset
    `urbikn/sroie-datasetv2`): every `entities/<id>.txt` is a JSON file with
    company/date/address/total, and `img/<id>.jpg` sits next to it."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ent in sorted(root.rglob("entities/*.txt")):
        img_dir = ent.parent.parent / "img"
        img = next((p for ext in (".jpg", ".jpeg", ".png", ".JPG")
                    if (p := img_dir / f"{ent.stem}{ext}").exists()), None)
        if img is None:
            continue
        parts = {p.lower() for p in ent.parts}
        split = "test" if "test" in parts else "train"
        try:
            entities = json.loads(ent.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            continue
        gold, keys = sroie_gold(entities)
        dest = out_dir / f"sroie_{split}_{ent.stem}.jpg"
        if not dest.exists():
            prepare_image(Image.open(img)).save(dest, quality=92)
        yield {"id": f"sroie-{split}-{ent.stem}", "source": "sroie", "split": split,
               "image": str(dest), "keys": keys, "gold": gold}


# ---------------------------------------------------------------- invoices
def iter_invoices(labels_path: str | Path) -> Iterator[dict]:
    """Hand-labelled real invoices: one JSON object per line,
    {"file": "inv_001.jpg", "gold": {...Document fields...}, "keys": [...]?}.
    keys defaults to the fields present in gold."""
    labels_path = Path(labels_path)
    for n, line in enumerate(labels_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        gold = _clean_gold(row["gold"])
        keys = row.get("keys") or [k for k in ALL_KEYS if k in row["gold"]]
        yield {"id": f"invoice-{Path(row['file']).stem}", "source": "invoice", "split": "test",
               "image": str(labels_path.parent / row["file"]), "keys": keys, "gold": gold}


# ---------------------------------------------------------------- helpers
def build_target(gold: dict, keys: Iterable[str]) -> str:
    """The exact JSON string the model is trained to emit."""
    keys = set(keys)
    out = {}
    for k in ALL_KEYS:
        if k not in keys:
            continue
        if k == "line_items":
            out[k] = [{f: it.get(f) for f in ("description", "quantity", "unit_price", "amount")}
                      for it in gold.get("line_items") or []]
        else:
            out[k] = gold.get(k)
    return json.dumps(out, ensure_ascii=False)


def split_off(records: list[dict], n: int, seed: int = 13) -> tuple[list[dict], list[dict]]:
    """Deterministically move n records into a held-out list."""
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    held = set(idx[:n])
    return ([r for i, r in enumerate(records) if i not in held],
            [r for i, r in enumerate(records) if i in held])


def write_jsonl(path: str | Path, rows: Iterable[dict]):
    os.makedirs(Path(path).parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
