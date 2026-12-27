import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from extractor.backends import MOCK_OUTPUT
from extractor.datasets import iter_invoices, iter_sroie, write_jsonl
from extractor.train import ReceiptDataset, find_last

ROOT = Path(__file__).resolve().parents[1]


def test_find_last():
    assert find_last([1, 2, 3, 1, 2, 4], [1, 2]) == 3
    assert find_last([1, 2], [3]) == -1


def _write_sroie(root: Path):
    for split, stem, ent in [("train", "X001", {"company": "MR D.I.Y. SDN BHD", "date": "21-05-17",
                                                 "address": "JOHOR", "total": "33.90"}),
                             ("test", "X002", {"company": "STARBUCKS", "date": "14/03/2015", "total": "4.95"})]:
        (root / split / "img").mkdir(parents=True, exist_ok=True)
        (root / split / "entities").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (300, 2400), "white").save(root / split / "img" / f"{stem}.jpg")
        (root / split / "entities" / f"{stem}.txt").write_text(json.dumps(ent))


def test_sroie_walk_and_dataset(tmp_path):
    _write_sroie(tmp_path / "SROIE2019")
    rows = list(iter_sroie(tmp_path, tmp_path / "out"))
    assert {r["split"] for r in rows} == {"train", "test"}
    tr = next(r for r in rows if r["split"] == "train")
    assert tr["gold"]["date"] == "2017-05-21" and tr["gold"]["total"] == 33.9
    assert max(Image.open(tr["image"]).size) == 1600
    write_jsonl(tmp_path / "m.jsonl", rows)
    item = ReceiptDataset(tmp_path / "m.jsonl")[0]
    assert '"vendor_name"' in item["prompt"] and json.loads(item["target"])["total"] in (33.9, 4.95)


def test_invoices_loader(tmp_path):
    Image.new("RGB", (800, 1100)).save(tmp_path / "inv1.png")
    (tmp_path / "labels.jsonl").write_text(json.dumps(
        {"file": "inv1.png", "gold": {"vendor_name": "Acme Pvt Ltd", "invoice_number": "A-17",
                                      "date": "05/04/2026", "total": "₹ 1,18,000"}}) + "\n")
    (row,) = list(iter_invoices(tmp_path / "labels.jsonl"))
    assert row["gold"]["total"] == 118000 and row["gold"]["date"] == "2026-04-05"
    assert set(row["keys"]) == {"vendor_name", "invoice_number", "date", "total"}


def test_predict_and_score_dry_run(tmp_path):
    img = tmp_path / "a.png"
    Image.new("RGB", (400, 800)).save(img)
    gold_right = {k: MOCK_OUTPUT[k] for k in ("vendor_name", "date", "total")}
    gold_wrong = {**gold_right, "total": 99.0}
    write_jsonl(tmp_path / "test.jsonl", [
        {"id": "a", "source": "sroie", "split": "test", "image": str(img),
         "keys": list(gold_right), "gold": gold_right},
        {"id": "b", "source": "invoice", "split": "test", "image": str(img),
         "keys": list(gold_wrong), "gold": gold_wrong},
    ])
    run = [sys.executable, str(ROOT / "scripts/predict.py"), "--backend", "mock",
           "--manifest", str(tmp_path / "test.jsonl"), "--out", str(tmp_path / "p.jsonl")]
    subprocess.run(run, check=True, capture_output=True)
    again = subprocess.run(run, check=True, capture_output=True, text=True)
    assert "2 done, 0 to go" in again.stdout
    subprocess.run([sys.executable, str(ROOT / "scripts/score.py"), "--manifest", str(tmp_path / "test.jsonl"),
                    "--run", f"mock={tmp_path / 'p.jsonl'}", "--out", str(tmp_path / "rep")],
                   check=True, capture_output=True)
    rep = json.loads((tmp_path / "rep.json").read_text())["mock"]
    assert rep["n"] == 2 and rep["schema_valid_rate"] == 1.0
    f = rep["exact"]["overall"]["fields"]["total"]
    assert (f["tp"], f["fp"], f["fn"]) == (1, 1, 1)
    assert rep["exact"]["by_source"]["sroie"]["micro"]["f1"] == 1.0
    assert "| field micro-F1 (exact) | 0.833 |" in (tmp_path / "rep.md").read_text()
