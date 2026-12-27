import datetime as dt
import json
from decimal import Decimal

import pytest

from extractor.confidence import field_confidence, token_char_offsets
from extractor.datasets import build_target, cord_gold, sroie_gold
from extractor.metrics import evaluate, review_calibration, score_document
from extractor.normalize import parse_amount, parse_date, text_similarity
from extractor.parsing import json_leaf_spans, parse_json_object
from extractor.pipeline import postprocess
from extractor.prompts import build_prompt
from extractor.review import review
from extractor.schema import Document, validate_document


@pytest.mark.parametrize("raw,expected", [
    ("4.95", "4.95"), ("RM 30.00", "30.00"), ("Rp 45.000", "45000"), ("45,000", "45000"),
    ("1,234.56", "1234.56"), ("1.234,56", "1234.56"), ("12,5", "12.5"), ("0.500", "0.500"),
    ("-5,000", "-5000"), ("(12.00)", "-12.00"), ("1.234.567", "1234567"), ("₹ 1,18,000", "118000"),
    ("45 000", "45000"), (".95", "0.95"), (13.36, "13.36"), (45000, "45000"),
])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "TOTAL", True])
def test_parse_amount_none(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize("raw,expected", [
    ("19/08/2017", dt.date(2017, 8, 19)), ("21-05-17", dt.date(2017, 5, 21)),
    ("2018-03-23", dt.date(2018, 3, 23)), ("12 MAR 2018", dt.date(2018, 3, 12)),
    ("25/12/2017 11:22:05", dt.date(2017, 12, 25)), ("12/25/2017", dt.date(2017, 12, 25)),
    ("DATE: 03.02.2018", dt.date(2018, 2, 3)), ("Mar 5, 2024", dt.date(2024, 3, 5)),
])
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_parse_date_rejects_garbage():
    assert parse_date("TOTAL 4.95") is None
    assert parse_date("31/02/2018") is None


def test_text_similarity():
    assert text_similarity("Starbucks  store ", "STARBUCKS STORE") == 1.0
    assert text_similarity("MR DIY SDN BHD", "MR D.I.Y. SDN BHD") > 0.8
    assert text_similarity(None, "x") == 0.0


def test_schema_strict_and_lenient():
    ok, doc, errs = validate_document({"total": "RM 4.95", "date": "14/03/2015",
                                        "line_items": {"description": "Latte", "amount": "4.95"}})
    assert ok and doc.total == Decimal("4.95") and doc.date == dt.date(2015, 3, 14)
    assert len(doc.line_items) == 1
    ok, doc, errs = validate_document({"total": "abc", "date": "2015-03-14", "foo": 1,
                                        "line_items": [{"description": "x", "amount": "?"}]})
    assert not ok
    assert doc.total is None and doc.date == dt.date(2015, 3, 14)
    assert doc.line_items[0].amount is None and doc.line_items[0].description == "x"
    paths = {e.path for e in errs}
    assert {"total", "foo", "line_items[0].amount"} <= paths


def test_document_json_numbers():
    doc = Document(total="45.000", subtotal="12.50")
    dumped = doc.model_dump(mode="json")
    assert dumped["total"] == 45000 and dumped["subtotal"] == 12.5


def test_parse_json_object_variants():
    assert parse_json_object('```json\n{"total": 5}\n```')[0] == {"total": 5}
    assert parse_json_object('Here: {"a": [1, 2,], "b": None}')[0] == {"a": [1, 2], "b": None}
    obj, err = parse_json_object('{"total": 5, "line_items": [')
    assert obj is None and "truncated" in err
    assert parse_json_object('{"s": "brace } inside"}')[0] == {"s": "brace } inside"}


def test_leaf_spans():
    text = 'x {"total": 13.36, "vendor_name": "AB", "line_items": [{"amount": 9}], "tax": null}'
    spans = json_leaf_spans(text)
    assert text[slice(*spans["total"])] == "13.36"
    assert text[slice(*spans["vendor_name"])] == "AB"
    assert text[slice(*spans["line_items[0].amount"])] == "9"
    assert text[slice(*spans["tax"])] == "null"


def test_token_offsets_and_confidence():
    vocab = {0: '{"', 1: "total", 2: '": ', 3: "13", 4: ".", 5: "36", 6: "}", 7: "\xe2", 8: "\x82"}
    ids = [0, 1, 2, 3, 4, 5, 6]
    text, offsets = token_char_offsets(ids, lambda xs: "".join(vocab[i] for i in xs))
    assert text == '{"total": 13.36}'
    assert [text[a:b] for a, b in offsets] == [vocab[i] for i in ids]
    probs = [0.99, 0.99, 0.99, 0.95, 0.99, 0.41, 0.99]
    assert field_confidence(text, offsets, probs) == {"total": 0.41}


def test_token_offsets_multibyte():
    # ids 1 and 2 together decode to one character; alone they are U+FFFD
    def decode(xs):
        s, i = "", 0
        while i < len(xs):
            if xs[i] == 1 and i + 1 < len(xs) and xs[i + 1] == 2:
                s += "₹"; i += 2
            elif xs[i] in (1, 2):
                s += "\ufffd"; i += 1
            else:
                s += "a"; i += 1
        return s
    text, offsets = token_char_offsets([0, 1, 2, 0], decode)
    assert text == "a₹a" and offsets == [(0, 1), (1, 2), (1, 2), (2, 3)]


def test_review_rules():
    doc = Document(subtotal=100, tax=10, total=125, date="2999-01-01",
                   line_items=[{"description": "a", "quantity": 2, "unit_price": 30, "amount": 50},
                               {"description": "b", "amount": 40}])
    reasons = {(f.field, f.reason) for f in review(doc, {"total": 0.4, "tax": 0.99},
                                                   today=dt.date(2026, 12, 27))}
    assert ("total", "totals_mismatch") in reasons
    assert ("line_items", "line_items_mismatch") in reasons
    assert ("line_items[0].amount", "line_item_math") in reasons
    assert ("date", "implausible_date") in reasons
    assert ("total", "low_confidence") in reasons
    assert ("tax", "low_confidence") not in reasons


def test_review_clean_document_has_no_flags():
    doc = Document(subtotal="12.60", tax="0.76", total="13.36", date="2018-03-23",
                   line_items=[{"description": "a", "quantity": 2, "unit_price": 4.5, "amount": 9},
                               {"description": "b", "quantity": 3, "unit_price": 1.2, "amount": 3.6}])
    assert review(doc, {"total": 0.99}, today=dt.date(2026, 12, 27)) == []


def test_review_service_charge_not_flagged():
    # total above subtotal with no tax printed: service charge, not an error
    assert review(Document(subtotal=100, total=110), today=dt.date(2026, 1, 1)) == []


def test_postprocess_end_to_end():
    raw = '{"vendor_name": "AB", "total": "oops", "date": "2018-03-23"}'
    res = postprocess(raw)
    assert not res.schema_valid and res.needs_review
    reasons = {f.reason for f in res.flags}
    assert {"schema_repair", "missing_required"} <= reasons
    bad = postprocess("!!!!!!!!", numeric_error=True)
    assert bad.data is None and {f.reason for f in bad.flags} == {"unparseable_json", "model_numeric_error"}


CORD_GT = json.dumps({"gt_parse": {
    "menu": [{"nm": "ICE TEA", "cnt": "2", "price": "20,000", "unitprice": "10,000"},
             {"nm": ["NASI", "GORENG"], "cnt": "1", "price": "35.000"}],
    "sub_total": {"subtotal_price": "55,000", "tax_price": "5,500"},
    "total": {"total_price": "60,500", "cashprice": "100,000"}}})


def test_cord_mapping_and_target():
    gold = cord_gold(CORD_GT)
    assert gold["total"] == 60500 and gold["tax"] == 5500
    assert gold["line_items"][1] == {"description": "NASI GORENG", "quantity": 1,
                                     "unit_price": None, "amount": 35000}
    target = json.loads(build_target(gold, ["line_items", "subtotal", "tax", "total"]))
    assert list(target) == ["line_items", "subtotal", "tax", "total"]
    assert Document.model_validate(target).total == Decimal(60500)


def test_sroie_mapping_drops_unparseable_keys():
    gold, keys = sroie_gold({"company": "STARBUCKS", "date": "??", "address": "X", "total": "4.95"})
    assert "date" not in keys and gold["total"] == 4.95


def test_prompt_lists_only_requested_keys():
    p = build_prompt(["total", "date"])
    assert '"total"' in p and '"date"' in p and '"line_items"' not in p
    assert '"invoice_number"' in build_prompt()


def test_metrics():
    gold = {"vendor_name": "STARBUCKS STORE", "date": "2015-03-14", "total": 4.95}
    keys = ["vendor_name", "date", "total", "vendor_address"]
    perfect = score_document(gold, keys, {"vendor_name": "Starbucks Store", "date": "14/03/2015", "total": "4.95"})
    assert perfect.report()["micro"]["f1"] == 1.0
    c = score_document(gold, keys, {"vendor_name": "STARBUCK STORE", "total": "5.95",
                                    "vendor_address": "somewhere"})
    r = c.report()["fields"]
    assert r["total"]["fp"] == 1 and r["total"]["fn"] == 1
    assert r["date"]["fn"] == 1 and r["vendor_address"]["fp"] == 1
    assert r["vendor_name"]["fn"] == 1  # exact
    fuzzy = score_document(gold, keys, {"vendor_name": "STARBUCK STORE"}, fuzzy=True).report()["fields"]
    assert fuzzy["vendor_name"]["tp"] == 1
    # unannotated field is ignored
    assert "invoice_number" not in r


def test_line_item_metrics():
    gold = {"line_items": [{"description": "ICE TEA", "quantity": 2, "amount": 20000},
                           {"description": "NASI GORENG", "quantity": 1, "amount": 35000}]}
    pred = {"line_items": [{"description": "NASI GORENG", "quantity": 1, "amount": 35000},
                           {"description": "ICE TEA", "quantity": 2, "amount": 2000},
                           {"description": "EXTRA", "amount": 1}]}
    r = score_document(gold, ["line_items"], pred).report()["fields"]
    assert r["line_items.description"] == {**r["line_items.description"], "tp": 2, "fp": 1, "fn": 0}
    assert r["line_items.amount"]["tp"] == 1 and r["line_items.amount"]["fn"] == 1
    assert r["line_items.amount"]["fp"] == 2


def test_evaluate_by_source_and_missing_prediction():
    rec = [{"source": "sroie", "gold": {"total": 1}, "keys": ["total"], "pred": None},
           {"source": "cord", "gold": {"total": 2}, "keys": ["total"], "pred": {"total": 2}}]
    out = evaluate(rec)
    assert out["by_source"]["sroie"]["micro"]["recall"] == 0.0
    assert out["by_source"]["cord"]["micro"]["f1"] == 1.0
    assert out["overall"]["micro"]["f1"] == pytest.approx(2 / 3, abs=1e-3)


def test_review_calibration():
    rows = [(0.99, True), (0.95, True), (0.6, False), (0.7, True), (0.4, False)]
    cal = {c["threshold"]: c for c in review_calibration(rows)}
    assert cal[0.8]["flag_rate"] == 0.6 and cal[0.8]["error_recall"] == 1.0
