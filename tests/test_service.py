import io
import json

import pytest
from PIL import Image

from api.service import UploadError, handle_extract, load_upload
from extractor.backends import MockBackend, extract


def _png(size=(400, 900)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def test_mock_extract_is_valid_and_clean():
    timed = extract(Image.new("RGB", (300, 600)), MockBackend())
    res = timed.result
    assert res.schema_valid and not res.needs_review, res.flags
    assert res.data.total is not None and res.field_confidence["total"] == 0.97
    assert set(timed.timings_ms) == {"preprocess", "inference", "postprocess", "total"}


def test_low_confidence_and_bad_total_flagged():
    out = {"vendor_name": "X STORE", "subtotal": 10, "tax": 1, "total": "twelve"}
    res = extract(Image.new("RGB", (64, 64)), MockBackend(output=out, prob=0.5)).result
    reasons = {(f.field, f.reason) for f in res.flags}
    assert not res.schema_valid
    assert ("total", "schema_repair") in reasons and ("total", "missing_required") in reasons
    assert ("vendor_name", "low_confidence") in reasons


def test_handle_extract_response_shape():
    resp = handle_extract(_png(), "image/png", "r.png", MockBackend(), include_raw=True)
    body = json.loads(resp.model_dump_json())
    assert body["schema_valid"] is True and body["model"] == "mock"
    assert body["data"]["total"] == 13.36 and body["data"]["date"] == "2018-03-23"
    assert body["raw_output"].startswith("{") and len(body["request_id"]) == 12
    assert handle_extract(_png(), "image/png", "r.png", MockBackend()).raw_output is None


@pytest.mark.parametrize("data,ctype,status", [
    (b"", "image/png", 400),
    (b"not an image", "image/png", 415),
    (b"x", "text/plain", 415),
])
def test_bad_uploads(data, ctype, status):
    with pytest.raises(UploadError) as e:
        load_upload(data, ctype, "f")
    assert e.value.status == status


def test_octet_stream_image_accepted():
    assert load_upload(_png((10, 10)), "application/octet-stream", "f.bin").size == (10, 10)


def test_large_image_is_downscaled_before_inference():
    seen = {}

    class Spy(MockBackend):
        def generate(self, image, prompt):
            seen["size"] = image.size
            return super().generate(image, prompt)

    extract(Image.new("RGB", (3000, 6000)), Spy())
    assert max(seen["size"]) == 1600
