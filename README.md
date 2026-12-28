# Invoice & receipt extractor

Finance teams still retype receipts and invoices into their systems. This project fine-tunes
**Qwen2.5-VL-7B** with **4-bit QLoRA on a single free Kaggle T4** to read a document image and return
structured JSON. A **FastAPI** service validates every answer against a **Pydantic** schema and
**flags the fields a person should check**. A **Gradio** demo turns an upload into JSON.
| | **zero-shot Qwen2.5-VL-7B** | **+ QLoRA (`sriiram18/qwen25vl-7b-receipts-qlora`)** |
| ----- | ----- | ----- |
| field micro-F1, exact (CORD + SROIE test, *n* = 250) | **0.821** | **0.922** (`0.955` fuzzy text) |
| CORD v2 F1 (exact, *n* = 100) | 0.829 | **0.948** |
| SROIE 2019 F1 (exact, *n* = 150) | 0.806 | **0.880** |
| schema-valid outputs (batch / live API) | 67.6% | **98.8%** (batch) / **97.0%** (API, *n* = 100) |
| p50 / p95 latency per document, T4 (live API) | — | **16.36 s** / **36.14 s** (0 HTTP errors) |

**Resume bullets**
- Fine-tuned a 7B vision-language model (`Qwen2.5-VL-7B-Instruct`) with 4-bit QLoRA on a single T4 GPU across 1,386 CORD and SROIE receipts, raising field-level exact micro-F1 from **0.82** to **0.92** (**0.95** on CORD, **0.96** fuzzy text F1).
- Built a Pydantic-validated FastAPI + Gradio extraction service with per-token confidence review flags, achieving **97.0%** schema-valid outputs, **0** HTTP errors, and **16.4 s** p50 / **36.1 s** p95 end-to-end latency on a 4-bit T4.
---

## How it works

```
image / PDF ──► resize (≤1600 px side, ≤640 visual tokens)
            ──► Qwen2.5-VL-7B (4-bit) + LoRA ──► JSON text + per-token probabilities
            ──► parse (fences, trailing commas) ──► Pydantic: strict check → lenient repair
            ──► review: low confidence · subtotal+tax≠total · Σ line items · qty×price · dates
            ──► { data, schema_valid, needs_review, flags[], field_confidence{} }
```

**Schema** (`extractor/schema.py`): `vendor_name, vendor_address, invoice_number, date (ISO),
currency (ISO 4217), line_items[{description, quantity, unit_price, amount}], subtotal, tax, total`.
Amounts are Decimals: "Rp 45.000", "45,000", "1.234,56" and "₹ 1,18,000" all normalise correctly
(`extractor/normalize.py`).

**Review flags** (`extractor/review.py`). Each flag names a field and a reason:

| reason | when |
|---|---|
| `low_confidence` | the lowest token probability inside that value is below the threshold (default 0.80) |
| `totals_mismatch` | subtotal + tax differs from total by more than 1% |
| `line_items_mismatch` | line items don't add up to the subtotal (or total) |
| `line_item_math` | quantity × unit price ≠ amount |
| `missing_required` | no total |
| `schema_repair` | the model's value didn't validate and was dropped |
| `implausible_date`, `negative_amount`, `suspicious_text` | basic sanity checks |
| `unparseable_json`, `model_numeric_error` | no usable JSON / fp16 overflow during generation |

Field confidence comes from the model itself: generated tokens are mapped back to the characters they
wrote (`extractor/confidence.py`), so one unsure digit in a total is enough to flag it. The eval
notebook reports, for several thresholds, what share of fields gets flagged and what share of the
wrong fields those flags catch. Use that table to pick the threshold.

## Data

| source | split used | fields labelled | notes |
|---|---|---|---|
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | train 800 / val 50 / test 100 | line items, subtotal, tax, total | Indonesian receipts, IDR |
| SROIE 2019 (Kaggle `urbikn/sroie-datasetv2`) | train ~586 / val 40 / test 150 of 347 | vendor, address, date, total | Malaysian receipts |
| your invoices (`data/invoices/`) | test only | whatever you label | the layout the model never saw |

The two datasets label different fields. A single fixed answer schema would teach the model to answer
`null` for a vendor name that is printed on a CORD receipt but was never labelled. So **each training
prompt lists only the keys its source labels**, and the scorer skips keys a source doesn't label. At
inference the prompt asks for every key.

## Metric

Field-level micro precision / recall / F1 (`extractor/metrics.py`), per document and per labelled field:
right value = TP, wrong value = FP + FN, missed value = FN, value where gold is null = FP.
Values are normalised first (amounts as numbers, dates as dates, text upper-cased with whitespace
collapsed). Line items are paired by description similarity and amount, then each sub-field is scored.
Text is reported **exact** (the headline number) and **fuzzy** (normalised edit similarity ≥ 0.8).
Zero-shot and fine-tuned runs use the same production prompt and the same test set.

### Evaluation Breakdown (*n* = 250 test documents)

**Per-field F1 (exact), QLoRA:**

| field | Precision | Recall | F1 |
| ----- | ----- | ----- | ----- |
| `line_items.quantity` | 1.000 | 0.977 | **0.989** |
| `line_items.amount` | 0.949 | 0.988 | **0.968** |
| `date` | 0.967 | 0.967 | **0.967** |
| `subtotal` | 0.929 | 1.000 | **0.963** |
| `line_items.unit_price` | 0.969 | 0.940 | **0.955** |
| `total` | 0.947 | 0.955 | **0.951** |
| `tax` | 0.929 | 0.951 | **0.940** |
| `vendor_name` | 0.913 | 0.913 | **0.913** |
| `line_items.description` | 0.878 | 0.892 | **0.885** |
| `vendor_address` | 0.693 | 0.693 | **0.693** |

**Review flags vs. wrong fields, QLoRA (scalar fields with a value):**

| confidence threshold | fields flagged | wrong fields caught | flag precision |
| ----- | ----- | ----- | ----- |
| 0.50 | 2.1% | 15.2% | 29.4% |
| 0.60 | 5.6% | 18.2% | 13.3% |
| 0.70 | 9.6% | 45.5% | 19.2% |
| 0.80 *(default)* | 12.5% | 54.5% | 17.8% |
| 0.90 | 19.0% | 69.7% | 14.9% |
| 0.95 | 23.7% | 75.8% | 13.0% |


## Train and evaluate on Kaggle

1. Push this repo to GitHub (keep it public, or adjust the `git clone` in the notebooks).
2. Create a Hugging Face **write** token. In Kaggle, add it under *Add-ons → Secrets* as `HF_TOKEN`.
3. **`kaggle/01_train_qlora.ipynb`**: GPU T4 x2, Internet on, input `urbikn/sroie-datasetv2`.
   Set `REPO_URL` and `HUB_MODEL_ID`. Run up to the smoke test by hand, then
   *Save Version → Save & Run All*.
4. **`kaggle/02_evaluate.ipynb`**: zero-shot on GPU 0 and QLoRA on GPU 1 in parallel, then scoring,
   then an API benchmark on the T4. Outputs: `results/report.md`, `results/report.json`,
   `results/api_benchmark.json`.

**T4 settings, and why**
- `fp16=True`, never `bf16`: the T4 (Turing) has no bf16.
- `attn_implementation="sdpa"`: FlashAttention-2 needs Ampere or newer.
- NF4 4-bit with double quantisation and fp16 compute. The vision tower and `lm_head` stay out of 4-bit.
- Image budget: `max_pixels = 640·28·28`, so at most 640 visual tokens. Batch size 1, gradient
  accumulation 8, gradient checkpointing, `paged_adamw_8bit`.
- LoRA r=16, α=32 on every language-model linear layer (`q k v o gate up down`). The vision tower
  is frozen. `prepare_model_for_kbit_training` is skipped on purpose: it upcasts embeddings and
  `lm_head` to fp32, which costs about 4 GB on a 16 GB card.
- **Checkpoints**: `save_steps=25` (≈200 receipts) with `hub_strategy="checkpoint"` pushes
  `last-checkpoint/` (adapter + optimizer + RNG state) to your Hub repo. If the session dies,
  re-run the notebook: `find_resume_checkpoint` picks it up from local disk or the Hub.

**Rough budget** (estimates; measure your own): ~1,400 training receipts × 2 epochs ≈ 350 optimizer
steps, a few hours on one T4. Evaluation ≈ 1.5–3 h with both GPUs. Check your weekly GPU quota on
Kaggle before starting; a committed run can last up to 12 h.

### If fp16 overflows
Qwen2.5-VL was trained in bf16, and fp16's smaller range can overflow. That shows up as NaN logits,
output like `!!!!!!`, or a NaN loss. The smoke-test cell, the `NanGuard` in generation and a
stop-on-NaN callback in training all check for it. In order:
1. Keep the vision tower in fp32 (`vision_fp32=True`, the default). It runs outside autocast.
2. Set `fp32_compute=True` in `ModelConfig` (or `EXTRACTOR_FP32_COMPUTE=1`). The 4-bit layers then
   compute in fp32: slower, but the language model's matmuls can't overflow. For training, also set
   `fp16=False` in `TrainingArguments` (the LoRA weights are already fp32).
3. Switch `EXTRACTOR_MODEL_ID` to `Qwen/Qwen2.5-VL-3B-Instruct`. It's smaller and faster, but has
   the same fp16 caveat.
4. Rent one bf16 GPU session (L4 / A10G) for training only; the adapter still serves on a T4.

## Run locally

```bash
pip install -r requirements/dev.txt
pytest -q                                              # no GPU needed
EXTRACTOR_BACKEND=mock uvicorn api.main:app --reload   # API contract with a fixed answer
EXTRACTOR_BACKEND=mock python app/gradio_app.py        # demo UI
```
With the real model on a 16 GB NVIDIA GPU:
`pip install -r requirements/serve-gpu.txt`, then
`EXTRACTOR_ADAPTER=<hf-user>/<adapter> uvicorn api.main:app`. A 6 GB laptop GPU is too small for
the 7B model, even in 4-bit. Use the mock backend there, or the 3B model.

### API

`POST /v1/extract` (multipart `file`: JPEG / PNG / WebP / TIFF or PDF; the first page is used),
optional `?threshold=0.8&include_raw=true`. Also `GET /health` and `GET /v1/schema`.

```json
{
  "schema_valid": true,
  "needs_review": true,
  "data": {"vendor_name": "SAMPLE STORE SDN BHD", "date": "2018-03-23", "currency": "MYR",
           "line_items": [{"description": "NOTEBOOK A5", "quantity": 2, "unit_price": 4.5, "amount": 9}],
           "subtotal": 12.6, "tax": 0.76, "total": 14.36, "...": "..."},
  "flags": [
    {"field": "total", "reason": "low_confidence", "detail": "model confidence 0.62 < 0.80", "severity": "warn"},
    {"field": "total", "reason": "totals_mismatch", "detail": "subtotal 12.6 + tax 0.76 = 13.36, total says 14.36", "severity": "warn"}
  ],
  "field_confidence": {"vendor_name": 0.97, "total": 0.62},
  "request_id": "94cbdb25fcc0",
  "model": "Qwen/Qwen2.5-VL-7B-Instruct + <adapter> [t4-4bit]",
  "timings_ms": {"preprocess": 12.1, "inference": 6100.4, "postprocess": 2.4, "total": 6115.0},
  "n_new_tokens": 389,
  "truncated": false
}
```
`schema_valid` is true only when the raw model output validates **as-is**. If it doesn't, `data`
still comes back with the bad values removed, and each removal is listed under `schema_repair`.

## Deploy

- **Gradio demo → Hugging Face ZeroGPU Space (free).** Run
  `ADAPTER=<hf-user>/<adapter> SPACE=<hf-user>/receipt-extractor scripts/build_space.sh`.
  In the Space settings, choose ZeroGPU hardware and set `EXTRACTOR_ADAPTER`,
  `EXTRACTOR_LOAD_MODE=bf16` and `EXTRACTOR_DEVICE=cuda`, plus `HF_TOKEN` if the adapter is private.
  Free accounts can host up to 2 ZeroGPU Spaces. The account must be older than 30 days, with a
  verified email. Visitors share a small daily GPU quota, so keep the demo for showing, not batch work.
- **API → Docker, kept in GitHub.** Gradio and Docker Spaces on CPU hardware now need a paid plan,
  so a free account deploys the API as a container instead. The CI workflow builds and smoke-tests
  the CPU image and builds the GPU image. To run the GPU image:
  `docker build --target gpu -t invoice-extractor:gpu .`, then
  `docker run --gpus all -p 8000:8000 -e EXTRACTOR_ADAPTER=... -v hf-cache:/models invoice-extractor:gpu`.

## Layout

```
extractor/   schema, normalise, prompts, parsing, confidence, review, metrics, datasets, model, train, backends
api/         FastAPI app (main.py) + request handling (service.py)
app/         Gradio demo (local or ZeroGPU Space)
kaggle/      01_train_qlora.ipynb, 02_evaluate.ipynb
scripts/     prepare_data, predict (resumable), score, benchmark_api, build_space.sh
data/invoices/  how to collect and label real invoices
tests/       unit tests + API tests + a predict→score dry run
```

## Limitations

- Training data is receipts from two countries. `invoice_number` and `currency` never appear in the
  training labels, so expect those to be the weakest fields on real invoices. Adding 50–100 labelled
  invoices to training is the obvious next step.
- Only the first page of a PDF is read.
- Confidence is the model's own token probability. It catches unsure digits, but it can't catch
  a confident misread, which is why the arithmetic checks exist.
- Licences: Qwen2.5-VL-7B-Instruct is Apache-2.0. Check the CORD and SROIE terms before
  redistributing their images; this repo ships none.
