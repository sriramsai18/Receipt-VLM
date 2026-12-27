# Real invoices (test set only)

CORD and SROIE are both receipts, so the model is also scored on real invoices it never
trained on. 30–50 documents is enough to show the gap honestly.

## Collect
- Your own bills: electricity, phone, broadband, online orders (Amazon / Flipkart tax invoices),
  restaurant GST bills, hotel folios. Photograph paper ones; export the first page of PDFs to PNG.
- Mix layouts: printed, scanned, phone photos, a few rotated or crumpled.
- Redact anything personal before uploading (your name, address, phone, account numbers):
  draw a black box over it. Redacting doesn't hurt the evaluation if you don't label those fields.

## Label
One line per document in `labels.jsonl`, next to the images:

```json
{"file": "inv_001.jpg", "gold": {"vendor_name": "...", "invoice_number": "...", "date": "2026-04-05",
 "currency": "INR", "line_items": [{"description": "...", "quantity": 2, "unit_price": 50, "amount": 100}],
 "subtotal": 100, "tax": 18, "total": 118}}
```

- Include a key only if you checked it. Keys you leave out are not scored; a key set to `null`
  means "not printed", so a model answer there counts as a false positive.
- Text exactly as printed; amounts as plain numbers; dates as `YYYY-MM-DD`.
- Leave `line_items` out unless you typed every row.
- `labels.example.jsonl` shows the format (the values in it are made up).

## Use on Kaggle
Upload the folder as a **private** Kaggle dataset and set `INVOICES` in `02_evaluate.ipynb`
to `/kaggle/input/<your-dataset>/labels.jsonl`. Results appear under the `invoice` source.
