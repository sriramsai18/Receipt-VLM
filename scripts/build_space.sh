#!/usr/bin/env bash
# Assemble a Hugging Face ZeroGPU Gradio Space in dist/space and (optionally) upload it.
#   ADAPTER=<hf-user>/qwen25vl-7b-receipts-qlora SPACE=<hf-user>/receipt-extractor scripts/build_space.sh
# Free accounts can host up to 2 ZeroGPU Spaces (account older than 30 days, verified email).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ADAPTER:?set ADAPTER to your adapter repo id}"
OUT=dist/space
rm -rf "$OUT" && mkdir -p "$OUT"
cp -r extractor "$OUT/"
find "$OUT/extractor" -name '__pycache__' -prune -exec rm -rf {} +
cp app/gradio_app.py "$OUT/app.py"
[ -d app/examples ] && cp -r app/examples "$OUT/examples"

cat > "$OUT/requirements.txt" <<'EOF'
torch
transformers>=4.51,<5
peft>=0.15
accelerate>=1.3
pydantic>=2.6,<3
python-dateutil>=2.8
pillow>=10.0
EOF

cat > "$OUT/README.md" <<EOF
---
title: Receipt & Invoice Extractor
emoji: 🧾
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
models:
  - Qwen/Qwen2.5-VL-7B-Instruct
  - ${ADAPTER}
---
Upload a receipt or invoice and get schema-validated JSON plus the fields worth checking.
Source code, training notebooks and evaluation: see the GitHub repository.
EOF

# Space settings (set once in the Space UI, Settings > Variables):
#   EXTRACTOR_ADAPTER=${ADAPTER}  EXTRACTOR_LOAD_MODE=bf16  EXTRACTOR_DEVICE=cuda
#   and Hardware: ZeroGPU. If the adapter repo is private, add HF_TOKEN as a secret.
echo "Space folder ready in $OUT"
if [ -n "${SPACE:-}" ]; then
  hf upload "$SPACE" "$OUT" . --repo-type space
fi
