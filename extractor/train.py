"""QLoRA training helpers for Qwen2.5-VL on a single T4.

Imports of torch / transformers / peft happen inside functions so this module
can be imported (and its pure helpers tested) on a machine without them.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

from PIL import Image

from .datasets import build_target, read_jsonl
from .prompts import build_messages, build_prompt

# LoRA on every linear layer of the language model, none in the vision tower.
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


class ReceiptDataset:
    """Map-style dataset over a manifest. Images load lazily (DataLoader workers)."""

    def __init__(self, manifest_path: str | Path):
        self.rows = read_jsonl(manifest_path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"image": Image.open(r["image"]).convert("RGB"),
                "prompt": build_prompt(r["keys"]),
                "target": build_target(r["gold"], r["keys"])}


def find_last(seq: list[int], sub: list[int]) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


class Collator:
    """Tokenise prompt + answer with the chat template and train only on the
    answer: every token up to and including '<|im_start|>assistant\\n' is
    masked with -100, so the loss covers the JSON and the closing <|im_end|>."""

    def __init__(self, processor):
        self.processor = processor
        self.marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch):
        texts = [
            self.processor.apply_chat_template(
                build_messages(b["prompt"]) + [{"role": "assistant", "content": b["target"]}],
                tokenize=False)
            for b in batch
        ]
        enc = self.processor(text=texts, images=[b["image"] for b in batch],
                             return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for i, row in enumerate(enc["input_ids"].tolist()):
            start = find_last(row, self.marker)
            if start < 0:
                labels[i] = -100
            else:
                labels[i, : start + len(self.marker)] = -100
        enc["labels"] = labels
        return enc


def add_qlora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Freeze the 4-bit base, enable gradient checkpointing, attach LoRA and
    keep the trainable LoRA weights in fp32 (required by the fp16 GradScaler).

    peft's prepare_model_for_kbit_training is skipped on purpose: it upcasts
    every non-4-bit tensor (embeddings, lm_head) to fp32, ~4 GB extra on a 16 GB T4.
    """
    import torch
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     task_type="CAUSAL_LM", target_modules=LORA_TARGETS)
    model = get_peft_model(model, cfg)
    for _, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model


def find_resume_checkpoint(output_dir: str, hub_model_id: str | None = None) -> str | None:
    """Latest local checkpoint, else the 'last-checkpoint' folder the Trainer
    pushes to the Hub with hub_strategy='checkpoint' (survives a lost session)."""
    from transformers.trainer_utils import get_last_checkpoint

    if os.path.isdir(output_dir):
        last = get_last_checkpoint(output_dir)
        if last:
            return last
    if hub_model_id:
        try:
            from huggingface_hub import snapshot_download
            local = snapshot_download(repo_id=hub_model_id, allow_patterns=["last-checkpoint/*"],
                                      local_dir=os.path.join(output_dir, "_hub"))
            path = os.path.join(local, "last-checkpoint")
            if os.path.exists(os.path.join(path, "trainer_state.json")):
                return path
        except Exception as e:  # repo may not exist yet on the first run
            print(f"no Hub checkpoint to resume from ({type(e).__name__})")
    return None


def stop_on_nan_callback():
    from transformers import TrainerCallback

    class StopOnNaN(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = (logs or {}).get("loss")
            if loss is not None and (math.isnan(loss) or math.isinf(loss)):
                print(f"loss is {loss} at step {state.global_step}: stopping. "
                      "See README > 'If fp16 overflows'.")
                control.should_training_stop = True

    return StopOnNaN()
