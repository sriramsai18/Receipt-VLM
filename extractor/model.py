"""Load Qwen2.5-VL and run greedy generation with token probabilities.

Modes
  t4-4bit : NF4 4-bit weights, fp16 compute, SDPA attention (Kaggle / Colab T4).
            The T4 has no bf16 and no FlashAttention-2. The vision tower stays
            un-quantised and runs in fp32 to avoid fp16 overflow.
  bf16    : full bf16 weights (L4, A10G, A100, H100, HF ZeroGPU).
  fp16    : full fp16 weights (a 16 GB card that lacks bf16, for inference only).

torch / transformers / peft are imported inside functions so the rest of the
package (schema, metrics, API with the mock backend) works without them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .confidence import token_char_offsets
from .prompts import build_messages

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
# Qwen2.5-VL emits one visual token per 28x28 pixel patch, so these caps bound
# the image token count to 256..640 (memory and latency stay predictable).
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 640 * 28 * 28


@dataclass
class ModelConfig:
    model_id: str = DEFAULT_MODEL_ID
    adapter: str | None = None
    mode: str = "t4-4bit"
    device: str = "cuda:0"
    min_pixels: int = MIN_PIXELS
    max_pixels: int = MAX_PIXELS
    vision_fp32: bool = True
    fp32_compute: bool = False      # fallback if fp16 overflows in the language model
    merge_adapter: bool = True
    max_new_tokens: int = 768

    @classmethod
    def from_env(cls) -> "ModelConfig":
        e = os.environ.get
        return cls(
            model_id=e("EXTRACTOR_MODEL_ID", DEFAULT_MODEL_ID),
            adapter=e("EXTRACTOR_ADAPTER") or None,
            mode=e("EXTRACTOR_LOAD_MODE", "t4-4bit"),
            device=e("EXTRACTOR_DEVICE", "cuda:0"),
            min_pixels=int(e("EXTRACTOR_MIN_PIXELS", MIN_PIXELS)),
            max_pixels=int(e("EXTRACTOR_MAX_PIXELS", MAX_PIXELS)),
            vision_fp32=e("EXTRACTOR_VISION_FP32", "1") == "1",
            fp32_compute=e("EXTRACTOR_FP32_COMPUTE", "0") == "1",
            max_new_tokens=int(e("EXTRACTOR_MAX_NEW_TOKENS", 768)),
        )


@dataclass
class Generation:
    text: str
    token_probs: list[float]
    offsets: list[tuple[int, int]]
    n_new_tokens: int
    numeric_error: bool = False
    truncated: bool = False


def get_vision_tower(model):
    """The ViT lives at .visual or .model.visual depending on the transformers
    version, and deeper once wrapped by PEFT."""
    for path in ("visual", "model.visual", "base_model.model.visual",
                 "base_model.model.model.visual"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not find the vision tower")


def keep_vision_fp32(model, out_dtype):
    """Run the (frozen) vision tower in fp32 even under fp16 autocast, then
    hand fp16 embeddings to the language model."""
    import torch

    vt = get_vision_tower(model)
    vt.to(torch.float32)
    orig = vt.forward

    def forward(*args, **kwargs):
        with torch.autocast(device_type="cuda", enabled=False):
            args = tuple(a.float() if torch.is_tensor(a) and a.is_floating_point() else a
                         for a in args)
            kwargs = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                      for k, v in kwargs.items()}
            out = orig(*args, **kwargs)
        return out.to(out_dtype) if torch.is_tensor(out) else out

    vt.forward = forward
    return model


def load_processor(cfg: ModelConfig):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(cfg.model_id, min_pixels=cfg.min_pixels,
                                         max_pixels=cfg.max_pixels)


def load_model(cfg: ModelConfig, for_training: bool = False):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    if cfg.mode == "t4-4bit":
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32 if cfg.fp32_compute else torch.float16,
            # keep the ViT and the output head out of 4-bit (accuracy, stability)
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.model_id, quantization_config=bnb, torch_dtype=torch.float16,
            attn_implementation="sdpa", device_map={"": cfg.device})
        compute_dtype = torch.float16
    elif cfg.mode in ("bf16", "fp16"):
        compute_dtype = torch.bfloat16 if cfg.mode == "bf16" else torch.float16
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.model_id, torch_dtype=compute_dtype, attn_implementation="sdpa")
        model.to(cfg.device)
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    if cfg.vision_fp32 and compute_dtype == torch.float16:
        keep_vision_fp32(model, compute_dtype)

    if cfg.adapter and not for_training:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cfg.adapter)
        if cfg.merge_adapter and cfg.mode != "t4-4bit":
            model = model.merge_and_unload()
    if not for_training:
        model.eval()
    return model


def generate(model, processor, image, prompt: str, max_new_tokens: int = 768) -> Generation:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class NanGuard(LogitsProcessor):
        """fp16 overflow shows up as NaN/inf logits; greedy decoding then emits
        token 0 ("!") forever. Record it and keep decoding sane."""
        hit = False

        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all():
                self.hit = True
                scores = torch.nan_to_num(scores, nan=-1e4, posinf=1e4, neginf=-1e4)
            return scores

    text = processor.apply_chat_template(build_messages(prompt), tokenize=False,
                                         add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    guard = NanGuard()
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None,
            logits_processor=LogitsProcessorList([guard]),
            output_scores=True, return_dict_in_generate=True)
        trans = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    prompt_len = inputs["input_ids"].shape[1]
    ids = out.sequences[0, prompt_len:].tolist()
    probs = trans[0].float().exp().tolist()
    tok = processor.tokenizer
    special = set(tok.all_special_ids)
    kept = [(i, p) for i, p in zip(ids, probs) if i not in special]
    k_ids = [i for i, _ in kept]
    k_probs = [p for _, p in kept]
    text_out, offsets = token_char_offsets(k_ids, lambda x: tok.decode(x, skip_special_tokens=True))
    return Generation(text=text_out, token_probs=k_probs, offsets=offsets,
                      n_new_tokens=len(ids), numeric_error=guard.hit,
                      truncated=len(ids) >= max_new_tokens)
