"""Model loading for the other-task suite (CountBench, SAT, MTVQA).

Select the model with env SPIRO_MODEL (run_probe_ood.py sets it from --backend):
  qwen  (default) -> Qwen/Qwen2.5-VL-3B-Instruct
  qwen7b           -> Qwen/Qwen2.5-VL-7B-Instruct
  llava            -> llava-hf/llava-1.5-7b-hf
  llava13b         -> llava-hf/llava-1.5-13b-hf
  gemma4_12b       -> google/gemma-4-12B-it   (needs a transformers version with Gemma 4)

The eval_*.py scripts call load_processor / load_hf_model and read MODEL_ID.
"""

import os

BACKEND = os.environ.get("SPIRO_MODEL", "qwen").lower()
# qwen7b is the same family as qwen: every Qwen branch below takes both, only MODEL_ID differs.
QWEN = BACKEND in ("qwen", "qwen7b")

if QWEN:
    # Both Qwen models use the same pixel budget, the one used in training and evaluation.
    MODEL_ID = {"qwen": "Qwen/Qwen2.5-VL-3B-Instruct",
                "qwen7b": "Qwen/Qwen2.5-VL-7B-Instruct"}[BACKEND]
    MIN_PIXELS = 256 * 28 * 28
    MAX_PIXELS = 1280 * 28 * 28
elif BACKEND in ("llava", "llava13b"):
    MODEL_ID = {"llava": "llava-hf/llava-1.5-7b-hf", "llava13b": "llava-hf/llava-1.5-13b-hf"}[BACKEND]
    MIN_PIXELS = MAX_PIXELS = None
elif BACKEND == "gemma4_12b":
    MODEL_ID = "google/gemma-4-12B-it"
    MIN_PIXELS = MAX_PIXELS = None       # fixed-resolution vision tower
else:
    raise ValueError(
        f"SPIRO_MODEL must be 'qwen', 'qwen7b', 'llava', 'llava13b' or 'gemma4_12b', got {BACKEND!r}")


def load_processor():
    from transformers import AutoProcessor
    if QWEN:
        return AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return AutoProcessor.from_pretrained(MODEL_ID)


def _model_class():
    if QWEN:
        from transformers import Qwen2_5_VLForConditionalGeneration as C
    elif BACKEND == "gemma4_12b":
        # Gemma 4 is registered for this auto class; naming it through the auto class keeps
        # the import working across transformers versions.
        from transformers import AutoModelForImageTextToText as C
    else:
        from transformers import LlavaForConditionalGeneration as C
    return C


def load_hf_model(device="cuda:0", adapter=None, for_training=False, attn_implementation=None):
    """Load the base model (and an optional LoRA adapter) for HF generate.
    for_training=True omits device_map so TRL / accelerate can place the model.
    attn_implementation='eager' is needed to read attention weights (output_attentions);
    default (None) keeps the fast sdpa/flash path."""
    import torch

    # Initialize CUDA before importing the architecture-specific model class, so a transient
    # CUDA initialization failure stops the run before any weights are loaded.
    if not for_training and str(device).startswith("cuda"):
        probe = torch.empty(1, device=device)
        torch.cuda.synchronize(device)
        del probe

    C = _model_class()
    kw = dict(dtype=torch.bfloat16)
    if not for_training:
        kw["device_map"] = device
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    model = C.from_pretrained(MODEL_ID, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if for_training:
        return model
    return model.eval()
