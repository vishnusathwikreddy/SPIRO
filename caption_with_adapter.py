"""Caption images with a SPIRO LoRA adapter, or with the base model alone for comparison.

    python caption_with_adapter.py --adapter <adapter dir or HF repo id> img1.jpg img2.png
    python caption_with_adapter.py --model Qwen/Qwen2.5-VL-3B-Instruct --base-only img1.jpg
    python caption_with_adapter.py --adapter <dir> --max-new-tokens 512 img/*.jpg

The base model is read from the adapter's adapter_config.json unless --model is given. Decoding
is greedy. Qwen2.5-VL runs at the 1,003,520-pixel cap used in training and evaluation.
"""
import argparse
import json
import os

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = "Describe this image in detail."
QWEN_MAX_PIXELS = 1003520


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--adapter", default="", help="LoRA adapter: a local directory or a Hugging Face repo id")
    p.add_argument("--base-only", action="store_true", help="caption with the base model, no adapter")
    p.add_argument("--model", default="", help="base model; default: the adapter's base_model_name_or_path")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-pixels", type=int, default=0,
                   help="Qwen processor pixel cap; 0 = 1003520 for Qwen models, unset otherwise")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def base_model_of(adapter):
    if os.path.isdir(adapter):
        path = os.path.join(adapter, "adapter_config.json")
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(adapter, "adapter_config.json")
    return json.load(open(path))["base_model_name_or_path"]


def main():
    args = parse_args()
    if not args.base_only and not args.adapter:
        raise SystemExit("give --adapter, or --base-only with --model")
    model_id = args.model or (base_model_of(args.adapter) if args.adapter else "")
    if not model_id:
        raise SystemExit("--base-only needs --model")
    max_pixels = args.max_pixels or (QWEN_MAX_PIXELS if "qwen" in model_id.lower() else 0)

    processor = AutoProcessor.from_pretrained(model_id, **({"max_pixels": max_pixels} if max_pixels else {}))
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map=args.device)
    if args.base_only:
        print(f"model: {model_id} (base, no adapter)")
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"model: {model_id} + adapter {args.adapter}")
    model.eval()

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for path in args.images:
        inputs = processor(text=[text], images=[Image.open(path).convert("RGB")],
                           return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        caption = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        n = len(processor.tokenizer(caption, add_special_tokens=False)["input_ids"])
        print(f"\n=== {path}  ({n} tokens) ===\n{caption}")


if __name__ == "__main__":
    main()
