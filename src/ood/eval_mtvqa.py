"""Eval Qwen2.5-VL (base OR an RL LoRA adapter) on MTVQA (multilingual text-centric VQA).

Metric = the OFFICIAL MTVQA rule (bytedance/MTVQA scripts/acc.py): a prediction is
correct iff the gold answer (stripped, lowercased) is a SUBSTRING of the prediction
(stripped, lowercased, periods removed). The headline score is the MACRO-AVERAGE over
the 9 languages (per-language accuracy, then averaged), matching the paper; we also
report micro accuracy over all QA pairs. Greedy decoding; per-language breakdown.

MTVQA answers have no fixed format, so by convention we append a concise-answer
instruction (override with --instruction ""); substring match still credits a verbose
answer that contains the gold. Base id + pixel budget come from vlm.py;
PIL images fed straight to the processor. Self-contained, mirroring eval_sat.py.

  # base model (full test benchmark)
  python src/ood/eval_mtvqa.py --tag base_mtvqa
  # RL model (base + LoRA adapter)
  python src/ood/eval_mtvqa.py --adapter <adapter dir> --tag rl_mtvqa
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).parent
# <store>/ood, beside the runs (git-ignored); PROBE_STORE moves it with the store.
DEFAULT_OUT = Path(os.environ.get("PROBE_STORE", HERE.resolve().parents[1] / "store")) / "ood"
sys.path.insert(0, str(HERE))
from mtvqa_data import decode_image, load_mtvqa
import vlm                                             # SPIRO_MODEL selects the backend

DEFAULT_INSTRUCTION = "Answer the question using a single word or phrase."


# ------------------------------- scoring ------------------------------------
def is_correct(pred, gold):
    """Official MTVQA metric: gold (lower, strip) is a substring of the prediction
    (lower, strip, periods removed)."""
    return gold.strip().lower() in pred.strip().lower().replace(".", "")


# ----------------------------- generation -----------------------------------
def generate(model, processor, image, prompt, max_new_tokens):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def _acc(rows):
    n = len(rows)
    return {"n": n, "accuracy": (sum(r["correct"] for r in rows) / n) if n else 0.0}


# ------------------------------- driver -------------------------------------
def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit = base model)")
    ap.add_argument("--split", default="test", help="'test' (benchmark), 'train', or 'all'")
    ap.add_argument("--limit", type=int, default=None, help="eval only N (shuffled) prompts")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION,
                    help="text appended after the question (use '' for none)")
    ap.add_argument("--tag", default="mtvqa_eval")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return ap


def run(**kwargs):
    args = _parser().parse_args([])
    args.__dict__.update(kwargs)

    examples = load_mtvqa(split=args.split, limit=args.limit)
    if getattr(args, "num_shards", 1) > 1:   # strided slice; merge the shard jsonls afterwards
        examples = examples[args.shard::args.num_shards]
    processor = vlm.load_processor()
    model = vlm.load_hf_model(device="cuda:0", adapter=args.adapter)
    print(f"MTVQA eval '{args.tag}': {len(examples)} {args.split} questions  adapter={args.adapter}")

    rows = []
    for k, e in enumerate(examples):
        prompt = f"{e.question}\n{args.instruction}".strip() if args.instruction else e.question
        pred = generate(model, processor, decode_image(e.image), prompt, args.max_new_tokens)
        rows.append({"qid": e.qid, "lang": e.lang, "question": e.question,
                     "gold": e.gold, "answer": pred, "correct": is_correct(pred, e.gold)})
        if (k + 1) % 100 == 0:
            run_acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"  {k + 1}/{len(examples)}  running micro-acc {run_acc:.3f}", flush=True)

    by = defaultdict(list)
    for r in rows:
        by[r["lang"]].append(r)
    by_lang = {lang: _acc(v) for lang, v in sorted(by.items())}
    macro = (sum(v["accuracy"] for v in by_lang.values()) / len(by_lang)) if by_lang else 0.0
    summary = {"tag": args.tag, "adapter": args.adapter, "split": args.split,
               "overall": {**_acc(rows), "macro_lang_acc": macro, "n_langs": len(by_lang)},
               "by_lang": by_lang}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(summary, open(out / f"{args.tag}.summary.json", "w"), indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\n[headline] macro-avg over {len(by_lang)} langs = {macro:.4f}   micro = {_acc(rows)['accuracy']:.4f}")
    print(f"rows    -> {out / f'{args.tag}.jsonl'}")
    print(f"summary -> {out / f'{args.tag}.summary.json'}")


if __name__ == "__main__":
    run(**vars(_parser().parse_args()))
