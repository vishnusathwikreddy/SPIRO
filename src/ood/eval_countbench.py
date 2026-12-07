"""Evaluate a VLM (base OR with a LoRA adapter) on CountBenchQA.

The backbone is chosen by env SPIRO_MODEL (see vlm.py); run_probe_ood.py sets it from --backend
and is the usual entry point.

Counting accuracy = predicted integer == gold count. Our base/RL checkpoints answer
in free text ("There are 10 headsets ..."), so we map number-words to digits and take
the FIRST integer in the answer -- counting answers lead with the count. We also
report a lenient 'gold-anywhere' rate (gold count appears somewhere in the answer) and
mean-absolute-error over answered rows. Greedy decoding. Overall + per-gold-count
accuracy; writes a per-row jsonl + summary json.

Base id + pixel budget come from vlm.py; PIL images fed straight to the
processor (no qwen_vl_utils dependency). Self-contained, mirroring eval_sat.py.

  # base model
  python src/ood/eval_countbench.py --tag base_countbench
  # RL model (base + LoRA adapter)
  python src/ood/eval_countbench.py --adapter <adapter dir> --tag rl_countbench
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).parent
# <store>/ood, beside the runs (git-ignored); PROBE_STORE moves it with the store.
DEFAULT_OUT = Path(os.environ.get("PROBE_STORE", HERE.resolve().parents[1] / "store")) / "ood"
sys.path.insert(0, str(HERE))
from countbench_data import load_countbench
import vlm                                             # SPIRO_MODEL selects the backend


# ------------------------------- scoring ------------------------------------
_WORD_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _to_digits(text):
    """Lowercase, drop <answer> tags, keep alnum, map number-words -> digit tokens."""
    text = re.sub(r"</?answer>", " ", text, flags=re.I).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(_WORD_NUM.get(tok, tok) for tok in text.split())


def _answer_span(pred):
    """Prefer text inside <answer>..</answer> or after 'answer:'; else the whole thing."""
    m = re.search(r"<answer>(.*?)</answer>", pred, flags=re.I | re.S)
    if m:
        return m.group(1)
    m = re.search(r"\banswer\s*[:\-]\s*(.+)", pred, flags=re.I | re.S)
    if m:
        return m.group(1)
    return pred


def predicted_count(pred):
    """First integer in the answer (answer-span first, then full text). None if none."""
    for scope in (_answer_span(pred), pred):
        m = re.search(r"\d+", _to_digits(scope))
        if m:
            return int(m.group())
    return None


def gold_anywhere(pred, gold):
    """Lenient: does the gold count appear as a standalone number anywhere in the answer?"""
    return re.search(rf"(?<!\d){gold}(?!\d)", _to_digits(pred)) is not None


# ----------------------------- generation -----------------------------------
def generate(model, processor, image, prompt, max_new_tokens):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def _agg(rows):
    n = len(rows)
    answered = [r for r in rows if r["pred"] is not None]
    mae = (sum(abs(r["pred"] - r["gold"]) for r in answered) / len(answered)) if answered else None
    return {"n": n,
            "accuracy": (sum(r["correct"] for r in rows) / n) if n else 0.0,
            "lenient_acc": (sum(r["lenient"] for r in rows) / n) if n else 0.0,
            "no_number_rate": (sum(r["pred"] is None for r in rows) / n) if n else 0.0,
            "mae": mae}


# ------------------------------- driver -------------------------------------
def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit = base model)")
    ap.add_argument("--split", default="test", help="CountBenchQA has one split: 'test' (491)")
    ap.add_argument("--limit", type=int, default=None, help="eval only N (shuffled) prompts")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--instruction", default="", help="extra text appended after the question")
    ap.add_argument("--tag", default="countbench_eval")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return ap


def run(**kwargs):
    args = _parser().parse_args([])
    args.__dict__.update(kwargs)

    examples = load_countbench(split=args.split, limit=args.limit)

    if getattr(args, "num_shards", 1) > 1:   # strided slice; merge the shard jsonls afterwards
        examples = examples[args.shard::args.num_shards]
    processor = vlm.load_processor()
    model = vlm.load_hf_model(device="cuda:0", adapter=args.adapter)
    print(f"CountBench eval '{args.tag}': {len(examples)} {args.split} prompts  adapter={args.adapter}")

    rows = []
    for k, e in enumerate(examples):
        prompt = f"{e.question}\n{args.instruction}".strip() if args.instruction else e.question
        pred_text = generate(model, processor, e.image, prompt, args.max_new_tokens)
        pred = predicted_count(pred_text)
        rows.append({"qid": e.qid, "gold": e.gold, "question": e.question,
                     "answer": pred_text, "pred": pred,
                     "correct": pred == e.gold, "lenient": gold_anywhere(pred_text, e.gold)})
        if (k + 1) % 50 == 0:
            run_acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"  {k + 1}/{len(examples)}  running acc {run_acc:.3f}", flush=True)

    by = defaultdict(list)
    for r in rows:
        by[r["gold"]].append(r)
    summary = {"tag": args.tag, "adapter": args.adapter, "split": args.split,
               "overall": _agg(rows),
               "by_gold_count": {str(k): _agg(v) for k, v in sorted(by.items())}}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump(summary, open(out / f"{args.tag}.summary.json", "w"), indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nrows    -> {out / f'{args.tag}.jsonl'}")
    print(f"summary -> {out / f'{args.tag}.summary.json'}")


if __name__ == "__main__":
    run(**vars(_parser().parse_args()))
