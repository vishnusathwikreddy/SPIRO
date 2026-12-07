"""Eval Qwen2.5-VL (base OR an RL LoRA adapter) on SAT-Spatial-VQA-3k.

Accuracy = the option the model selected == the gold option. The model answers in
free text (our RL/base checkpoints don't emit the dataset's <answer> tags), so we
match the answer against the problem's STATED options -- exact, then word-bounded
substring (so "3" doesn't hit "30", "a" doesn't hit "cat"). Greedy decoding.
Reports overall + per-question-type accuracy and a no-match hygiene counter; writes
a per-row jsonl + summary json.

Base id + pixel budget come from vlm.py so eval matches training.
PIL images are fed straight to the processor (no qwen_vl_utils dependency).

  # base model
  python src/ood/eval_sat.py --tag base_val
  # RL model (base + LoRA adapter)
  python src/ood/eval_sat.py --adapter <adapter dir> --tag rl_val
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
from sat_data import load_sat
import vlm                                             # SPIRO_MODEL selects the backend


# ------------------------------- scoring ------------------------------------
_WORD_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _canon(text):
    """Lowercase, drop <answer> tags, keep alnum + single spaces, and map spelled-out
    small numbers to digits so 'three' matches a '3' option (counting questions)."""
    text = re.sub(r"</?answer>", " ", text, flags=re.I).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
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


def _contains(haystack, needle):
    """Word-bounded containment on canonicalized strings ('3' !~ '30', 'a' !~ 'cat')."""
    if not needle:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


def pick_option(pred, options):
    """Which stated option did the model choose? None if no option is found.
    Exact match first, then word-bounded substring; on multiple hits keep the most
    specific (longest) option -- handles 'right or left' style pairs and long object
    names alike. Falls back from the answer-span to the full text."""
    if not options:
        return None
    canon = [(_canon(o), o) for o in options]
    for scope in (_answer_span(pred), pred):
        p = _canon(scope)
        for c, o in canon:
            if p == c:
                return o
        hits = [o for c, o in canon if _contains(p, c)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return max(hits, key=lambda o: len(_canon(o)))
    return None


def score(pred, gold, options):
    """Return (correct: bool, selected: str|None). If options failed to parse, fall
    back to word-bounded presence of the gold string in the prediction."""
    if not options:
        ok = _contains(_canon(pred), _canon(gold))
        return ok, (gold if ok else None)
    selected = pick_option(pred, options)
    return (selected is not None and _canon(selected) == _canon(gold)), selected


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
    return {"n": n,
            "accuracy": (sum(r["correct"] for r in rows) / n) if n else 0.0,
            "no_match_rate": (sum(r["selected"] is None for r in rows) / n) if n else 0.0}


# ------------------------------- driver -------------------------------------
def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit = base model)")
    ap.add_argument("--split", default="val", help="'val' (300), 'train' (2700), or 'trainval' (3000)")
    ap.add_argument("--limit", type=int, default=None, help="eval only N (shuffled) prompts")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--instruction", default="", help="extra text appended after the SAT prompt")
    ap.add_argument("--tag", default="sat_eval")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return ap


def run(**kwargs):
    args = _parser().parse_args([])
    args.__dict__.update(kwargs)

    examples = load_sat(split=args.split, limit=args.limit)
    if getattr(args, "num_shards", 1) > 1:   # strided slice; merge the shard jsonls afterwards
        examples = examples[args.shard::args.num_shards]
    processor = vlm.load_processor()
    model = vlm.load_hf_model(device="cuda:0", adapter=args.adapter)
    print(f"SAT eval '{args.tag}': {len(examples)} {args.split} prompts  adapter={args.adapter}")

    rows = []
    for k, e in enumerate(examples):
        prompt = f"{e.problem}\n{args.instruction}".strip() if args.instruction else e.problem
        pred = generate(model, processor, e.image, prompt, args.max_new_tokens)
        correct, selected = score(pred, e.gold, e.options)
        rows.append({"qid": e.qid, "qtype": e.qtype, "problem": e.problem,
                     "options": e.options, "gold": e.gold, "answer": pred,
                     "selected": selected, "correct": bool(correct)})
        if (k + 1) % 50 == 0:
            run_acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"  {k + 1}/{len(examples)}  running acc {run_acc:.3f}", flush=True)

    by = defaultdict(list)
    for r in rows:
        by[r["qtype"]].append(r)
    summary = {"tag": args.tag, "adapter": args.adapter, "split": args.split,
               "overall": _acc(rows),
               "by_qtype": {k: _acc(v) for k, v in sorted(by.items())}}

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
