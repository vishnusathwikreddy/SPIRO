"""Grade OOD answers (CountBench, SAT, MTVQA) with Gemma 4 12B and compare two arms.

The rule-based scorers in eval_*.py miss correct answers phrased differently from the
reference (a spelled-out count, an option paraphrased, MTVQA text with extra words) and
credit verbose answers that happen to contain the reference. Here a text-only judge reads
the question, the reference answer and the model's answer and returns correct/incorrect;
it never sees the image, so the reference is the ground truth. Both arms are judged by the
same model with the same prompt, so the comparison between them is what matters.

    # needs a transformers version with Gemma 4 support (5.20.2 was used)
    CUDA_VISIBLE_DEVICES=0 python src/ood/judge_ood_gemma.py --rows-dir <store>/ood/<run> --tag base
    CUDA_VISIBLE_DEVICES=0 python src/ood/judge_ood_gemma.py --rows-dir <store>/ood/<run> --tag spiro_s42
    python src/ood/judge_ood_gemma.py --rows-dir <store>/ood/<run> --compare base spiro_s42

Writes <rows-dir>/<tag>_<bench>.gemma.jsonl ({"qid", "verdict", "raw"}); --compare prints
judged and rule-based accuracy per arm, the paired difference with a bootstrap interval,
and the McNemar p-value.
"""
import argparse
import json
import os

import numpy as np

JUDGE_ID = "google/gemma-4-12B-it"


def load_judge(model_id=JUDGE_ID, dtype="auto", device_map="auto"):
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)
    try:
        model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map).eval()
    except ValueError as e:
        if "gemma4" in str(e):
            raise RuntimeError("this transformers version does not support Gemma 4; use a separate "
                               "environment with transformers==5.20.2 for the judge") from e
        raise
    return processor, model

BENCHES = ("countbench", "sat", "mtvqa")
HEAD = ("You are grading a model's answer to a question about an image. You cannot see the image; "
        "treat the reference answer as the ground truth.\n\n")
RULES = {
    "countbench": "The answer is correct only if the count it gives equals the reference count "
                  "(a number written as a word counts). A different number, a range, or no number is incorrect.",
    "sat": "The answer is correct only if it selects the reference option. Choosing another option, "
           "several options, or none is incorrect.",
    "mtvqa": "The answer is correct if it gives the same text or value as the reference answer, in the "
             "same language and script. Ignore differences in capitalization and punctuation and extra words "
             "around the correct text. A translation, a different text or a different value is incorrect.",
}
TAIL = "\n\nIs the model answer correct? Reply with one word: correct or incorrect."


def rows(rows_dir, tag, bench):
    with open(os.path.join(rows_dir, f"{tag}_{bench}.jsonl")) as f:
        return [json.loads(line) for line in f]


def prompt(bench, r):
    if bench == "countbench":
        body = f"Question: {r['question']}\nReference answer: {r['gold']}\nModel answer: {r['answer']}"
    elif bench == "sat":
        body = (f"Question: {r['problem']}\nOptions: {', '.join(r['options'])}\n"
                f"Reference answer: {r['gold']}\nModel answer: {r['answer']}")
    else:
        body = f"Question: {r['question']}\nReference answer: {r['gold']}\nModel answer: {r['answer']}"
    return HEAD + body + "\n\n" + RULES[bench] + TAIL


def verdict(text):
    t = text.strip().lower().lstrip("*\"' ")
    if t.startswith("incorrect"):
        return 0
    if t.startswith("correct"):
        return 1
    return None


def judge(args):
    import torch
    processor, model = load_judge(device_map="cuda:0", dtype=torch.bfloat16)
    tok = processor.tokenizer
    tok.padding_side = "left"
    for bench in args.benchmarks.split(","):
        out = os.path.join(args.rows_dir, f"{args.tag}_{bench}.gemma{'.smoke' if args.limit else ''}.jsonl")
        if os.path.exists(out):
            print(f"{out} exists, skipping", flush=True)
            continue
        rs = rows(args.rows_dir, args.tag, bench)[:args.limit]
        texts = []
        for r in rs:
            msgs = [{"role": "user", "content": prompt(bench, r)}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False))
        results = []
        for s in range(0, len(texts), args.batch):
            enc = tok(texts[s:s + args.batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=4, do_sample=False)
            results += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {args.tag}/{bench}: {min(s + args.batch, len(texts))}/{len(texts)}", flush=True)
        with open(out + ".tmp", "w") as f:
            for r, raw in zip(rs, results):
                f.write(json.dumps({"qid": r["qid"], "verdict": verdict(raw), "raw": raw},
                                   ensure_ascii=False) + "\n")
        os.replace(out + ".tmp", out)
        bad = sum(verdict(x) is None for x in results)
        print(f"{args.tag}/{bench}: wrote {out} ({bad} unparsed)", flush=True)


def rule_correct(bench, r):
    if bench == "countbench":
        return int(r["pred"] is not None and r["pred"] == r["gold"])
    if bench == "sat":
        return int(r.get("strict_correct", r["correct"]))
    return int(r["correct"])


def compare(args, samples=10000, seed=0):
    from scipy.stats import binomtest
    a, b = args.compare
    rng = np.random.default_rng(seed)
    for bench in BENCHES:
        ra = {r["qid"]: r for r in rows(args.rows_dir, a, bench)}
        rb = {r["qid"]: r for r in rows(args.rows_dir, b, bench)}
        ja = {r["qid"]: r["verdict"] for r in map(json.loads, open(os.path.join(args.rows_dir, f"{a}_{bench}.gemma.jsonl")))}
        jb = {r["qid"]: r["verdict"] for r in map(json.loads, open(os.path.join(args.rows_dir, f"{b}_{bench}.gemma.jsonl")))}
        ids = sorted(set(ra) & set(rb) & {q for q in ja if ja[q] is not None} & {q for q in jb if jb[q] is not None})
        langs = sorted({ra[q]["lang"] for q in ids}) if bench == "mtvqa" else [None]
        for name, ca, cb in (("gemma judge", [ja[q] for q in ids], [jb[q] for q in ids]),
                             ("rule-based", [rule_correct(bench, ra[q]) for q in ids],
                              [rule_correct(bench, rb[q]) for q in ids])):
            ca, cb = np.array(ca, float), np.array(cb, float)
            if bench == "mtvqa":     # macro-average over languages, as the benchmark reports
                groups = [np.array([i for i, q in enumerate(ids) if ra[q]["lang"] == l]) for l in langs]
                stat = lambda idx_a, idx_b: (np.mean([ca[g].mean() for g in idx_a]), np.mean([cb[g].mean() for g in idx_b]))
                acc_a, acc_b = stat(groups, groups)
                draws = []
                for _ in range(samples):
                    rs = [g[rng.integers(0, len(g), len(g))] for g in groups]
                    x, y = stat(rs, rs)
                    draws.append(y - x)
            else:
                acc_a, acc_b = ca.mean(), cb.mean()
                n = len(ca)
                draws = [(cb[k] - ca[k]).mean() for k in (rng.integers(0, n, n) for _ in range(samples))]
            lo, hi = np.percentile(draws, [2.5, 97.5])
            up, down = int(((cb == 1) & (ca == 0)).sum()), int(((cb == 0) & (ca == 1)).sum())
            p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
            print(f"{bench:10} {name:12} n={len(ids):5}  {a} {100 * acc_a:5.1f}%  {b} {100 * acc_b:5.1f}%  "
                  f"diff {100 * (acc_b - acc_a):+5.1f}pp [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
                  f"flips +{up}/-{down}  McNemar p={p:.3g}")
        agree = np.mean([ja[q] == rule_correct(bench, ra[q]) for q in ids])
        print(f"{bench:10} judge vs rule agreement on {a}: {100 * agree:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "RL"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--limit", type=int, help="smoke test: judge the first N rows into *.gemma.smoke.jsonl")
    args = ap.parse_args()
    if args.compare:
        compare(args)
    else:
        judge(args)


if __name__ == "__main__":
    main()
