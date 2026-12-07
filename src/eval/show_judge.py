"""Read the judge output for an image as text: caption with flagged spans marked, then findings.

Give the same four directories run.py's eval:compare stage passes to compare_greedy_arms.py
(they are in the stage's cmd in <store>/runs/<run>/run.json), shown below as $ARMS:

    ARMS="--pre-rollouts  <store>/runs/<run>/rollouts/rl_test_base
          --pre-judged    <store>/runs/<run>/judged/rl_test_base/<judge tag>
          --post-rollouts <store>/runs/<run>/eval/s42/post_greedy
          --post-judged   <store>/runs/<run>/eval/s42/judged/<judge tag>"

    # one image, both arms side by side
    python src/eval/show_judge.py $ARMS --image-id 472484

    # a random sample, or only captions the judge flagged
    python src/eval/show_judge.py $ARMS --sample 5 --seed 0
    python src/eval/show_judge.py $ARMS --sample 5 --min-findings 3

    # dump everything to a file you can scroll or grep
    python src/eval/show_judge.py $ARMS --all > judge_outputs.txt

A finding's `quote` is copied from the caption by the judge, so it is marked inline as
>>like this<<. A quote that no longer matches the caption is reported as NOT-FOUND rather
than silently dropped -- that is the signal that the judge paraphrased instead of copying.
"""
import argparse
import glob
import json
import os
import random

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pre-rollouts", required=True, help="base-model captions")
    p.add_argument("--pre-judged", required=True, help="judge replies for --pre-rollouts")
    p.add_argument("--post-rollouts", required=True, help="RL-model captions")
    p.add_argument("--post-judged", required=True, help="judge replies for --post-rollouts")
    p.add_argument("--image-id", type=int, default=0)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--all", action="store_true")
    p.add_argument("--min-findings", type=int, default=0,
                   help="only images where the POST arm has at least this many findings")
    p.add_argument("--arm", default="both", choices=["both", "pre", "post"])
    p.add_argument("--rollout", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=100)
    return p.parse_args()


def load(directory, rollout_id, field):
    rows = {}
    for path in glob.glob(os.path.join(directory, "*.json")):
        if os.path.basename(path) in ("meta.json", "judge_labels.json"):
            continue
        doc = json.load(open(path))
        match = [r for r in doc["rollouts"] if r["rollout"] == rollout_id]
        if len(match) == 1:
            rows[int(doc["image_id"])] = match[0][field]
    return rows


def findings_of(raw):
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        return None
    text = raw[start:end + 1]
    if not text.strip().endswith("}"):
        return None
    decoded = json.loads(text)
    return decoded.get("hallucinations") if isinstance(decoded.get("hallucinations"), list) else None


def wrap(text, width):
    out, line = [], ""
    for word in text.split(" "):
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    out.append(line)
    return "\n".join("    " + l for l in out)


def render(arm, image_id, caption, findings, width):
    print(f"\n  [{arm}]  {len(findings)} finding(s), {len(caption.split())} words")
    marked = caption
    missing = []
    for f in findings:
        quote = f.get("quote", "")
        if quote and quote in marked:
            marked = marked.replace(quote, f">>{quote}<<", 1)
        elif quote:
            missing.append(quote)
    print(wrap(marked.replace("\n", " "), width))
    for f in findings:
        print(f"      - [{f.get('type','?'):<9} {f.get('confidence','?'):<6}] "
              f"{f.get('quote','')!r}")
        print(f"        reason: {f.get('reason','')}")
    for quote in missing:
        print(f"      ! NOT-FOUND in caption (judge did not copy exactly): {quote!r}")


def main():
    args = parse_args()
    caps = {"pre": load(args.pre_rollouts, args.rollout, "text"),
            "post": load(args.post_rollouts, args.rollout, "text")}
    raws = {"pre": load(args.pre_judged, args.rollout, "raw"),
            "post": load(args.post_judged, args.rollout, "raw")}
    finds = {arm: {i: findings_of(r) for i, r in raws[arm].items()} for arm in raws}

    ids = sorted(set(caps["pre"]) & set(caps["post"]) & set(finds["pre"]) & set(finds["post"]))
    ids = [i for i in ids if finds["pre"][i] is not None and finds["post"][i] is not None]
    if args.min_findings:
        ids = [i for i in ids if len(finds["post"][i]) >= args.min_findings]

    if args.image_id:
        chosen = [args.image_id]
    elif args.all:
        chosen = ids
    elif args.sample:
        random.Random(args.seed).shuffle(ids)
        chosen = ids[:args.sample]
    else:
        chosen = ids[:1]

    arms = ["pre", "post"] if args.arm == "both" else [args.arm]
    print(f"judge: {json.load(open(os.path.join(args.post_judged,'meta.json')))['judge_model']}"
          f"   showing {len(chosen)} image(s) of {len(ids)} available")
    for image_id in chosen:
        print("\n" + "=" * (args.width + 4))
        print(f"IMAGE {image_id}")
        for arm in arms:
            render(arm, image_id, caps[arm][image_id], finds[arm][image_id], args.width)


if __name__ == "__main__":
    main()
