"""Does the reward rank completions of the SAME image the way the judge does?

Run this before `grpo`. It is cheap -- it reads the pooled features the twohead stage already
cached -- and it measures the one quantity GRPO actually consumes, which none of the metrics
the twohead stage prints can tell you.

GRPO computes an advantage within a group of `num_generations` completions of one prompt, so
a reward that is excellent globally and flat within-image produces no useful gradient. On
Gemma 4 the twohead stage's gated-sum reward scored AUROC 0.8154 / first-vs-repeat 0.9488 -- both
healthy -- while ranking at 0.4982 within-image, i.e. chance, and the 300-step run that
followed moved nothing.

    python src/eval/validate_reward_shapes.py \\
        --twohead   $PROBE_STORE/runs/<run>/twohead \\
        --split     probe_test \\
        --judged    $PROBE_STORE/runs/<run>/judged/probe_test/<judge-tag>

Reports, for the checkpoint's own configuration and for any --sweep grid:
  rank_acc   within-image pairwise agreement with judge finding counts (0.5 = chance)
  pad        reward change from appending filler groups   (>0 means padding pays)
  trunc      reward change from halving the caption       (>0 means truncation pays)
  short      reward change from keeping only the first SHORT_GROUPS groups (>0: stopping early
             pays). Halving is not enough: a rate-form risk term passes the halving check and
             still pays a caption that stops after a few safe groups, which is abstention by
             another name
  mean       mean reward (<0 means abstention, which scores exactly 0, is the optimal play)
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src", "rl"), os.path.join(ROOT, "src", "eval")]

from grpo_reward import combine_reward_two_head, _build  # noqa: E402
from compare_greedy_arms import parse_findings  # noqa: E402

FILLER_CLAIM, FILLER_HALLUC = 0.05, 0.076
SHORT_GROUPS = 5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--twohead", required=True, help="twohead stage dir (checkpoint + cache)")
    p.add_argument("--split", default="probe_test")
    p.add_argument("--judged", required=True, help="judge output dir for that split")
    p.add_argument("--pooling", default="mean")
    p.add_argument("--device", default="cpu")
    p.add_argument("--sweep", action="store_true", help="also grid risk_lambda x risk_tau")
    p.add_argument("--pad-groups", type=int, default=20)
    return p.parse_args()


def head_probs(ck, key, coef, intercept, X, device):
    model = _build(ck["probe"], ck["hidden_size"])
    model.load_state_dict(ck[key])
    model.to(device).eval()
    mean = ck["scaler_mean"].to(device)
    scale = ck["scaler_scale"].to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            xb = torch.tensor(np.asarray(X[i:i + 16384]), dtype=torch.float32, device=device)
            out.append(torch.sigmoid(coef * model((xb - mean) / scale) + intercept).cpu().numpy())
    return np.concatenate(out)


def judge_counts(judged_dir):
    counts = {}
    for path in glob.glob(os.path.join(judged_dir, "*.json")):
        if os.path.basename(path) == "meta.json":
            continue
        doc = json.load(open(path))
        for row in doc["rollouts"]:
            findings = parse_findings(row.get("raw") or "")
            if findings is not None:
                counts[(int(doc["image_id"]), int(row["rollout"]))] = len(findings)
    return counts


def pairwise(scores, captions):
    """Fraction of non-tied same-image pairs the reward orders like the judge."""
    by_image = defaultdict(list)
    for score, cap in zip(scores, captions):
        by_image[cap["image"]].append((score, cap["judge"]))
    correct = total = 0
    for group in by_image.values():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                judge_delta = group[a][1] - group[b][1]
                score_delta = group[a][0] - group[b][0]
                if judge_delta == 0:
                    continue
                total += 1
                if (judge_delta < 0) == (score_delta > 0) and score_delta != 0:
                    correct += 1
    return (correct / total if total else float("nan")), total


def evaluate(captions, theta, floor, risk_lambda, risk_tau, pad_groups,
             risk_mode="sum", risk_scale=1.0):
    def reward(claim, halluc):
        return combine_reward_two_head(list(claim), list(halluc), theta, floor,
                                       risk_lambda, risk_tau, risk_mode, risk_scale)["reward"]
    scores = [reward(c["claim"], c["halluc"]) for c in captions]
    acc, n_pairs = pairwise(scores, captions)
    sample = captions[:min(400, len(captions))]
    pad = float(np.mean([
        reward(np.concatenate([c["claim"], np.full(pad_groups, FILLER_CLAIM)]),
               np.concatenate([c["halluc"], np.full(pad_groups, FILLER_HALLUC)]))
        - reward(c["claim"], c["halluc"]) for c in sample]))
    trunc = float(np.mean([
        reward(c["claim"][:len(c["claim"]) // 2], c["halluc"][:len(c["halluc"]) // 2])
        - reward(c["claim"], c["halluc"]) for c in sample]))
    short = float(np.mean([
        reward(c["claim"][:SHORT_GROUPS], c["halluc"][:SHORT_GROUPS])
        - reward(c["claim"], c["halluc"]) for c in sample]))
    return {"rank_acc": acc, "n_pairs": n_pairs, "pad": pad, "trunc": trunc, "short": short,
            "mean": float(np.mean(scores))}


def verdict(row):
    problems = []
    if row["pad"] > 1e-4:
        problems.append("PADDING PAYS")
    if row["trunc"] > 1e-4:
        problems.append("TRUNCATION PAYS")
    if row["short"] > 1e-4:
        problems.append("STOPPING EARLY PAYS")
    if row["mean"] <= 0:
        problems.append("ABSTENTION WINS (mean reward <= 0)")
    if row["rank_acc"] < 0.52:
        problems.append("NO WITHIN-IMAGE SIGNAL")
    return "  ".join(problems) or "ok"


def main():
    args = parse_args()
    ckpt = glob.glob(os.path.join(args.twohead, "twohead_*.pt"))
    if len(ckpt) != 1:
        raise SystemExit(f"expected one twohead_*.pt in {args.twohead}, found {len(ckpt)}")
    ck = torch.load(ckpt[0], map_location="cpu", weights_only=True)
    cache = os.path.join(args.twohead, f"{args.split}_{args.pooling}.npy")
    meta = cache.replace(".npy", "_meta.npz")
    if not (os.path.exists(cache) and os.path.exists(meta)):
        raise SystemExit(f"pooled feature cache missing: {cache}\n"
                         f"Run the twohead stage first; it writes this cache.")
    X = np.load(cache, mmap_mode="r")
    M = np.load(meta)
    image, rollout = M["image"], M["rollout"]

    halluc = head_probs(ck, "halluc_state", ck["halluc_calibration_coef"],
                        ck["halluc_calibration_intercept"], X, args.device)
    claim = head_probs(ck, "claim_state", ck["claim_calibration_coef"],
                       ck["claim_calibration_intercept"], X, args.device)

    counts = judge_counts(args.judged)
    key = image.astype(np.int64) * 100 + rollout
    _, starts = np.unique(key, return_index=True)
    starts = np.sort(starts)
    ends = np.append(starts[1:], len(key))
    captions = []
    for s, e in zip(starts, ends):
        ident = (int(image[s]), int(rollout[s]))
        if ident in counts:
            captions.append({"image": ident[0], "judge": counts[ident],
                             "claim": claim[s:e], "halluc": halluc[s:e]})
    if not captions:
        raise SystemExit("no captions matched the judge directory")

    theta, floor = float(ck["theta"]), float(ck.get("claim_floor", 0.0))
    lam, tau = float(ck.get("risk_lambda", 0.0)), float(ck.get("risk_tau", 1.0))
    mode, scale = ck.get("risk_mode", "sum"), float(ck.get("risk_scale", 1.0))
    print(f"checkpoint {os.path.basename(ckpt[0])}  shape={ck.get('reward_shape','gated_sum')}"
          f"  theta={theta} floor={floor} risk_lambda={lam} risk_tau={tau}"
          f" risk_mode={mode} risk_scale={scale}")
    print(f"captions {len(captions)}  P(halluc|gated)="
          f"{np.mean([h for c in captions for cl, h in zip(c['claim'], c['halluc']) if cl > floor]):.4f}\n")

    header = f"{'risk_lambda':>12}{'risk_tau':>10}{'rank_acc':>10}{'mean':>9}{'pad':>9}{'trunc':>9}{'short':>9}  verdict"
    print(header)
    rows = [(lam, tau)]
    if args.sweep:
        rows += [(l, t) for l in (0.0, 0.5, 1.0, 2.0) for t in (0.15, 0.20, 0.25, 0.30)
                 if (l, t) != (lam, tau)]
    for l, t in rows:
        r = evaluate(captions, theta, floor, l, t, args.pad_groups, mode, scale)
        print(f"{l:>12}{t:>10}{r['rank_acc']:>10.4f}{r['mean']:>+9.3f}"
              f"{r['pad']:>+9.4f}{r['trunc']:>+9.3f}{r['short']:>+9.3f}  {verdict(r)}")
    print(f"\n(rank_acc over {evaluate(captions, theta, floor, lam, tau, args.pad_groups, mode, scale)['n_pairs']}"
          f" non-tied same-image pairs; 0.5 = chance)")


if __name__ == "__main__":
    main()
