"""Does the frozen COCO-trained GRPO reward rank sampled captions of one image the way the judge does --
on DOCCI images as well as on COCO?

Input: several captions sampled per image by the base model, cut to the GRPO budget (200 tokens = 40
five-token groups), and an independent judge run on exactly those captions. Each caption is scored as GRPO
scores it: the frozen base model reads it, the probe file's heads give per-group probabilities, and the
reward is prefix-matched within the image's group (src/rl/grpo_reward.py, as train_grpo.py
--length-control prefix). Over same-image pairs whose judge finding counts differ:

  agreement = share of pairs where the higher reward goes to the caption with fewer findings
              (reward ties count as misses, as in reward_rank_matched.py; 0.5 = chance)

for the full reward, for its object term alone (lambda = 0) and its risk term alone, on all such pairs and
on pairs of two full-budget (40-group) captions only. 95% intervals: bootstrap over images. Also how much of a
caption each term sees (gated groups, gate mass, risk mass) -- the object term's gate was trained on COCO
categories, so it may see less of a DOCCI caption.

    python src/eval/docci_reward_check.py --samples <rollouts dir> --judged <judge dir> \\
        --probe <store>/runs/<run>/reward/spiro_reward.pt --label docci --json out.json
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src", "rl"), os.path.join(ROOT, "src", "eval"),
                os.path.join(ROOT, "src", "train")]
from grpo_reward import FiveTokenRewardModel, combine_reward_two_head, prefix_matched_rewards  # noqa: E402
from validate_reward_shapes import judge_counts  # noqa: E402


def agreement(images, rewards, findings, keep):
    """Per-image (correct, total) over judge-untied pairs passing keep(i, j)."""
    out = {}
    for im, idx in images.items():
        c = t = 0
        for a, i in enumerate(idx):
            for j in idx[a + 1:]:
                if findings[i] == findings[j] or not keep(i, j):
                    continue
                t += 1
                c += (findings[i] < findings[j]) == (rewards[i] > rewards[j]) and rewards[i] != rewards[j]
        if t:
            out[im] = (c, t)
    return out


def summarise(per_image, boot=2000, seed=42):
    ims = sorted(per_image)
    c = np.array([per_image[i][0] for i in ims], float)
    t = np.array([per_image[i][1] for i in ims], float)
    rng = np.random.default_rng(seed)
    draws = [c[s].sum() / t[s].sum() for s in (rng.integers(0, len(ims), len(ims)) for _ in range(boot))]
    return {"agreement": float(c.sum() / t.sum()), "ci95": [float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5))], "pairs": int(t.sum()), "images": len(ims)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="rollouts dir, several captions per image")
    p.add_argument("--judged", required=True, help="judge dir for exactly those captions")
    p.add_argument("--probe", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--max-pixels", type=int, default=1003520)
    p.add_argument("--budget", type=int, default=40, help="GRPO completion budget in groups")
    p.add_argument("--images", type=int, default=0, help="random subset of images (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--label", default="")
    p.add_argument("--json", required=True)
    a = p.parse_args()

    docs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.samples, "[0-9]*.json")))]
    if a.images and a.images < len(docs):
        pick = np.random.default_rng(a.seed).choice(len(docs), a.images, replace=False)
        docs = [docs[i] for i in sorted(pick)]
    counts = judge_counts(a.judged)
    rm = FiveTokenRewardModel(a.probe, device=a.device, model_id=a.model, max_pixels=a.max_pixels or None)
    P = rm.probe
    shape = (P["theta"], P["claim_floor"], P["risk_lambda"], P["risk_tau"], P["risk_mode"], P["risk_scale"])
    full = lambda c, h, r=None: combine_reward_two_head(c, h, *shape, risk_probabilities=r)["reward"]
    obj = lambda c, h, r=None: combine_reward_two_head(c, h, *shape[:2], 0.0, *shape[3:])["reward"]
    risk = lambda c, h, r=None: -sum(max(0.0, x - P["risk_tau"]) for x in (h if r is None else r))

    rows = []
    for d in docs:
        rolls = [r for r in d["rollouts"] if (int(d["image_id"]), int(r["rollout"])) in counts]
        if len(rolls) < 2:
            continue
        scored = rm.score_batch([d["path"]] * len(rolls), [r["text"] for r in rolls])
        entries = [(s["claim_probabilities"][:a.budget], s["group_probabilities"][:a.budget],
                    None if s["risk_probabilities"] is None else s["risk_probabilities"][:a.budget])
                   for s in scored]
        rewards = {name: prefix_matched_rewards(entries, fn) for name, fn in
                   (("full", full), ("object", obj), ("risk", risk))}
        for k, (r, (c, h, rk)) in enumerate(zip(rolls, entries)):
            gate = [max(0.0, x - P["claim_floor"]) for x in c]
            rows.append({"image": int(d["image_id"]), "rollout": int(r["rollout"]),
                         "findings": counts[(int(d["image_id"]), int(r["rollout"]))], "groups": len(h),
                         "gated_groups": sum(g > 0 for g in gate), "gate_mass": float(sum(gate)),
                         "halluc_on_gated": float(np.average(h, weights=gate)) if sum(gate) else None,
                         "risk_mass": float(sum(max(0.0, x - P["risk_tau"]) for x in (h if rk is None else rk))),
                         **{f"r_{n}": v[k] for n, v in rewards.items()}})
    images = defaultdict(list)
    for i, r in enumerate(rows):
        images[r["image"]].append(i)
    findings = [r["findings"] for r in rows]
    full_len = lambda i, j: rows[i]["groups"] == rows[j]["groups"] == a.budget
    out = {"label": a.label, "samples": a.samples, "judged": a.judged, "probe": a.probe, "shape": shape,
           "captions": len(rows), "images": len(images),
           "mean": {k: float(np.mean([r[k] for r in rows])) for k in
                    ("findings", "groups", "gated_groups", "gate_mass", "risk_mass")},
           "mean_halluc_on_gated": float(np.mean([r["halluc_on_gated"] for r in rows
                                                  if r["halluc_on_gated"] is not None])),
           "share_groups_gated": sum(r["gated_groups"] for r in rows) / sum(r["groups"] for r in rows),
           "agreement": {}}
    for name in ("full", "object", "risk"):
        s = [r[f"r_{name}"] for r in rows]
        out["agreement"][name] = summarise(agreement(images, s, findings, lambda i, j: True), seed=a.seed)
        out["agreement"][name + "_fullbudget_pairs"] = summarise(
            agreement(images, s, findings, full_len), seed=a.seed)
    shorter = [-r["groups"] for r in rows]
    out["agreement"]["shorter_wins"] = summarise(agreement(images, shorter, findings, lambda i, j: True), seed=a.seed)
    with open(a.json, "w") as f:
        json.dump({"summary": out, "rows": rows}, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
