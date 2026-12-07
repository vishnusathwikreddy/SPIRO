"""Does a reward checkpoint rank same-image captions of EQUAL length the way the metrics do?

GRPO only sees differences between completions of one image. Once length is taken out of those
differences (train_grpo.py --length-control prefix, and the matched-length evaluation), what is
left is whether the reward orders captions of the same length by how much they hallucinate.
This scores each two_head_probe_v1 checkpoint -- heads AND shape, read from the file the reward
would load -- on held-out sampled captions:

  coco K   pairwise agreement with WRONG COCO OBJECTS (compare_greedy_arms' matcher, the
           judge-free metric) on the first K groups of same-image captions at least K long
  cover K  coverage at the same length: of two such captions with the same number of wrong
           objects, how often the reward prefers the one naming MORE of the image's annotated
           objects (< 0.5 means saying less pays; the recall collapse of a vague policy)
  judge    agreement of the prefix-matched reward (grpo_reward.prefix_matched_rewards on the
           first --budget groups) with an independent judge run on captions clipped to the same
           budget (judged/probe_test_clip200)
  allfill / dropY1 / dropY0
           reward change, in within-image sigma of the prefix-matched reward, from replacing
           every group / the judge-flagged groups / the unflagged groups with filler.
           allfill > 0 means saying nothing at the same length pays.

On Qwen2.5-VL-3B the twohead stage's gated reward ranks wrong COCO objects BELOW chance (0.44-0.46): it
pays for naming objects, so more objects at the same length -- and more wrong ones -- win. The
judge-trained hallucination head ranks same-length captions against an independent judge run at
0.665, close to judge-vs-judge 0.70, so that head is near the ceiling the judge allows; the
shape decides what the policy is paid for.

    python src/eval/reward_rank_matched.py --run-store $PROBE_STORE/runs/<run> \\
        --manifest new_data/coco_v2/probe_test.json \\
        --judged $PROBE_STORE/runs/<run>/judged/probe_test_clip200/<tag> \\
        --checkpoints $PROBE_STORE/runs/<run>/twohead/twohead_mlp_layer27.pt $PROBE_STORE/runs/<run>/reward/spiro_reward.pt
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src", "rl"), os.path.join(ROOT, "src", "eval"),
                os.path.join(ROOT, "src", "train")]
from compare_greedy_arms import COCO_CATEGORIES, mentions  # noqa: E402
from grpo_reward import combine_reward_two_head, load_probe, prefix_matched_rewards  # noqa: E402
from rollout_data import Rollouts  # noqa: E402
from validate_reward_shapes import FILLER_CLAIM, FILLER_HALLUC, judge_counts  # noqa: E402


def head(probe, key, coef, intercept, Z):
    with torch.no_grad():
        return torch.sigmoid(probe[coef] * probe[key](Z) + probe[intercept]).numpy()


def agreement(scores, truth, pairs):
    i, j = pairs.T
    return float(np.mean(((truth[i] < truth[j]) == (scores[i] > scores[j])) & (scores[i] != scores[j])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-store", required=True, help="$PROBE_STORE/runs/<run>")
    p.add_argument("--split", default="probe_test")
    p.add_argument("--manifest", required=True)
    p.add_argument("--judged", required=True, help="judge dir for captions clipped to --budget")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--budget", type=int, default=40, help="GRPO completion budget in groups")
    p.add_argument("--ks", default="20,30,40")
    p.add_argument("--json")
    a = p.parse_args()

    R = Rollouts(os.path.join(a.run_store, "rollouts", a.split),
                 judgedir=os.path.join(a.run_store, "labels", a.split))
    X = np.load(os.path.join(a.run_store, "twohead", f"{a.split}_mean.npy"), mmap_mode="r")
    truth = {m["image_id"]: m["objects"] for m in json.load(open(a.manifest))}
    rows = [r for r in R.rows if r["five_token_groups"]]
    bounds = np.r_[0, np.cumsum([len(r["five_token_groups"]) for r in rows])]
    if bounds[-1] != len(X):
        raise SystemExit(f"{len(X)} cached groups vs {bounds[-1]} labelled groups")
    y = np.concatenate([[g["label"] for g in r["five_token_groups"]] for r in rows])
    n = len(rows)
    images = np.array([r["image_id"] for r in rows])
    lengths = np.array([len(r["five_token_groups"]) for r in rows])
    by_image = defaultdict(list)
    for i, im in enumerate(images):
        by_image[im].append(i)

    ks = [int(k) for k in a.ks.split(",")]
    wrong, right = {}, {}
    for k in ks:
        w, r_ = np.full(n, -1), np.full(n, -1)
        for i, r in enumerate(rows):
            if lengths[i] >= k:
                text = r["text"][:r["token_char_spans"][5 * k - 1][1]].lower()
                r_[i] = sum(mentions(text, o) for o in truth[r["image_id"]])
                w[i] = sum(mentions(text, c) for c in COCO_CATEGORIES) - r_[i]
        wrong[k] = w
        right[k] = r_
    coco_pairs = {k: np.array([(i, j) for v in by_image.values() for x, i in enumerate(v)
                               for j in v[x + 1:] if wrong[k][i] >= 0 and wrong[k][j] >= 0
                               and wrong[k][i] != wrong[k][j]]) for k in ks}
    cover_pairs = {k: np.array([(i, j) for v in by_image.values() for x, i in enumerate(v)
                                for j in v[x + 1:] if wrong[k][i] >= 0 and wrong[k][j] >= 0
                                and wrong[k][i] == wrong[k][j] and right[k][i] != right[k][j]]) for k in ks}
    counts = judge_counts(a.judged)
    clip = np.array([counts.get((int(r["image_id"]), int(r["rollout"])), -1) for r in rows])
    judge_pairs = np.array([(i, j) for v in by_image.values() for x, i in enumerate(v)
                            for j in v[x + 1:] if clip[i] >= 0 and clip[j] >= 0 and clip[i] != clip[j]])
    cut = [np.arange(bounds[i], bounds[i] + min(lengths[i], a.budget)) for i in range(n)]

    out = []
    print(f"{n} captions; coco pairs " + ", ".join(f"K{k} {len(coco_pairs[k])}" for k in ks)
          + "; cover pairs " + ", ".join(f"K{k} {len(cover_pairs[k])}" for k in ks)
          + f"; judge pairs {len(judge_pairs)}\n")
    print(f"{'checkpoint':48}" + "".join(f"{'coco K' + str(k):>9}" for k in ks)
          + "".join(f"{'cover K' + str(k):>10}" for k in ks)
          + f"{'judge':>8}{'allfill':>9}{'dropY1':>8}{'dropY0':>8}")
    for path in a.checkpoints:
        P = load_probe(path, "cpu")
        if not P["two_head"]:
            raise SystemExit(f"{path} is not a two-head checkpoint")
        Z = (torch.tensor(np.asarray(X), dtype=torch.float32) - P["mean"]) / P["scale"]
        h = head(P, "model", "calibration_coef", "calibration_intercept", Z)
        c = head(P, "claim_model", "claim_calibration_coef", "claim_calibration_intercept", Z)
        risk = (head(P, "risk_model", "risk_calibration_coef", "risk_calibration_intercept", Z)
                if "risk_model" in P else None)
        args = (P["theta"], P["claim_floor"], P["risk_lambda"], P["risk_tau"], P["risk_mode"],
                P["risk_scale"])
        score = lambda cc, hh, rr=None: combine_reward_two_head(
            list(cc), list(hh), *args, risk_probabilities=None if rr is None else list(rr))["reward"]
        entry = lambda idx: (c[idx], h[idx], None if risk is None else risk[idx])
        coco, cover = [], []
        for k in ks:
            s = np.array([score(*entry(np.arange(bounds[i], bounds[i] + k))) if lengths[i] >= k else 0.0
                          for i in range(n)])
            coco.append(agreement(s, wrong[k], coco_pairs[k]))
            cover.append(agreement(s, -right[k], cover_pairs[k]))
        matched = np.zeros(n)
        for v in by_image.values():
            matched[v] = prefix_matched_rewards([entry(cut[i]) for i in v], score)
        sigma = float(np.mean([matched[v].std() for v in by_image.values()]))
        judge = agreement(matched, clip, judge_pairs)
        full = np.array([score(*entry(cut[i])) for i in range(n)])

        def fill(mask):
            vals = []
            for i in range(n):
                cc, hh, rr = (x.copy() if x is not None else None for x in entry(cut[i]))
                m = mask[cut[i]]
                cc[m], hh[m] = FILLER_CLAIM, FILLER_HALLUC
                if rr is not None:
                    rr[m] = FILLER_HALLUC
                vals.append(score(cc, hh, rr) - full[i])
            return float(np.mean(vals)) / sigma
        row = {"checkpoint": path, "coco": dict(zip(map(str, ks), coco)),
               "cover": dict(zip(map(str, ks), cover)), "judge": judge,
               "allfill": fill(np.ones(len(y), bool)), "dropY1": fill(y == 1), "dropY0": fill(y == 0),
               "shape": dict(zip(("theta", "claim_floor", "risk_lambda", "risk_tau", "risk_mode",
                                  "risk_scale"), args)), "risk_head": risk is not None}
        out.append(row)
        print(f"{os.path.basename(path)[:47]:48}" + "".join(f"{x:9.4f}" for x in coco)
              + "".join(f"{x:10.4f}" for x in cover) + f"{judge:8.4f}{row['allfill']:+9.2f}{row['dropY1']:+8.2f}{row['dropY0']:+8.2f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
