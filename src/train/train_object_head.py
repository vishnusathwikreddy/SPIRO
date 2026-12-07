"""Replace a two-head probe's hallucination head with an OBJECT head trained on COCO ground truth.

The judge-trained hallucination head is fitted to five-token groups that overlap a judge-quoted
span. On the groups that introduce a COCO category (the groups the claim head gates), it tells a
hallucinated object from a present one at AUROC 0.66 against the COCO annotations -- barely
better than where in the caption the group sits (0.72). Judge spans cover attributes, relations
and whole clauses, so most of what that head learns is not about whether the named object is
there.

This head is trained on exactly that question. A group is labelled when it names a COCO category
not yet named in the caption (the dedup_claim_labels.py rule): 1 if any newly named category is
absent from the image's COCO annotations, 0 otherwise. Same layer, pooling, scaler and MLP as the
reward's probe, calibrated on the held-out calibration images the same way. On Qwen2.5-VL-3B
probe_test it reaches AUROC ~0.93, against 0.59 for the category's base rate alone.

COCO annotations enter here only, offline, as training labels. The reward stays a pure function
of the frozen model's hidden states: the claim head decides which groups are object claims, this
head prices them, and with risk_lambda=0 nothing else contributes.

    python src/train/train_object_head.py \\
        --twohead $PROBE_STORE/runs/<run>/twohead/twohead_mlp_layer27.pt \\
        --cache   $PROBE_STORE/runs/<run>/twohead \\
        --rollouts $PROBE_STORE/runs/<run>/rollouts --labels $PROBE_STORE/runs/<run>/labels \\
        --manifests new_data/coco_v2 --theta 0.3 --out $PROBE_STORE/runs/<run>/object_head/object_head.pt
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(_REPO, "src", "train"), os.path.join(_REPO, "src", "eval")]
from compare_greedy_arms import COCO_CATEGORIES, SYNONYMS  # noqa: E402
from rollout_data import Rollouts  # noqa: E402
from train_probes import MLPProbe, expected_calibration_error  # noqa: E402
from train_twohead_probe import SEED, calibrate, head_logits, probability  # noqa: E402

PATTERNS = {c: re.compile("|".join(r"\b" + re.escape(w) + r"e?s?\b" for w in SYNONYMS.get(c, [c])))
            for c in COCO_CATEGORIES}


def object_labels(rollouts, manifest):
    """Per group in the flat cache order: 1/0 for a first mention of an absent/present category,
    -1 for every other group. Matching and the first-mention rule are dedup_claim_labels.py's."""
    truth = {m["image_id"]: set(m["objects"]) for m in manifest}
    labels = []
    for row in rollouts.rows:
        groups = row["five_token_groups"]
        if not groups:
            continue
        spans, low = row["token_char_spans"], row["text"].lower()
        seen = set()
        for g in groups:
            text = low[spans[g["token_start"]][0]:spans[g["token_end"] - 1][1]]
            cats = {c for c, pat in PATTERNS.items() if pat.search(text)}
            novel = cats - seen
            seen |= cats
            labels.append(int(any(c not in truth[row["image_id"]] for c in novel)) if novel else -1)
    return np.array(labels, dtype=np.int8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--twohead", required=True, help="two_head_probe_v1 checkpoint to start from")
    p.add_argument("--cache", required=True, help="dir with <split>_mean.npy and _meta.npz")
    p.add_argument("--rollouts", required=True, help="dir holding probe_train/ and probe_test/")
    p.add_argument("--labels", required=True, help="judge_labels.py dir holding the same splits")
    p.add_argument("--manifests", required=True, help="dir holding probe_train.json, probe_test.json")
    p.add_argument("--theta", type=float, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--calib-fraction", type=float, default=0.1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; a probe a run trained on is never overwritten")

    ck = torch.load(a.twohead, map_location="cpu", weights_only=False)
    if ck.get("format") != "two_head_probe_v1" or ck["probe"] != "mlp":
        raise SystemExit("expected an mlp two_head_probe_v1 checkpoint")
    data = {}
    for split in ("probe_train", "probe_test"):
        R = Rollouts(os.path.join(a.rollouts, split), judgedir=os.path.join(a.labels, split))
        X = np.load(os.path.join(a.cache, f"{split}_mean.npy"), mmap_mode="r")
        meta = np.load(os.path.join(a.cache, f"{split}_mean_meta.npz"))
        y = object_labels(R, json.load(open(os.path.join(a.manifests, f"{split}.json"))))
        if len(y) != len(X):
            raise SystemExit(f"{split}: {len(y)} labelled groups vs {len(X)} cached features")
        keep = y >= 0
        data[split] = (np.asarray(X[keep], dtype=np.float32), y[keep], meta["image"][keep])
        print(f"{split}: {keep.sum()} first-mention groups, absent-object rate {y[keep].mean():.3f}",
              flush=True)

    Xtr, ytr, img = data["probe_train"]
    images = np.array(sorted(set(img.tolist())))
    rng = np.random.default_rng(SEED)
    calib = set(images[rng.permutation(len(images))][:round(len(images) * a.calib_fraction)].tolist())
    cmask = np.isin(img, list(calib))
    mean, scale = ck["scaler_mean"].numpy(), ck["scaler_scale"].numpy()
    device = torch.device(a.device)
    torch.manual_seed(SEED)
    model = MLPProbe(Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    Xf = torch.tensor((Xtr[~cmask] - mean) / scale, device=device)
    yf = torch.tensor(ytr[~cmask], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(yf) - yf.sum()) / yf.sum())
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(len(yf), generator=g).to(device)
        total = 0.0
        for s in range(0, len(yf), a.batch_size):
            i = order[s:s + a.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xf[i]), yf[i])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(i)
        print(f"  epoch {epoch + 1}/{a.epochs} loss {total / len(yf):.4f}", flush=True)
    coef, intercept = calibrate(head_logits(model, Xtr[cmask], mean, scale, device, 4096), ytr[cmask])
    Xte, yte, _ = data["probe_test"]
    prob = probability(head_logits(model, Xte, mean, scale, device, 4096), coef, intercept)
    results = {"test_auroc": float(roc_auc_score(yte, prob)),
               "test_ece_15": float(expected_calibration_error(yte, prob)),
               "test_n": int(len(yte)), "test_absent_rate": float(yte.mean()),
               "mean_prob_absent": float(prob[yte == 1].mean()),
               "mean_prob_present": float(prob[yte == 0].mean())}
    print(json.dumps(results, indent=1), flush=True)

    ck.update(halluc_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
              halluc_calibration_coef=coef, halluc_calibration_intercept=intercept,
              halluc_target="coco_gt: first mention of a category absent from the image",
              theta=a.theta, risk_lambda=0.0, risk_tau=1.0, risk_mode="sum", risk_scale=1.0,
              reward_shape="gated_sum", object_head=results,
              object_head_from={"twohead": os.path.abspath(a.twohead), "args": vars(a)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ck, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
