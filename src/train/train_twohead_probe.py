"""Train the two-head probe that the GRPO reward consumes.

``train_probes.py`` trains ONE head -- P(this group is a hallucination) -- and the reward built
on it is ``mean(1 - halluc)``, which pays for padding and for abstention alike. The two-head
probe adds a second calibrated head, P(this group is a specific visual claim), so the reward
can gate::

    gate_i = max(0, claim_i - claim_floor)      reward = sum_i gate_i * (theta - halluc_i)

Filler scores claim below the floor and contributes EXACTLY zero, so padding cannot inflate the
reward, while dropping a correct claim forfeits a positive term. See ``src/rl/grpo_reward.py``.

The claim head only works on DEDUP labels from ``dedup_claim_labels.py``. Trained on plain
"mentions a COCO category", it separated a first mention from a restatement at AUROC 0.5047 --
chance -- and scored restatements higher, so the reward paid ~8x for restating a caption. Here
the positives are ``coco_first`` and the restatements come back as HARD NEGATIVES at
``--repeat-weight``, which is what moves first-vs-repeat AUROC to ~0.93.

COCO categories enter only through those offline labels. They never enter the reward.

Groups are pooled the way the live reward pools them (``--pooling mean`` averages a group's
token states; ``last`` takes the final one). The pooled features are cached to --cache-dir, so
a second run over the same split costs seconds instead of re-reading the activation store.

Outputs in --outdir:
  twohead_<probe>_layer<layer>.pt   the two_head_probe_v1 checkpoint the reward loads
  twohead_results.json              metrics, including the first-vs-repeat diagnostic

    python src/train/train_twohead_probe.py \\
        --train-rundir  $PROBE_STORE/runs/<run>/rollouts/probe_train \\
        --train-labels  $PROBE_STORE/runs/<run>/labels/probe_train \\
        --train-dedup   $PROBE_STORE/runs/<run>/dedup/probe_train \\
        --test-rundir   ... --test-labels ... --test-dedup ... \\
        --layer 27 --probe mlp --pooling mean --outdir $PROBE_STORE/runs/<run>/twohead
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from rollout_data import Rollouts, activation_source, validate_activation_source
from train_probes import LinearProbe, MLPProbe, expected_calibration_error


SEED = 42


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-rundir", required=True)
    p.add_argument("--train-labels", required=True, help="judge_labels.py output for the train split")
    p.add_argument("--train-dedup", required=True, help="dedup_claim_labels.py output directory")
    p.add_argument("--test-rundir", required=True)
    p.add_argument("--test-labels", required=True)
    p.add_argument("--test-dedup", required=True)
    p.add_argument("--train-split", default="", help="dedup filename prefix; default: rundir basename")
    p.add_argument("--test-split", default="")
    p.add_argument("--outdir", required=True)
    p.add_argument("--cache-dir", default="", help="where pooled features are cached; default --outdir")

    p.add_argument("--layer", type=int, default=27, help="single layer; the reward early-exits here")
    p.add_argument("--probe", default="mlp", choices=["logreg", "mlp"])
    p.add_argument("--pooling", default="mean", choices=["mean", "last"],
                   help="mean averages a group's token states, matching grpo_reward.py")

    p.add_argument("--theta", type=float, default=0.5,
                   help="break-even hallucination probability written into the checkpoint")
    p.add_argument("--claim-floor", type=float, default=0.35,
                   help="gate threshold written into the checkpoint; filler must fall below it")
    p.add_argument("--repeat-weight", type=float, default=10.0,
                   help="sample weight on restatement hard negatives in the claim head")
    p.add_argument("--risk-lambda", type=float, default=0.0,
                   help="weight on the whole-caption risk term written into the checkpoint. "
                        "0 (default) reproduces the PUBLISHED Qwen reward exactly. Raise it "
                        "when the gated sum alone does not rank -- see the docstring and "
                        "tests/test_reward_shapes.py")
    p.add_argument("--risk-tau", type=float, default=1.0,
                   help="hinge for the risk term; groups below it pay nothing, which is what "
                        "keeps padding worthless. Ignored when --risk-lambda is 0")
    p.add_argument("--risk-mode", default="sum", choices=["sum", "mean"],
                   help="sum (default) charges total risk, which is partly a length penalty; mean "
                        "charges it as a rate, which is length-neutral but dilutable. See "
                        "combine_reward_two_head")
    p.add_argument("--risk-scale", type=float, default=1.0,
                   help="mean mode only: multiplies the rate so lambda keeps its sum-mode scale; "
                        "set it to a typical caption length in groups")

    p.add_argument("--calib-fraction", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=0, help="0 uses the architecture default")
    p.add_argument("--logreg-epochs", type=int, default=20)
    p.add_argument("--mlp-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def build(architecture, dim):
    return LinearProbe(dim) if architecture == "logreg" else MLPProbe(dim)


def pool_split(rollouts, layer_index, pooling, cache_path):
    """Pooled group features plus their image/rollout ids, in flat group order.

    The flat order is rollouts in ``Rollouts`` order, groups in caption order -- exactly the
    order ``dedup_claim_labels.py`` writes its arrays in, so the two align by construction.
    """
    meta_path = cache_path.replace(".npy", "_meta.npz")
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        meta = np.load(meta_path)
        features = np.load(cache_path, mmap_mode="r")
        print(f"  cached features {features.shape} <- {cache_path}", flush=True)
        return features, meta["image"], meta["rollout"], meta["judge_count"]

    chunks, image, rollout, judge_count = [], [], [], []
    for i, row in enumerate(rollouts.rows, 1):
        groups = row["five_token_groups"]
        if not groups:
            continue
        acts = rollouts.acts(i - 1)[:, layer_index]
        if pooling == "mean":
            vectors = torch.stack([acts[g["token_start"]:g["token_end"]].float().mean(0)
                                   for g in groups])
        else:
            vectors = acts[[g["representation_token"] for g in groups]].float()
        chunks.append(vectors.numpy().astype(np.float16))
        n = len(groups)
        image.append(np.full(n, row["image_id"], dtype=np.int64))
        rollout.append(np.full(n, row["rollout"], dtype=np.int16))
        judge_count.append(np.full(n, row["judge_count"], dtype=np.int16))
        if i % 1000 == 0 or i == len(rollouts.rows):
            print(f"  pooled {i}/{len(rollouts.rows)} rollouts", flush=True)

    features = np.concatenate(chunks)
    image, rollout = np.concatenate(image), np.concatenate(rollout)
    judge_count = np.concatenate(judge_count)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, features)
    np.savez(meta_path, image=image, rollout=rollout, judge_count=judge_count)
    print(f"  pooled features {features.shape} -> {cache_path}", flush=True)
    return features, image, rollout, judge_count


def group_labels(rollouts):
    """Flat hallucination labels, in the same order as pool_split."""
    return np.concatenate([np.asarray([g["label"] for g in row["five_token_groups"]],
                                      dtype=np.uint8)
                           for row in rollouts.rows if row["five_token_groups"]])


def dedup_labels(dedup_dir, split, n_groups):
    """coco_first / repeat arrays, checked against the group count they must align with."""
    first = np.load(os.path.join(dedup_dir, f"{split}_coco_first.npy"))
    repeat = np.load(os.path.join(dedup_dir, f"{split}_repeat.npy"))
    if len(first) != n_groups or len(repeat) != n_groups:
        raise SystemExit(
            f"dedup labels in {dedup_dir} cover {len(first)} groups but the rollouts have "
            f"{n_groups}. They must be rebuilt from the SAME rundir and judgedir:\n"
            f"  python src/train/dedup_claim_labels.py --rundir ... --judgedir ... "
            f"--outdir {dedup_dir}")
    return first, repeat


def fit_head(dim, architecture, X, y, weight, mean, scale, epochs, args):
    """Class-balanced BCE with per-sample weights, so hard negatives can outweigh the rest."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device(args.device)
    model = build(architecture, dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    positives = int(y.sum())
    pos_weight = torch.tensor([(len(y) - positives) / max(1, positives)],
                              dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float32, device=device)
    order = np.arange(len(y))

    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            xb = torch.tensor(X[idx], dtype=torch.float32, device=device)
            xb = (xb - mean_t) / scale_t
            yb = torch.tensor(y[idx], dtype=torch.float32, device=device)
            wb = torch.tensor(weight[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = (loss_fn(model(xb), yb) * wb).sum() / wb.sum()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"    epoch {epoch + 1:02d}/{epochs} loss={total / len(y):.5f}", flush=True)
    return model


def head_logits(model, X, mean, scale, device, batch_size):
    model.eval()
    out = []
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            out.append(model((xb - mean_t) / scale_t).cpu().numpy())
    return np.concatenate(out)


def calibrate(calib_logits, calib_y):
    if np.unique(calib_y).size != 2:
        raise RuntimeError("calibration split must contain both classes")
    model = LogisticRegression(C=1e6, solver="lbfgs", random_state=SEED)
    model.fit(calib_logits.reshape(-1, 1), calib_y)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def probability(logit, coef, intercept):
    return 1.0 / (1.0 + np.exp(-(coef * logit + intercept)))


def head_metrics(y, prob):
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "ece_15": float(expected_calibration_error(y, prob)),
    }


def main():
    args = parse_args()
    if not 0 < args.calib_fraction < 0.5:
        raise SystemExit("--calib-fraction must be between 0 and 0.5")
    if args.repeat_weight < 1:
        raise SystemExit("--repeat-weight must be >= 1; below 1 the exploit comes back")
    os.makedirs(args.outdir, exist_ok=True)
    cache_dir = args.cache_dir or args.outdir
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.empty(1, device=device)

    train_split = args.train_split or os.path.basename(os.path.normpath(args.train_rundir))
    test_split = args.test_split or os.path.basename(os.path.normpath(args.test_rundir))

    print("loading labelled rollouts", flush=True)
    train_r = Rollouts(args.train_rundir, judgedir=args.train_labels)
    test_r = Rollouts(args.test_rundir, judgedir=args.test_labels)
    source = activation_source(train_r.meta)
    validate_activation_source(source, test_r.meta, "test rollout run")
    if train_r.group_size != test_r.group_size:
        raise SystemExit(f"group_size differs: {train_r.group_size} vs {test_r.group_size}")
    if args.layer not in train_r.layers:
        raise SystemExit(f"layer {args.layer} not in activations; available={train_r.layers}")
    layer_index = train_r.layers.index(args.layer)
    overlap = set(train_r.by_image()) & set(test_r.by_image())
    if overlap:
        raise SystemExit(f"train/test image leakage: {len(overlap)} shared image ids")

    print(f"pooling ({args.pooling}) layer {args.layer}", flush=True)
    Xtr, img_tr, _, _ = pool_split(train_r, layer_index, args.pooling,
                                   os.path.join(cache_dir, f"{train_split}_{args.pooling}.npy"))
    Xte, _, _, _ = pool_split(test_r, layer_index, args.pooling,
                              os.path.join(cache_dir, f"{test_split}_{args.pooling}.npy"))
    if Xtr.ndim != 2 or Xte.ndim != 2:
        raise SystemExit(f"pooled features must be 2-D, got {Xtr.shape} and {Xte.shape}")

    yh_tr, yh_te = group_labels(train_r), group_labels(test_r)
    first_tr, repeat_tr = dedup_labels(args.train_dedup, train_split, len(Xtr))
    first_te, repeat_te = dedup_labels(args.test_dedup, test_split, len(Xte))

    # Claim target: first mentions are positive, restatements are HARD negatives, everything
    # else is an ordinary negative. Weighting the restatements is what teaches the head the
    # difference; without it a repeat looks like a claim and the reward pays for padding.
    yc_tr = first_tr.astype(np.uint8)
    wc_tr = np.where(repeat_tr, args.repeat_weight, 1.0).astype(np.float32)
    yc_te = first_te.astype(np.uint8)

    images = np.array(sorted(set(img_tr.tolist())))
    rng = np.random.default_rng(SEED)
    shuffled = images[rng.permutation(len(images))]
    n_calib = max(1, round(len(shuffled) * args.calib_fraction))
    calib_images = set(shuffled[:n_calib].tolist())
    calib_mask = np.isin(img_tr, list(calib_images))
    fit_mask = ~calib_mask
    if not fit_mask.any():
        raise SystemExit("not enough training images after the calibration split")
    print(f"groups: fit={fit_mask.sum()} calibration={calib_mask.sum()} test={len(Xte)}; "
          f"halluc={yh_tr.mean():.2%} first={first_tr.mean():.2%} repeat={repeat_tr.mean():.2%}",
          flush=True)

    scaler = StandardScaler().fit(Xtr[fit_mask])
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    scale[scale == 0] = 1.0

    epochs = args.epochs or (args.logreg_epochs if args.probe == "logreg" else args.mlp_epochs)
    dim = Xtr.shape[1]
    heads, results = {}, {}
    for name, y, w in (("halluc", yh_tr, np.ones(len(yh_tr), dtype=np.float32)),
                       ("claim", yc_tr, wc_tr)):
        print(f"\n{name} head ({args.probe}, layer {args.layer})", flush=True)
        model = fit_head(dim, args.probe, Xtr[fit_mask], y[fit_mask], w[fit_mask],
                         mean, scale, epochs, args)
        coef, intercept = calibrate(
            head_logits(model, Xtr[calib_mask], mean, scale, device, args.batch_size),
            y[calib_mask])
        test_logits = head_logits(model, Xte, mean, scale, device, args.batch_size)
        prob = probability(test_logits, coef, intercept)
        heads[name] = {"model": model, "coef": coef, "intercept": intercept, "prob": prob}
        results[name] = head_metrics(yh_te if name == "halluc" else yc_te, prob)
        print("  " + " ".join(f"{k}={results[name][k]:.4f}"
                              for k in ("auroc", "average_precision", "brier", "ece_15")),
              flush=True)

    # The diagnostic that decides whether the reward is exploitable: among groups that mention
    # a COCO category at all, can the claim head tell a first mention from a restatement?
    # 0.5047 was the broken version; the dedup target should land near 0.93.
    mention = first_te | repeat_te
    first_vs_repeat = float(roc_auc_score(first_te[mention], heads["claim"]["prob"][mention]))
    results["first_vs_repeat_auroc"] = first_vs_repeat
    results["mean_claim_first"] = float(heads["claim"]["prob"][first_te].mean())
    results["mean_claim_repeat"] = float(heads["claim"]["prob"][repeat_te].mean())
    print(f"\nfirst-vs-repeat AUROC {first_vs_repeat:.4f}  "
          f"(claim on first {results['mean_claim_first']:.4f} vs "
          f"repeat {results['mean_claim_repeat']:.4f})", flush=True)
    if first_vs_repeat < 0.75:
        print("WARNING: the claim head cannot separate a first mention from a restatement. "
              "The reward built on it will pay for padding; raise --repeat-weight.", flush=True)

    checkpoint = {
        "format": "two_head_probe_v1",
        "probe": args.probe,
        "layer": args.layer,
        "group_size": train_r.group_size,
        "pooling": args.pooling,
        "theta": args.theta,
        "claim_floor": args.claim_floor,
        "risk_lambda": args.risk_lambda,
        "risk_tau": args.risk_tau,
        "risk_mode": args.risk_mode,
        "risk_scale": args.risk_scale,
        "reward_shape": "gated_sum" if args.risk_lambda == 0 else
                        "gated_sum_minus_risk" if args.risk_mode == "sum" else "gated_sum_minus_risk_rate",
        "hidden_size": int(dim),
        "halluc_state": {k: v.detach().cpu() for k, v in heads["halluc"]["model"].state_dict().items()},
        "claim_state": {k: v.detach().cpu() for k, v in heads["claim"]["model"].state_dict().items()},
        "scaler_mean": torch.from_numpy(mean),
        "scaler_scale": torch.from_numpy(scale),
        "halluc_calibration_coef": heads["halluc"]["coef"],
        "halluc_calibration_intercept": heads["halluc"]["intercept"],
        "claim_calibration_coef": heads["claim"]["coef"],
        "claim_calibration_intercept": heads["claim"]["intercept"],
        "claim_target": f"coco_first; repeats as hard negatives (weight {args.repeat_weight:g})",
        "activation_source": source,
        "seed": SEED,
    }
    path = os.path.join(args.outdir, f"twohead_{args.probe}_layer{args.layer}.pt")
    torch.save(checkpoint, path)
    json.dump({"results": results, "layer": args.layer, "probe": args.probe,
               "pooling": args.pooling, "theta": args.theta, "claim_floor": args.claim_floor,
               "risk_lambda": args.risk_lambda, "risk_tau": args.risk_tau,
               "risk_mode": args.risk_mode, "risk_scale": args.risk_scale,
               "repeat_weight": args.repeat_weight, "epochs": epochs, "seed": SEED,
               "checkpoint": path, "args": vars(args)},
              open(os.path.join(args.outdir, "twohead_results.json"), "w"), indent=2)
    print(f"\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
