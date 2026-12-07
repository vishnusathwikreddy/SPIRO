"""Train calibrated linear and MLP probes on five-token hallucination units.

The labels are produced by ``judge_labels.py``: each complete, non-overlapping group
of five generated tokens is represented by the fifth token's hidden state and is
positive when any token in the group overlaps a judge finding.

Splits are always by image.  The training run is divided into fit/calibration images;
the separate test run is touched only for final metrics.  Both probes are trained with
class-balanced BCE, so their raw sigmoid values are *not* probabilities.  A scalar
Platt calibrator fitted on calibration-image logits turns them into confidence scores.

Outputs in --outdir:
  <probe>_layer<layer>.pt   model, feature scaler, and calibrator
  results.json             machine-readable metrics for every probe/layer
  results.txt              compact comparison table

Example:
  python src/train/train_probes.py \
    --train-rundir <store>/runs/<run>/rollouts/probe_train --train-labels <store>/runs/<run>/labels/probe_train \
    --test-rundir <store>/runs/<run>/rollouts/probe_test --test-labels <store>/runs/<run>/labels/probe_test \
    --outdir <store>/runs/<run>/probes
"""
import argparse
import json
import os
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from rollout_data import Rollouts, activation_source, validate_activation_source


SEED = 42


class LinearProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class MLPProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-rundir", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--test-rundir", required=True)
    p.add_argument("--test-labels", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--probes", default="logreg,mlp",
                   help="comma-separated subset of logreg,mlp")
    p.add_argument("--layers", default="all",
                   help="comma-separated actual layer numbers, or 'all'")
    p.add_argument("--calib-fraction", type=float, default=0.1,
                   help="fraction of training images reserved for confidence calibration")
    p.add_argument("--epochs", type=int, default=0,
                   help="override architecture-specific epoch defaults")
    p.add_argument("--logreg-epochs", type=int, default=20)
    p.add_argument("--mlp-epochs", type=int, default=3,
                   help="shorter by default because the high-capacity MLP overfits quickly")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit-train-images", type=int, default=0,
                   help="development smoke test; 0 uses every image")
    p.add_argument("--limit-test-images", type=int, default=0,
                   help="development smoke test; 0 uses every image")
    return p.parse_args()


def choose_images(rollouts, limit):
    images = sorted(rollouts.by_image())
    return set(images[:limit] if limit else images)


def validate_disjoint_images(train_images, test_images):
    overlap = set(train_images) & set(test_images)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"train/test image leakage: {len(overlap)} overlapping image ids; sample={sample}")



def load_units(rollouts, image_ids):
    """Load selected five-token states once as fp16 CPU arrays."""
    xs, ys, image, rollout, judge_count = [], [], [], [], []
    selected = [i for i, r in enumerate(rollouts.rows) if r["image_id"] in image_ids]
    for n, i in enumerate(selected, 1):
        row = rollouts.rows[i]
        groups = row["five_token_groups"]
        if not groups:
            continue
        x = rollouts.five_token_acts(i).numpy().astype(np.float16, copy=False)
        y = np.asarray([g["label"] for g in groups], dtype=np.uint8)
        xs.append(x)
        ys.append(y)
        image.append(np.full(len(y), row["image_id"], dtype=np.int64))
        rollout.append(np.full(len(y), row["rollout"], dtype=np.int16))
        judge_count.append(np.full(len(y), row["judge_count"], dtype=np.int16))
        if n % 1000 == 0 or n == len(selected):
            print(f"  loaded {n}/{len(selected)} rollouts", flush=True)
    if not xs:
        raise RuntimeError("no complete token groups found")
    return {
        "X": np.concatenate(xs),
        "y": np.concatenate(ys),
        "image": np.concatenate(image),
        "rollout": np.concatenate(rollout),
        "judge_count": np.concatenate(judge_count),
    }


def fit_model(model, X, y, mean, scale, epochs, args):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device(args.device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    positives = int(y.sum())
    pos_weight = torch.tensor([(len(y) - positives) / max(1, positives)],
                              dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    order = np.arange(len(y))
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float32, device=device)

    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            xb = torch.tensor(X[idx], dtype=torch.float32, device=device)
            xb = (xb - mean_t) / scale_t
            yb = torch.tensor(y[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"    epoch {epoch + 1:02d}/{epochs} loss={total / len(y):.5f}", flush=True)
    return model


def logits(model, X, mean, scale, device, batch_size):
    model.eval()
    out = []
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            out.append(model((xb - mean_t) / scale_t).cpu().numpy())
    return np.concatenate(out)


def fit_calibrator(calib_logits, calib_y):
    if np.unique(calib_y).size != 2:
        raise RuntimeError("calibration split must contain both classes")
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", random_state=SEED)
    calibrator.fit(calib_logits.reshape(-1, 1), calib_y)
    return calibrator


def calibrated_probability(calibrator, values):
    return calibrator.predict_proba(values.reshape(-1, 1))[:, 1]


def expected_calibration_error(y, probability, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probability >= lo) & (probability < hi)
        if hi == 1.0:
            mask |= probability == 1.0
        if mask.any():
            total += mask.mean() * abs(float(y[mask].mean()) - float(probability[mask].mean()))
    return total


def pairwise_accuracy(values, gold, image, rollout, aggregation="mean"):
    """Rank rollouts within an image; equal gold values are ignored."""
    per_rollout = {}
    for score, target, im, ro in zip(values, gold, image, rollout):
        key = (int(im), int(ro))
        d = per_rollout.setdefault(key, {"scores": [], "gold": int(target)})
        d["scores"].append(float(score))
    by_image = {}
    for (im, ro), d in per_rollout.items():
        if aggregation not in {"mean", "sum"}:
            raise ValueError(f"unknown rollout aggregation: {aggregation}")
        score = sum(d["scores"]) if aggregation == "sum" else float(np.mean(d["scores"]))
        by_image.setdefault(im, []).append((ro, score, d["gold"]))
    correct = pairs = 0.0
    for rows in by_image.values():
        for a, b in combinations(rows, 2):
            if a[2] == b[2]:
                continue
            product = (a[1] - b[1]) * (a[2] - b[2])
            correct += 0.5 if product == 0 else float(product > 0)
            pairs += 1
    return correct / pairs if pairs else float("nan"), int(pairs)


def metrics(y, probability, test):
    prediction = probability >= 0.5
    tp = int(np.sum(prediction & (y == 1)))
    fp = int(np.sum(prediction & (y == 0)))
    fn = int(np.sum(~prediction & (y == 1)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    rank, pairs = pairwise_accuracy(
        probability, test["judge_count"], test["image"], test["rollout"], "mean")
    sum_rank, _ = pairwise_accuracy(
        probability, test["judge_count"], test["image"], test["rollout"], "sum")
    length_rank, _ = pairwise_accuracy(
        np.ones(len(y)), test["judge_count"], test["image"], test["rollout"], "sum")
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "ece_15": float(expected_calibration_error(y, probability)),
        "accuracy_at_0.5": float(np.mean(prediction == y)),
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f1_at_0.5": 2 * precision * recall / max(1e-12, precision + recall),
        "rank_accuracy_vs_judge_count": rank,
        "length_rank_baseline": length_rank,
        "sum_rank_accuracy_vs_judge_count": sum_rank,
        "rank_margin_over_length": rank - length_rank,
        "rank_pairs": pairs,
    }


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    # Initialise CUDA before opening thousands of memory-mapped safetensor files. On
    # some systems lazy driver initialisation fails after those mappings are open.
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.empty(1, device=device)
    probes = [p.strip() for p in args.probes.split(",") if p.strip()]
    if not probes or any(p not in {"logreg", "mlp"} for p in probes):
        raise SystemExit("--probes must be a comma-separated subset of logreg,mlp")
    if not 0 < args.calib_fraction < 0.5:
        raise SystemExit("--calib-fraction must be between 0 and 0.5")
    if args.epochs < 0:
        raise SystemExit("--epochs must be zero (use probe defaults) or positive")
    if args.logreg_epochs < 1 or args.mlp_epochs < 1:
        raise SystemExit("--logreg-epochs and --mlp-epochs must be positive")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.lr <= 0:
        raise SystemExit("--lr must be positive")
    if args.weight_decay < 0:
        raise SystemExit("--weight-decay must be non-negative")

    print("loading labelled rollouts", flush=True)
    train_r = Rollouts(args.train_rundir, judgedir=args.train_labels)
    test_r = Rollouts(args.test_rundir, judgedir=args.test_labels)
    if train_r.layers != test_r.layers:
        raise SystemExit(f"train/test layers differ: {train_r.layers} vs {test_r.layers}")
    train_source = activation_source(train_r.meta)
    validate_activation_source(train_source, test_r.meta, "test rollout run")
    if train_r.group_size != test_r.group_size:
        raise SystemExit(f"train/test group_size differ: {train_r.group_size} vs "
                         f"{test_r.group_size}")
    group_size = train_r.group_size
    layers = train_r.layers if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    unknown = sorted(set(layers) - set(train_r.layers))
    if unknown:
        raise SystemExit(f"layers not present in activations: {unknown}; available={train_r.layers}")

    train_images = choose_images(train_r, args.limit_train_images)
    test_images = choose_images(test_r, args.limit_test_images)
    rng = np.random.default_rng(SEED)
    shuffled = np.array(sorted(train_images))[rng.permutation(len(train_images))]
    validate_disjoint_images(train_images, test_images)
    n_calib = max(1, round(len(shuffled) * args.calib_fraction))
    calib_images = set(shuffled[:n_calib].tolist())
    fit_images = train_images - calib_images
    if not fit_images:
        raise SystemExit("not enough training images after calibration split")

    train = load_units(train_r, train_images)
    test = load_units(test_r, test_images)
    fit_mask = np.isin(train["image"], list(fit_images))
    calib_mask = ~fit_mask
    print(f"units: fit={fit_mask.sum()} calibration={calib_mask.sum()} test={len(test['y'])}; "
          f"positive={train['y'].mean():.2%}; images={len(fit_images)}/{len(calib_images)}/"
          f"{len(test_images)}", flush=True)

    results = []
    for layer in layers:
        li = train_r.layers.index(layer)
        Xtr = train["X"][:, li]
        Xte = test["X"][:, li]
        scaler = StandardScaler().fit(Xtr[fit_mask])
        mean = scaler.mean_.astype(np.float32)
        scale = scaler.scale_.astype(np.float32)
        scale[scale == 0] = 1.0
        for probe_name in probes:
            print(f"\n{probe_name} layer {layer}", flush=True)
            torch.manual_seed(SEED)
            model = LinearProbe(Xtr.shape[1]) if probe_name == "logreg" else MLPProbe(Xtr.shape[1])
            epochs = args.epochs or (args.logreg_epochs if probe_name == "logreg"
                                     else args.mlp_epochs)
            model = fit_model(model, Xtr[fit_mask], train["y"][fit_mask],
                              mean, scale, epochs, args)
            cal_logits = logits(model, Xtr[calib_mask], mean, scale, device, args.batch_size)
            calibrator = fit_calibrator(cal_logits, train["y"][calib_mask])
            test_logits = logits(model, Xte, mean, scale, device, args.batch_size)
            probability = calibrated_probability(calibrator, test_logits)
            row = {"probe": probe_name, "layer": layer,
                   **metrics(test["y"], probability, test)}
            results.append(row)
            print("  " + " ".join(f"{k}={v:.4f}" for k, v in row.items()
                                    if k in {"auroc", "average_precision", "brier", "ece_15",
                                             "rank_accuracy_vs_judge_count"}), flush=True)

            checkpoint = {
                "format": "five_token_probe_v3",
                "probe": probe_name,
                "layer": layer,
                "group_size": group_size,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "hidden_size": int(Xtr.shape[1]),
                "scaler_mean": torch.from_numpy(mean),
                "activation_source": train_source,
                "scaler_scale": torch.from_numpy(scale),
                "calibration_coef": float(calibrator.coef_[0, 0]),
                "calibration_intercept": float(calibrator.intercept_[0]),
                "positive_class": f"{group_size}-token group overlaps a judge hallucination span",
                "epochs": epochs,
                "seed": SEED,
                "metrics": row,
                "args": vars(args),
            }
            torch.save(checkpoint, os.path.join(args.outdir, f"{probe_name}_layer{layer}.pt"))

    json.dump({"results": results, "layers": layers, "seed": SEED, "group_size": group_size,
               "fit_images": len(fit_images), "calibration_images": len(calib_images),
               "test_images": len(test_images)},
              open(os.path.join(args.outdir, "results.json"), "w"), indent=2)
    lines = [f"calibrated hallucination probes (group_size={group_size})", "",
             f"{'probe':<8} {'layer':>5} {'AUROC':>7} {'AP':>7} {'Brier':>7} "
             f"{'ECE':>7} {'F1@.5':>7} {'RANK':>7}"]
    for r in results:
        lines.append(f"{r['probe']:<8} {r['layer']:>5} {r['auroc']:>7.4f} "
                     f"{r['average_precision']:>7.4f} {r['brier']:>7.4f} "
                     f"{r['ece_15']:>7.4f} {r['f1_at_0.5']:>7.4f} "
                     f"{r['rank_accuracy_vs_judge_count']:>7.4f}")
    report = "\n".join(lines) + "\n"
    print("\n" + report)
    open(os.path.join(args.outdir, "results.txt"), "w").write(report)


if __name__ == "__main__":
    main()
