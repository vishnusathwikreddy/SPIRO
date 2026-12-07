"""Copy a two-head probe checkpoint with a different reward shape, heads untouched.

The GRPO reward reads theta, claim_floor and the risk term from the checkpoint, so the reward's
parameters are set by writing them into a copy. run.py's reward stage builds the SPIRO reward this
way, from the object head and the two-head checkpoint's hallucination head (Qwen2.5-VL-3B values):

    python src/train/reshape_twohead.py \\
        --src $PROBE_STORE/runs/<run>/object_head/object_head.pt \\
        --out $PROBE_STORE/runs/<run>/reward/spiro_reward.pt \\
        --claim-floor 0.35 --theta 0.3 --risk-lambda 0.1 --risk-tau 0.35 --risk-mode sum --risk-scale 1.0 \\
        --risk-head-from $PROBE_STORE/runs/<run>/twohead/twohead_mlp_layer27.pt
"""
import argparse
import hashlib
import os

import torch

SHAPE_KEYS = ("theta", "claim_floor", "risk_lambda", "risk_tau", "risk_mode", "risk_scale")


def reward_shape(risk_lambda, risk_mode):
    # The names train_twohead_probe.py writes for the same settings.
    if risk_lambda == 0:
        return "gated_sum"
    return "gated_sum_minus_risk" if risk_mode == "sum" else "gated_sum_minus_risk_rate"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--theta", type=float)
    p.add_argument("--claim-floor", type=float)
    p.add_argument("--risk-lambda", type=float)
    p.add_argument("--risk-tau", type=float)
    p.add_argument("--risk-mode", choices=["sum", "mean"])
    p.add_argument("--risk-scale", type=float)
    p.add_argument("--risk-head-from",
                   help="two-head checkpoint whose HALLUCINATION head becomes this one's separate "
                        "risk head (grpo_reward.load_probe's risk_state): the copy's own "
                        "hallucination head then prices gated claims only")
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; a probe a run trained on is never overwritten")
    ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
    if ckpt.get("format") != "two_head_probe_v1":
        raise SystemExit(f"{a.src} is not a two-head probe checkpoint")
    # Defaults of checkpoints written before the risk term, as grpo_reward.py reads them.
    before = {"risk_lambda": 0.0, "risk_tau": 1.0, "risk_mode": "sum", "risk_scale": 1.0,
              "claim_floor": 0.0}
    before = {k: ckpt.get(k, before.get(k)) for k in SHAPE_KEYS}
    after = dict(before, **{k: v for k, v in vars(a).items() if k in SHAPE_KEYS and v is not None})
    if a.risk_head_from:
        donor = torch.load(a.risk_head_from, map_location="cpu", weights_only=False)
        same = all(torch.equal(donor[k], ckpt[k]) for k in ("scaler_mean", "scaler_scale"))
        if donor.get("format") != "two_head_probe_v1" or donor["probe"] != ckpt["probe"] or not same \
                or donor["layer"] != ckpt["layer"] or donor.get("pooling") != ckpt.get("pooling"):
            raise SystemExit(f"{a.risk_head_from} does not share this checkpoint's features")
        ckpt.update(risk_state=donor["halluc_state"],
                    risk_calibration_coef=donor["halluc_calibration_coef"],
                    risk_calibration_intercept=donor["halluc_calibration_intercept"],
                    risk_head_from={"path": os.path.abspath(a.risk_head_from),
                                    "sha256": hashlib.sha256(open(a.risk_head_from, "rb").read()).hexdigest()})
    ckpt.update(after, reward_shape=reward_shape(after["risk_lambda"], after["risk_mode"]),
                reshaped_from={"path": os.path.abspath(a.src),
                               "sha256": hashlib.sha256(open(a.src, "rb").read()).hexdigest(),
                               "shape": before})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(ckpt, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    for k in SHAPE_KEYS:
        print(f"{k:12s} {before[k]!s:>8} -> {after[k]}")
    print(f"reward_shape {ckpt['reward_shape']}  -> {a.out}")


if __name__ == "__main__":
    main()
