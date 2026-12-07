"""Dedup-aware claim labels: only the FIRST mention of an object counts as a claim.

The claim head of the two-head probe decides which token groups the RL reward pays for.
Trained on "does this group mention any COCO category", it separated a first mention from a
restatement at AUROC 0.5047 -- chance -- and scored restatements HIGHER than first mentions.
The reward therefore paid ~8x for restating a caption and slightly PENALISED naming a new
object, which is the token-inflation exploit observed in two GRPO runs.

This module rebuilds the claim target so a group is a claim only when it introduces a COCO
category not already named earlier in the same caption. Restatements become hard negatives.

COCO categories are used HERE ONLY, offline, to build labels. They never enter the reward.

Outputs, one bool array per split aligned with the flat group ordering used by the activation
cache (rollouts in Rollouts order, groups in caption order):

    <split>_coco_first.npy   group names a category NOT yet named in this caption  -> claim
    <split>_repeat.npy       group names only already-named categories             -> gated off
    <split>_hedge.npy        group text contains a hedge marker

    python src/train/dedup_claim_labels.py --rundir <store>/runs/<run>/rollouts/probe_train \\
        --judgedir <store>/runs/<run>/labels/probe_train \\
        --outdir <store>/runs/<run>/dedup/probe_train --split probe_train
"""
import argparse
import os
import re
import sys

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(_REPO, "src", "train"), os.path.join(_REPO, "src", "eval")]

from rollout_data import Rollouts  # noqa: E402
from compare_greedy_arms import COCO_CATEGORIES, HEDGES, SYNONYMS  # noqa: E402

# Same matching rule as compare_greedy_arms.mentions(), precompiled per category.
PATTERNS = {
    c: re.compile("|".join(r"\b" + re.escape(w) + r"e?s?\b" for w in SYNONYMS.get(c, [c])))
    for c in COCO_CATEGORIES
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rundir", required=True, help="rollout directory")
    p.add_argument("--judgedir", required=True, help="judge label directory")
    p.add_argument("--outdir", required=True)
    p.add_argument("--split", default="", help="filename prefix; defaults to rundir basename")
    return p.parse_args()


def build(rollouts):
    """Return (coco_first, repeat, hedge) bool arrays over the flat group ordering."""
    first, repeat, hedge = [], [], []
    for row in rollouts.rows:
        spans, low = row["token_char_spans"], row["text"].lower()
        seen = set()
        for group in row["five_token_groups"]:
            text = low[spans[group["token_start"]][0]:spans[group["token_end"] - 1][1]]
            cats = {c for c, pat in PATTERNS.items() if pat.search(text)}
            novel = cats - seen
            seen |= cats
            first.append(bool(novel))
            repeat.append(bool(cats) and not novel)
            hedge.append(any(h in text for h in HEDGES))
    return np.array(first), np.array(repeat), np.array(hedge)


def main():
    args = parse_args()
    split = args.split or os.path.basename(os.path.normpath(args.rundir))
    rollouts = Rollouts(args.rundir, judgedir=args.judgedir)
    first, repeat, hedge = build(rollouts)
    os.makedirs(args.outdir, exist_ok=True)
    for name, arr in [("coco_first", first), ("repeat", repeat), ("hedge", hedge)]:
        np.save(os.path.join(args.outdir, f"{split}_{name}.npy"), arr)
    mentions = first | repeat
    print(f"{split}: {len(first)} groups  "
          f"coco_any={mentions.mean():.4f}  coco_first={first.mean():.4f}  "
          f"repeat={repeat.mean():.4f}  hedge={hedge.mean():.4f}")
    print(f"  dedup removes {int(repeat.sum())}/{int(mentions.sum())} "
          f"({repeat.sum() / max(1, mentions.sum()):.1%}) of COCO-mention claim labels")
    print(f"  wrote -> {args.outdir}")


if __name__ == "__main__":
    main()
