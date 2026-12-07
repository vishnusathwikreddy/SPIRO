"""The two repeat_vision copies must tile the same keys, for every model family.

rollout_acts.repeat_vision builds the teacher-forced batch the probe is FITTED on;
grpo_reward.repeat_vision rebuilds it at RL time to SCORE the policy. A key tiled in one
and dropped in the other does not raise -- it silently scores the policy in a different
representation than the probe was fitted in, which is unfalsifiable from the reward curve.

Gemma 4 is the case that caught this: its processor emits image_position_ids, the (x, y)
patch coordinates its vision tower requires, and the original tuple knew only Qwen's and
LLaVA's keys.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "rl"), str(ROOT / "src" / "extract")]

import grpo_reward  # noqa: E402
import rollout_acts  # noqa: E402


def tiled_keys(fn):
    """The keys a repeat_vision implementation actually copies, discovered by probing it."""
    candidates = ["pixel_values", "image_grid_thw", "image_sizes", "pixel_attention_mask",
                  "image_position_ids", "mm_token_type_ids", "pixel_values_videos"]
    probe = {k: torch.zeros(1, 2, 2) for k in candidates}
    return set(fn(probe, 2))


def test_both_copies_tile_exactly_the_same_keys():
    assert tiled_keys(rollout_acts.repeat_vision) == tiled_keys(grpo_reward.repeat_vision)


def test_gemma4_patch_coordinates_are_tiled():
    """Dropping image_position_ids makes the vision tower read the arg default and die."""
    for fn in (rollout_acts.repeat_vision, grpo_reward.repeat_vision):
        out = fn({"pixel_values": torch.zeros(1, 2520, 768),
                  "image_position_ids": torch.zeros(1, 2520, 2, dtype=torch.long)}, 4)
        assert out["image_position_ids"].shape == (4, 2520, 2)
        assert out["pixel_values"].shape == (4, 2520, 768)


def test_text_aligned_keys_are_not_tiled():
    """mm_token_type_ids is prompt-length, not patch-length; tiling it would misalign it
    against the teacher-forced sequence, which is prompt + caption."""
    for fn in (rollout_acts.repeat_vision, grpo_reward.repeat_vision):
        assert "mm_token_type_ids" not in fn({"mm_token_type_ids": torch.zeros(1, 277)}, 4)


def test_absent_keys_stay_absent():
    """LLaVA carries no grid at all; a family's missing keys must not be invented."""
    for fn in (rollout_acts.repeat_vision, grpo_reward.repeat_vision):
        out = fn({"pixel_values": torch.zeros(1, 3, 336, 336)}, 3)
        assert set(out) == {"pixel_values"}
        assert out["pixel_values"].shape == (3, 3, 336, 336)
