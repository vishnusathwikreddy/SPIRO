"""CPU tests for Qwen M-RoPE positions under TRL 0.29's padding.

``trl_compat`` derives ``mm_token_type_ids`` from ``input_ids`` at both M-RoPE
entry points.  These tests pin the two properties that makes it safe: it is a
no-op for an aligned caller, and it repairs TRL's right-padded types being
handed to a left-padded batch.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
import trl_compat  # noqa: E402  -- patches Qwen at import
from grpo_reward import PROMPT  # noqa: E402

# Pinned to Qwen locally rather than read from grpo_reward: this file tests a Qwen-only
# M-RoPE patch, so it must not follow the pipeline's configured model.
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1003520

# Two resolutions on purpose: the TRL bug only bites when rows differ in length.
SIZES = [(640, 427), (357, 500)]


@pytest.fixture(scope="module")
def loaded():
    processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=MAX_PIXELS)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    return processor, model.model


def encode(processor, sizes):
    conversations = [[{"role": "user", "content": [
        {"type": "image", "image": Image.new("RGB", size, (120, 90, 60))},
        {"type": "text", "text": PROMPT}]}] for size in sizes]
    return processor.apply_chat_template(
        conversation=conversations, add_generation_prompt=True, tokenize=True,
        return_dict=True, padding=True, return_tensors="pt")


def test_patch_is_a_noop_for_an_aligned_caller(loaded):
    processor, base = loaded
    single = encode(processor, SIZES[:1])
    derived = trl_compat.token_types_from_ids(base.config, single["input_ids"])
    assert torch.equal(derived, single["mm_token_type_ids"])


def test_processor_pads_right_so_trl_types_are_misaligned(loaded):
    """Guard the premise: if upstream ever left-pads, these tests stop being meaningful."""
    processor, base = loaded
    assert processor.tokenizer.padding_side == "right"
    batch = encode(processor, SIZES)
    left_ids, _ = left_repad(processor, batch)
    assert not torch.equal(
        batch["mm_token_type_ids"], trl_compat.token_types_from_ids(base.config, left_ids))


def left_repad(processor, batch):
    """Reproduce TRL: unpad input_ids, then re-pad them left with a fresh mask."""
    pad_id = processor.tokenizer.pad_token_id
    rows = [ids[mask.bool()] for ids, mask in zip(batch["input_ids"], batch["attention_mask"])]
    width = max(len(row) for row in rows)
    ids = torch.stack([
        torch.cat([torch.full((width - len(row),), pad_id, dtype=row.dtype), row]) for row in rows])
    mask = torch.stack([
        torch.cat([torch.zeros(width - len(row), dtype=torch.long),
                   torch.ones(len(row), dtype=torch.long)]) for row in rows])
    return ids, mask


def rope_index(base, ids, mask, token_types, grid):
    return base.get_rope_index(ids, mm_token_type_ids=token_types,
                               image_grid_thw=grid, attention_mask=mask)[0]


def test_left_padded_batch_matches_unpadded_rows(loaded):
    """The crash case: right-padded types + left-padded ids, one row per resolution."""
    processor, base = loaded
    batch = encode(processor, SIZES)
    ids, mask = left_repad(processor, batch)
    # Pass the misaligned tensor exactly as TRL does; the patch must override it.
    batched = rope_index(base, ids, mask, batch["mm_token_type_ids"], batch["image_grid_thw"])
    assert batched.shape == (3, len(SIZES), ids.shape[1])
    for row, size in enumerate(SIZES):
        single = encode(processor, [size])
        expected = rope_index(base, single["input_ids"], single["attention_mask"],
                              single["mm_token_type_ids"], single["image_grid_thw"])
        assert torch.equal(batched[:, row, mask[row].bool()], expected[:, 0])


def test_positions_are_genuinely_3d(loaded):
    processor, base = loaded
    batch = encode(processor, SIZES)
    ids, mask = left_repad(processor, batch)
    positions = rope_index(base, ids, mask, batch["mm_token_type_ids"], batch["image_grid_thw"])
    assert not (torch.equal(positions[0], positions[1])
                and torch.equal(positions[1], positions[2]))


def test_completion_zero_extension_keeps_positions_3d(loaded):
    """Mirrors TRL's prompt+completion concat in the log-prob forward."""
    processor, base = loaded
    batch = encode(processor, SIZES)
    ids, mask = left_repad(processor, batch)
    completion = torch.full((len(SIZES), 16), 100, dtype=ids.dtype)
    full_ids = torch.cat([ids, completion], dim=1)
    full_mask = torch.cat([mask, torch.ones_like(completion)], dim=1)
    stale_types = torch.cat(
        [batch["mm_token_type_ids"],
         batch["mm_token_type_ids"].new_zeros(completion.shape)], dim=1)
    base.rope_deltas = None
    positions = base.compute_3d_position_ids(
        input_ids=full_ids, image_grid_thw=batch["image_grid_thw"], video_grid_thw=None,
        second_per_grid_ts=None, inputs_embeds=None, attention_mask=full_mask,
        past_key_values=None, mm_token_type_ids=stale_types)
    assert positions.shape[-1] == full_ids.shape[1]
    assert not (torch.equal(positions[0], positions[1])
                and torch.equal(positions[1], positions[2]))
