"""CPU tests for carrying Gemma 4's ``image_position_ids`` through TRL 0.29's log-prob passes.

``trl_compat`` patches three GRPOTrainer methods.  These tests pin what makes it safe: each
log-prob chunk hands the model exactly its own rows, the loss pass gets the tensor the reference
pass recorded, and without the key TRL's own code runs unchanged.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
import trl_compat  # noqa: E402,F401  -- patches GRPOTrainer at import
from trl import GRPOTrainer  # noqa: E402

VOCAB = 11


class RecordingModel(torch.nn.Module):
    """Returns logits that depend on input_ids only, and records what each call received."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask, pixel_values=None, image_position_ids=None,
                use_cache=None):
        self.calls.append({"input_ids": input_ids, "pixel_values": pixel_values,
                           "image_position_ids": image_position_ids})
        logits = torch.nn.functional.one_hot(input_ids, VOCAB).float()
        return SimpleNamespace(logits=logits)


def fake_trainer():
    return SimpleNamespace(model_kwarg_keys=set(), temperature=1.0)


def batch(n=6, length=5, patches=3):
    input_ids = torch.arange(n * length).reshape(n, length) % VOCAB
    attention_mask = torch.ones_like(input_ids)
    pixel_values = torch.randn(n, patches, 4)
    positions = torch.arange(n * patches * 2).reshape(n, patches, 2)
    return input_ids, attention_mask, pixel_values, positions


def test_each_chunk_gets_its_own_rows():
    input_ids, attention_mask, pixel_values, positions = batch()
    model, trainer = RecordingModel(), fake_trainer()
    logps, _ = GRPOTrainer._get_per_token_logps_and_entropies(
        trainer, model, input_ids, attention_mask, 3, batch_size=2,
        pixel_values=pixel_values, image_position_ids=positions, num_images=[1] * 6)
    assert len(model.calls) == 3
    for i, call in enumerate(model.calls):
        rows = slice(2 * i, 2 * i + 2)
        assert torch.equal(call["input_ids"], input_ids[rows])
        assert torch.equal(call["pixel_values"], pixel_values[rows])
        assert torch.equal(call["image_position_ids"], positions[rows])
    assert logps.shape == (6, 3)
    assert torch.equal(trainer._image_positions_seen, positions)
    assert not model._forward_pre_hooks  # every hook removed


def test_same_logps_as_trl_without_the_key():
    input_ids, attention_mask, pixel_values, positions = batch()
    with_key, _ = GRPOTrainer._get_per_token_logps_and_entropies(
        fake_trainer(), RecordingModel(), input_ids, attention_mask, 3, batch_size=2,
        pixel_values=pixel_values, image_position_ids=positions)
    model = RecordingModel()
    without, _ = GRPOTrainer._get_per_token_logps_and_entropies(
        fake_trainer(), model, input_ids, attention_mask, 3, batch_size=2, pixel_values=pixel_values)
    assert torch.equal(with_key, without)
    assert all(call["image_position_ids"] is None for call in model.calls)


def test_loss_pass_reads_the_recorded_positions():
    input_ids, attention_mask, pixel_values, positions = batch()
    model, trainer = RecordingModel(), fake_trainer()
    trainer._image_positions_loss = positions  # what the patched _compute_loss sets from its inputs
    _, entropies = GRPOTrainer._get_per_token_logps_and_entropies(
        trainer, model, input_ids, attention_mask, 3, compute_entropy=True, pixel_values=pixel_values)
    assert len(model.calls) == 1
    assert torch.equal(model.calls[0]["image_position_ids"], positions)
    assert entropies.shape == (6, 3)
