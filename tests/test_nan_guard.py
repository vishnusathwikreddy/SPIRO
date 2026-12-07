"""A non-finite gradient must be dropped before AdamW sees it, and a finite one must not be.

qwen7b_rate crashed at step 287/300: finite loss, grad_norm nan, NaN written into the LoRA
weights, then a device-side assert when sampling from them. SkipNonFiniteUpdates is the guard.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from train_grpo import SkipNonFiniteUpdates  # noqa: E402


def step(model, optimizer, guard, grad_value, global_step=0):
    for p in model.parameters():
        p.grad = torch.full_like(p, grad_value)
    state = SimpleNamespace(global_step=global_step, is_world_process_zero=True)
    guard.on_pre_optimizer_step(None, state, None, model=model)
    optimizer.step()


def setup():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-2), SkipNonFiniteUpdates(max_consecutive=2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_gradient_leaves_weights_and_optimizer_state_untouched(bad):
    model, optimizer, guard = setup()
    step(model, optimizer, guard, 0.5)                   # give AdamW nonzero moments
    before = [p.detach().clone() for p in model.parameters()]
    moments = [optimizer.state[p]["exp_avg"].clone() for p in model.parameters()]
    step(model, optimizer, guard, bad, global_step=1)
    for p, b, m in zip(model.parameters(), before, moments):
        assert torch.equal(p, b)                         # no update, not even from momentum
        assert torch.equal(optimizer.state[p]["exp_avg"], m)
        assert torch.isfinite(p).all()
    assert guard.skipped == [2]


def test_a_finite_gradient_still_updates():
    model, optimizer, guard = setup()
    before = [p.detach().clone() for p in model.parameters()]
    step(model, optimizer, guard, 0.5)
    assert all(not torch.equal(p, b) for p, b in zip(model.parameters(), before))
    assert guard.skipped == []


def test_recovery_resets_the_consecutive_count():
    model, optimizer, guard = setup()
    for i, g in enumerate([float("nan"), float("nan"), 0.5, float("nan"), float("nan")]):
        step(model, optimizer, guard, g, global_step=i)
    assert guard.skipped == [1, 2, 4, 5]


def test_a_diverging_run_stops_instead_of_skipping_forever():
    model, optimizer, guard = setup()
    step(model, optimizer, guard, float("nan"), 0)
    step(model, optimizer, guard, float("nan"), 1)
    with pytest.raises(RuntimeError, match="diverging"):
        step(model, optimizer, guard, float("nan"), 2)
