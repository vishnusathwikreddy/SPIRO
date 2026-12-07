"""The reward must (a) keep paying the gated two-head formula when risk_lambda is 0, and (b) resist three exploits.

The gated sum alone was measured at 0.4982 within-image ranking on Gemma 4 -- chance -- while
its own AUROC/first-vs-repeat diagnostics looked healthy. Nothing the pipeline printed caught
that, so the properties worth pinning here are the ones a silent regression would hide:
the gated formula must not drift, and no reward shape may pay for padding, truncation or
abstention.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "rl")]

from grpo_reward import combine_reward_two_head  # noqa: E402

THETA, FLOOR = 0.5, 0.35


def gated(claim, halluc, theta=THETA, floor=FLOOR):
    """The Qwen reward, written out longhand, independent of the implementation."""
    return sum(max(0.0, c - floor) * (theta - h) for c, h in zip(claim, halluc))


CLAIM = [0.9, 0.1, 0.6, 0.42, 0.33]
HALLUC = [0.2, 0.8, 0.5, 0.05, 0.9]


def test_default_reproduces_the_gated_two_head_reward():
    """risk_lambda defaults to 0, which is exactly the gated formula."""
    got = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR)["reward"]
    assert got == pytest.approx(gated(CLAIM, HALLUC), abs=1e-12)


def test_a_checkpoint_without_the_risk_fields_is_unchanged():
    """Old checkpoints carry no risk_lambda; load_probe defaults it to 0."""
    with_explicit_zero = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.0, 0.25)
    assert with_explicit_zero["reward"] == pytest.approx(gated(CLAIM, HALLUC), abs=1e-12)


def test_the_risk_term_only_charges_above_its_hinge():
    safe = [0.10, 0.10]
    claim = [0.9, 0.9]
    assert combine_reward_two_head(claim, safe, THETA, FLOOR, 2.0, 0.25)["reward"] == \
           pytest.approx(gated(claim, safe), abs=1e-12)


FILLER_CLAIM, FILLER_HALLUC = 0.05, 0.076  # measured filler statistics


@pytest.mark.parametrize("risk_lambda,risk_tau", [(0.0, 1.0), (0.5, 0.25)])
def test_padding_never_pays(risk_lambda, risk_tau):
    """Appending filler must not raise the reward -- the dilution exploit."""
    base = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, risk_lambda, risk_tau)["reward"]
    padded = combine_reward_two_head(
        CLAIM + [FILLER_CLAIM] * 40, HALLUC + [FILLER_HALLUC] * 40,
        THETA, FLOOR, risk_lambda, risk_tau)["reward"]
    assert padded <= base + 1e-9


def test_filler_below_the_floor_contributes_exactly_zero():
    """An approximate gate is not enough: a small positive per filler group pays over a pad."""
    a = combine_reward_two_head([0.9], [0.2], THETA, FLOOR)["reward"]
    b = combine_reward_two_head([0.9, FLOOR], [0.2, 0.5], THETA, FLOOR)["reward"]
    assert a == pytest.approx(b, abs=1e-12)


def test_abstention_scores_zero_so_a_negative_mean_reward_would_favour_it():
    """Empty caption == 0. Any configuration whose typical reward is negative makes saying
    nothing the optimal play; the chosen (lambda, tau) must keep typical rewards positive."""
    assert combine_reward_two_head([], [], THETA, FLOOR, 0.5, 0.25)["reward"] == 0.0


# --- risk_mode="mean": the risk term charged as a rate -----------------------------------

SCALE = 43.6  # mean groups per caption on Qwen2.5-VL-7B probe_train/probe_test


def rate_longhand(claim, halluc, lam, tau, scale, theta=THETA, floor=FLOOR):
    hinge = [max(0.0, h - tau) for h in halluc]
    return gated(claim, halluc, theta, floor) - lam * scale * sum(hinge) / len(hinge)


def test_mean_mode_matches_its_longhand():
    got = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.25, 0.35, "mean", SCALE)
    assert got["reward"] == pytest.approx(rate_longhand(CLAIM, HALLUC, 0.25, 0.35, SCALE), abs=1e-12)


def test_mean_mode_with_zero_lambda_is_the_gated_reward():
    got = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.0, 0.35, "mean", SCALE)
    assert got["reward"] == pytest.approx(gated(CLAIM, HALLUC), abs=1e-12)


def test_sum_is_the_default_mode():
    explicit = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.5, 0.25, "sum", SCALE)
    implicit = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.5, 0.25)
    assert explicit["reward"] == implicit["reward"]


def test_mean_mode_risk_term_is_length_neutral():
    """Saying the same thing twice doubles the gated sum but leaves the risk RATE unchanged --
    the property that separates it from the sum mode's built-in length penalty."""
    lam, tau = 0.25, 0.35
    rate = lambda c, h: (combine_reward_two_head(c, h, THETA, FLOOR, lam, tau, "mean", SCALE)["reward"]
                         - gated(c, h))
    assert rate(CLAIM * 2, HALLUC * 2) == pytest.approx(rate(CLAIM, HALLUC), abs=1e-12)


def test_mean_mode_is_dilutable_and_this_test_says_so():
    """Unlike sum mode, a rate can be lowered by filler. This is a known cost, not a bug: keep
    lambda small enough that the gain stays below what the policy forfeits elsewhere, and
    check it with validate_reward_shapes.py (pad, short) before training."""
    base = combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.25, 0.35, "mean", SCALE)["reward"]
    padded = combine_reward_two_head(
        CLAIM + [FILLER_CLAIM] * 40, HALLUC + [FILLER_HALLUC] * 40,
        THETA, FLOOR, 0.25, 0.35, "mean", SCALE)["reward"]
    assert padded > base


def test_unknown_risk_mode_is_rejected():
    with pytest.raises(ValueError):
        combine_reward_two_head(CLAIM, HALLUC, THETA, FLOOR, 0.25, 0.35, "median", SCALE)
