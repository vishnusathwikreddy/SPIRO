"""CPU unit tests for five-token GRPO reward semantics."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from grpo_reward import FiveTokenRewardModel, combine_reward, hidden_state_at_layer


def test_probabilities_are_averaged_into_grounding():
    result = combine_reward([0.1, 0.7, 0.2])
    assert abs(result["mean_hallucination"] - 1 / 3) < 1e-7
    assert abs(result["grounding"] - 2 / 3) < 1e-7
    assert abs(result["reward"] - 2 / 3) < 1e-7
    assert result["n_groups"] == 3


def test_empty_or_too_short_caption_gets_zero_reward():
    result = combine_reward([])
    assert result["reward"] == 0.0
    assert result["grounding"] == 0.0


def test_short_caption_does_not_abort_the_batch():
    reward_model = FiveTokenRewardModel.__new__(FiveTokenRewardModel)
    reward_model.probe = {"two_head": False}
    reward_model._probabilities_same_image = lambda path, captions: [([], []), ([], [0.2, 0.4])]
    results = reward_model.score_batch(["image.jpg", "image.jpg"], ["short", "longer"])
    assert len(results) == 2
    assert results[0]["reward"] == 0.0
    assert abs(results[1]["reward"] - 0.7) < 1e-7

class AddLayer(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        return hidden + self.value


class FakeQwen(nn.Module):
    def __init__(self):
        super().__init__()
        language_model = nn.Module()
        language_model.layers = nn.ModuleList([AddLayer(i + 1) for i in range(4)])
        inner = nn.Module()
        inner.language_model = language_model
        self.model = inner

    def forward(self, input_ids):
        hidden = input_ids.float()
        for layer in self.model.language_model.layers:
            hidden = layer(hidden)
        return hidden


def test_early_exit_matches_hidden_state_index_and_removes_hook():
    model = FakeQwen()
    inputs = torch.tensor([[1, 2]])
    hidden = hidden_state_at_layer(model, 2, input_ids=inputs)

    assert torch.equal(hidden, inputs + 3)
    assert [layer.calls for layer in model.model.language_model.layers] == [1, 1, 0, 0]

    # A normal forward after reward inference proves that the temporary hook is gone.
    assert torch.equal(model(input_ids=inputs), inputs + 10)


def test_microbatching_preserves_original_result_order():
    reward_model = FiveTokenRewardModel.__new__(FiveTokenRewardModel)
    reward_model.probe = {"two_head": False}
    reward_model.microbatch_size = 2
    calls = []

    def probabilities(path, captions):
        calls.append((path, captions))
        return [([], [float(caption[1:]) / 10]) for caption in captions]

    reward_model._probabilities_same_image = probabilities
    results = reward_model.score_batch(
        ["a.jpg", "b.jpg", "a.jpg", "a.jpg", "b.jpg"],
        ["c0", "c1", "c2", "c3", "c4"],
    )

    assert calls == [
        ("a.jpg", ["c0", "c2"]),
        ("a.jpg", ["c3"]),
        ("b.jpg", ["c1", "c4"]),
    ]
    assert [round(row["reward"], 7) for row in results] == [1.0, 0.9, 0.8, 0.7, 0.6]



def test_two_head_reward_pays_claims_and_punishes_hallucination():
    from grpo_reward import combine_reward_two_head
    theta = 0.30
    # a confident correct claim (claim high, halluc low) must pay
    assert combine_reward_two_head([0.86], [0.22], theta)["reward"] > 0
    # a confident hallucination must cost
    assert combine_reward_two_head([0.53], [0.42], theta)["reward"] < 0
    # filler (claim ~ 0) must be near-neutral, which is what kills the dilution exploit
    assert abs(combine_reward_two_head([0.02], [0.17], theta)["reward"]) < 0.01
    # appending filler must not beat appending a correct claim
    filler = combine_reward_two_head([0.86, 0.02], [0.22, 0.17], theta)["reward"]
    claim = combine_reward_two_head([0.86, 0.86], [0.22, 0.22], theta)["reward"]
    assert claim > filler
    assert combine_reward_two_head([], [], theta)["reward"] == 0.0


def test_prefix_matched_rewards_compare_at_equal_length():
    from grpo_reward import prefix_matched_rewards
    risk = lambda claim, halluc: -sum(halluc)
    # Same per-group risk everywhere: a short caption and long ones tie, length earns nothing.
    flat = [([0.0] * n, [0.2] * n) for n in (3, 8, 8, 10)]
    assert all(abs(r) < 1e-12 for r in prefix_matched_rewards(flat, risk))
    # A caption that is safer at the same length wins, whatever its length.
    mixed = [([0.0] * 4, [0.1] * 4), ([0.0] * 8, [0.3] * 8), ([0.0] * 8, [0.3] * 8)]
    rewards = prefix_matched_rewards(mixed, risk)
    assert rewards[0] > 0
    # The two long ones are compared only with each other (the short one cannot reach 8).
    assert rewards[1] == rewards[2] == 0.0
    # Longest caption is cut to the next longest, so its extra tail is never scored.
    tail = [([0.0] * 4, [0.2] * 4), ([0.0] * 6, [0.2] * 4 + [0.9] * 2)]
    assert prefix_matched_rewards(tail, risk) == [0.0, 0.0]
    assert prefix_matched_rewards([([0.0], [0.5])], risk) == [0.0]


def test_risk_head_charges_risk_instead_of_the_claim_head():
    from grpo_reward import combine_reward_two_head, prefix_matched_rewards
    # claim gated, object head says present (0.1); the separate risk head flags the group (0.9)
    with_risk = combine_reward_two_head([0.9], [0.1], 0.3, 0.35, 1.0, 0.5, risk_probabilities=[0.9])
    without = combine_reward_two_head([0.9], [0.1], 0.3, 0.35, 1.0, 0.5)
    assert abs(without["reward"] - 0.55 * 0.2) < 1e-9
    assert abs(with_risk["reward"] - (0.55 * 0.2 - 0.4)) < 1e-9
    # prefix matching passes the risk lists through, cut like the others
    f = lambda c, h, r=None: combine_reward_two_head(c, h, 0.3, 0.35, 1.0, 0.5, risk_probabilities=r)["reward"]
    scored = [([0.0] * 3, [0.1] * 3, [0.9] * 3), ([0.0] * 3, [0.1] * 3, [0.1] * 3)]
    r = prefix_matched_rewards(scored, f)
    assert r[0] < 0 < r[1]
