"""CPU tests for probe-pipeline integrity and reward-aligned metrics."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "train"), str(ROOT / "src" / "rl")]

from grpo_reward import MAX_PIXELS, MODEL_ID, PROMPT, validate_probe_source
from rollout_data import Rollouts, activation_source, rollout_fingerprint, validate_activation_source
from train_probes import pairwise_accuracy, validate_disjoint_images


META = {
    "model": MODEL_ID,
    "adapter": None,
    "prompt": PROMPT,
    "max_pixels": MAX_PIXELS,
    "layers": [1, 9, 18, 27, 36],
    "hidden_size": 2048,
    "n_hidden_layers": 36,
}


def test_rollout_fingerprint_changes_with_text_or_tokens():
    row = {"text": "a cat", "token_ids": [1, 2]}
    assert rollout_fingerprint(row) == rollout_fingerprint(dict(row))
    assert rollout_fingerprint(row) != rollout_fingerprint(
        {"text": "a dog", "token_ids": [1, 2]})
    assert rollout_fingerprint(row) != rollout_fingerprint(
        {"text": "a cat", "token_ids": [1, 3]})


def test_label_loader_rejects_a_different_rollout(tmp_path):
    label = {
        "rollout": 0,
        "rollout_fingerprint": rollout_fingerprint(
            {"text": "different caption", "token_ids": [8, 9]}),
    }
    (tmp_path / "7.json").write_text(json.dumps({
        "format": "judge_labels_v2",
        "image_id": 7,
        "group_size": 5,
        "rollouts": [label],
    }))

    rollouts = Rollouts.__new__(Rollouts)
    rollouts.rundir = "synthetic"
    rollouts.rows = [{
        "image_id": 7,
        "rollout": 0,
        "text": "actual caption",
        "token_ids": [1, 2],
    }]
    rollouts.n_judge_dropped = 0

    with pytest.raises(SystemExit, match="label/rollout mismatch"):
        rollouts._attach_judge(str(tmp_path))


def test_activation_provenance_detects_model_mismatch():
    source = activation_source(META)
    assert validate_activation_source(source, META, "test") == source
    incompatible = {**META, "model": "different/model"}
    with pytest.raises(ValueError, match="activation provenance mismatch"):
        validate_activation_source(source, incompatible, "test")


def test_live_reward_requires_base_model_provenance():
    validate_probe_source(activation_source(META), MODEL_ID, MAX_PIXELS)
    adapted = activation_source({**META, "adapter": "adapter/path"})
    with pytest.raises(ValueError, match="adapter"):
        validate_probe_source(adapted, MODEL_ID, MAX_PIXELS)


def test_train_and_test_images_must_be_disjoint():
    validate_disjoint_images({1, 2}, {3, 4})
    with pytest.raises(ValueError, match="overlapping image ids"):
        validate_disjoint_images({1, 2}, {2, 3})


def test_primary_rank_metric_matches_mean_reward_aggregation():
    probabilities = np.asarray([0.9, 0.9, 0.95])
    judge_count = np.asarray([1, 1, 2])
    image = np.asarray([7, 7, 7])
    rollout = np.asarray([0, 0, 1])

    mean_rank, pairs = pairwise_accuracy(
        probabilities, judge_count, image, rollout, aggregation="mean")
    sum_rank, _ = pairwise_accuracy(
        probabilities, judge_count, image, rollout, aggregation="sum")

    assert pairs == 1
    assert mean_rank == 1.0
    assert sum_rank == 0.0
