"""CPU test for the distributed central reward bridge."""
import sys
from pathlib import Path

import torch.distributed as dist
import torch.multiprocessing as mp
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from train_grpo import score_with_central_worker, validate_distributed_layout


class FakeRewardModel:
    def score_batch(self, paths, captions):
        return [
            {"reward": float(len(caption)), "grounding": 1.0, "n_groups": 1}
            for caption in captions
        ]


def distributed_worker(rank, init_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_path}", rank=rank, world_size=2)
    try:
        model = FakeRewardModel() if rank == 0 else None
        captions = [f"rank-{rank}", f"r{rank}"]
        rows, server_rows = score_with_central_worker(
            model, [f"image-{rank}.jpg"] * 2, captions)
        assert [row["reward"] for row in rows] == [6.0, 2.0]
        assert [row["reward"] for row in server_rows] == [6.0, 2.0, 6.0, 2.0]
    finally:
        dist.destroy_process_group()


def test_two_policy_ranks_share_one_reward_worker(tmp_path):
    mp.spawn(distributed_worker, args=(str(tmp_path / "dist-init"),), nprocs=2, join=True)


def test_reward_policy_gpu_overlap_requires_explicit_opt_in():
    with pytest.raises(ValueError, match="--allow-reward-policy-colocation"):
        validate_distributed_layout("cuda:1", world_size=2, local_world_size=2)

    assert validate_distributed_layout(
        "cuda:1", world_size=2, local_world_size=2,
        allow_reward_policy_colocation=True,
    )


def test_reserved_reward_gpu_does_not_require_colocation_opt_in():
    assert not validate_distributed_layout("cuda:2", world_size=2, local_world_size=2)


def test_central_reward_worker_rejects_multi_node_layout():
    with pytest.raises(ValueError, match="one multi-GPU node"):
        validate_distributed_layout("cuda:3", world_size=4, local_world_size=2)
