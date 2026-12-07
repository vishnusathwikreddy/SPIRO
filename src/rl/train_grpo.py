"""LoRA GRPO for image captioning with a probe reward (src/run.py passes the SPIRO reward).

The policy runs on the trainer device (normally cuda:0).  A separate frozen base
model evaluates rewards on ``--reward-device`` (normally cuda:1), preventing the
policy from changing the representation that defines its reward. In distributed
runs, rank 0 owns the single reward model. By default its GPU must be reserved,
but ``--allow-reward-policy-colocation`` permits a policy rank to share it when
there is enough memory.

A short smoke run before a long one::

    python src/rl/train_grpo.py --probe <reward.pt> --out <dir> --steps 5 --n-images 20 --save

For three policy ranks on a four-GPU node, reserve the last GPU for reward::

    accelerate launch --num_processes 3 src/rl/train_grpo.py --probe <reward.pt> --out <dir> \
        --reward-device cuda:3

For two policy ranks on a two-GPU node, colocate rank 1 and reward on cuda:1::

    accelerate launch --num_processes 2 src/rl/train_grpo.py --probe <reward.pt> --out <dir> \
        --reward-device cuda:1 --allow-reward-policy-colocation
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import re
import torch
import torch.distributed as dist
from datasets import Dataset, Image as HFImage
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "rl"), str(ROOT / "src" / "train")]

import trl_compat  # noqa: E402,F401 -- aligns Qwen M-RoPE token types with TRL padding
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from grpo_reward import (FiveTokenRewardModel, MAX_PIXELS, MODEL_ID, PROMPT,  # noqa: E402
                         combine_reward_two_head, prefix_matched_rewards)


class SkipNonFiniteUpdates(TrainerCallback):
    """Drop an optimizer step whose gradient is not finite, instead of writing NaN into LoRA.

    qwen7b_rate died at step 287/300 this way: loss finite, grad_norm nan, and the next
    generation asserted on a NaN probability tensor. Clipping does not help -- a NaN norm scales
    every gradient to NaN. Runs after the DDP all-reduce and clipping, so every rank sees the
    same gradients and makes the same decision. Setting grads to None makes AdamW skip those
    parameters outright, moments included. A run that keeps hitting this is diverging, not
    unlucky, so more than ``max_consecutive`` skips in a row stops it.
    """

    def __init__(self, max_consecutive=5):
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.skipped = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if all(torch.isfinite(g).all() for g in grads):
            self.consecutive = 0
            return
        for p in model.parameters():
            p.grad = None
        self.consecutive += 1
        self.skipped.append(state.global_step + 1)
        if state.is_world_process_zero:
            print(f"  [nan-guard] non-finite gradient at step {state.global_step + 1}; update "
                  f"skipped ({len(self.skipped)} so far)", flush=True)
        if self.consecutive > self.max_consecutive:
            raise RuntimeError(f"{self.consecutive} consecutive non-finite gradients ending at step "
                               f"{state.global_step + 1}; the run is diverging")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs["nan_guard/skipped_total"] = len(self.skipped)


def completion_text(completion):
    return completion if isinstance(completion, str) else completion[0]["content"]


def score_with_central_worker(reward_model, image_paths, captions):
    """Score locally or through the single reward model owned by distributed rank 0."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        if reward_model is None:
            raise RuntimeError("the local process has no reward model")
        rows = reward_model.score_batch(image_paths, captions)
        return rows, rows

    rank = dist.get_rank()
    requests = [None] * dist.get_world_size()
    dist.all_gather_object(requests, (list(image_paths), list(captions)))

    response = [None]
    if rank == 0:
        try:
            lengths = [len(paths) for paths, _ in requests]
            all_paths = [path for paths, _ in requests for path in paths]
            all_captions = [caption for _, texts in requests for caption in texts]
            all_rows = reward_model.score_batch(all_paths, all_captions)
            rows_by_rank = []
            offset = 0
            for length in lengths:
                rows_by_rank.append(all_rows[offset:offset + length])
                offset += length
            response[0] = {"rows": rows_by_rank}
        except Exception as error:
            response[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(response, src=0)
    if "error" in response[0]:
        raise RuntimeError(f"central reward worker failed: {response[0]['error']}")
    local_rows = response[0]["rows"][rank]
    server_rows = [row for rows in response[0]["rows"] for row in rows]
    return local_rows, server_rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/coco_train.json")
    p.add_argument("--model", default=MODEL_ID,
                   help="policy and frozen reward backbone; must match the probe's "
                        "activation provenance or the reward refuses to load")
    p.add_argument("--reward-model", default="",
                   help="frozen reward backbone the probe reads; empty = --model. Set it to start "
                        "the policy from another checkpoint (e.g. another released model) while the "
                        "reward stays on the base model whose activations the probe was trained on")
    p.add_argument("--max-pixels", type=int, default=0,
                   help="processor pixel cap (Qwen); 0 leaves the processor default")
    p.add_argument("--probe", required=True, help="reward checkpoint (.pt)")
    p.add_argument("--out", required=True, help="output directory for the adapter checkpoints")
    p.add_argument("--reward-device", default="cuda:1",
                   help="device for the single frozen reward worker")
    p.add_argument(
        "--allow-reward-policy-colocation", action="store_true",
        help=("allow the frozen reward worker to share a GPU with a policy rank; "
              "requires enough memory for both models"),
    )
    p.add_argument("--reward-microbatch-size", type=int, default=8,
                   help="maximum same-image captions per frozen reward forward")
    p.add_argument("--shuffle-halluc-seed", type=int, default=None,
                   help="ABLATION CONTROL: permute hallucination scores across the reward "
                        "batch, preserving their distribution but destroying the link "
                        "between a span and its risk. Isolates reward shape from probe signal.")
    p.add_argument("--length-control", default="none", choices=["none", "prefix"],
                   help="prefix: score each completion against the other completions of its "
                        "prompt cut to its own length (grpo_reward.prefix_matched_rewards), so "
                        "length changes earn nothing. Two-head probes only")
    p.add_argument("--n-images", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=5,
                   help="the default is a smoke run; run.py passes the configured count")
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8,
                   help="per-device completion batch; must be divisible by num-generations")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-completion-length", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.04,
                   help="KL leash to the adapters-disabled base policy")
    p.add_argument("--dataloader-workers", type=int, default=4)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--log-completions", action="store_true")
    p.add_argument("--resume-from-checkpoint", default=None,
                   help="continue an interrupted run from one of its checkpoint-N/ dirs (adapter, "
                        "optimizer, scheduler, RNG and data position are restored)")
    return p.parse_args()


def load_manifest(path, n_images, seed):
    rows = json.load(open(path))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    selected = [rows[int(i)] for i in order[:min(n_images, len(rows))]]
    for row in selected:
        if not os.path.exists(row["path"]):
            raise FileNotFoundError(row["path"])
    return selected


def build_dataset(rows):
    columns = {
        "prompt": [[{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT}]}] for _ in rows],
        "image": [row["path"] for row in rows],
        "image_path": [row["path"] for row in rows],
        "image_id": [row["image_id"] for row in rows],
    }
    return Dataset.from_dict(columns).cast_column("image", HFImage())


# Anchored on language_model on purpose: LLaVA's CLIP tower also has q/k/v_proj, so a bare
# suffix list would adapt the vision encoder too. Matches both Qwen and LLaVA naming.
LORA_TARGET_PATTERN = r".*language_model.*\.(q|k|v|o)_proj"


def validate_lora_targets(model, pattern=LORA_TARGET_PATTERN):
    matches = [name for name, _ in model.named_modules() if re.fullmatch(pattern, name)]
    vision = [name for name in matches if "visual" in name or "vision" in name]
    if not matches:
        raise RuntimeError(f"LoRA target pattern {pattern!r} matched no modules")
    if vision:
        raise RuntimeError(f"LoRA targets unexpectedly include vision modules: {vision[:5]}")
    print(f"LoRA target audit: {len(matches)} language-attention modules, 0 vision modules")


def validate_distributed_layout(reward_device, world_size, local_world_size,
                                allow_reward_policy_colocation=False):
    """Validate the single-node policy/reward GPU placement and report overlap."""
    if world_size > 1 and local_world_size != world_size:
        raise ValueError("the central reward worker currently supports one multi-GPU node")
    device = torch.device(reward_device)
    overlaps_policy = (
        world_size > 1
        and device.type == "cuda"
        and device.index is not None
        and device.index < local_world_size
    )
    if overlaps_policy and not allow_reward_policy_colocation:
        raise ValueError(
            f"reward device {reward_device} overlaps policy ranks "
            f"cuda:0..{local_world_size - 1}; pass --allow-reward-policy-colocation"
        )
    return overlaps_policy


def main():
    args = parse_args()
    if args.batch_size % args.num_generations:
        raise SystemExit("--batch-size must be divisible by --num-generations")
    if args.reward_microbatch_size < 1:
        raise SystemExit("--reward-microbatch-size must be positive")
    if torch.device(args.reward_device).type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    if torch.device(args.reward_device).type == "cuda":
        reward_index = torch.device(args.reward_device).index
        if reward_index is None or reward_index >= torch.cuda.device_count():
            raise SystemExit(f"reward device {args.reward_device} is unavailable")

    rows = load_manifest(args.manifest, args.n_images, args.seed)
    dataset = build_dataset(rows)
    print(f"dataset: {len(rows)} COCO prompts from {args.manifest}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    try:
        reward_policy_colocated = validate_distributed_layout(
            args.reward_device, world_size, local_world_size,
            args.allow_reward_policy_colocation,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if rank == 0 and reward_policy_colocated:
        print(
            f"WARNING: reward worker on {args.reward_device} shares memory with "
            f"policy rank {torch.device(args.reward_device).index}; monitor GPU memory closely",
            flush=True,
        )

    reward_model = None
    if rank == 0:
        reward_model = FiveTokenRewardModel(
            args.probe, device=args.reward_device, model_id=args.reward_model or args.model,
            max_pixels=args.max_pixels or None,
            microbatch_size=args.reward_microbatch_size,
            shuffle_halluc_seed=args.shuffle_halluc_seed)
        if args.shuffle_halluc_seed is not None:
            print(f"*** ABLATION: hallucination scores SHUFFLED "
                  f"(seed {args.shuffle_halluc_seed}) -- this is a control run, "
                  f"not a usable checkpoint", flush=True)
        print(f"reward: {reward_model.probe['architecture']} layer {reward_model.probe['layer']} "
              f"of {args.reward_model or args.model} on {args.reward_device}; "
              f"microbatch={args.reward_microbatch_size}")
    reward_calls = 0

    prefix_reward = None
    if args.length_control != "none":
        # Every rank re-scores prefixes itself, so the shape comes from the checkpoint file,
        # not from the reward model that only rank 0 holds.
        checkpoint = torch.load(args.probe, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "two_head_probe_v1":
            raise SystemExit("--length-control needs a two_head_probe_v1 checkpoint")
        shape = (float(checkpoint["theta"]), float(checkpoint.get("claim_floor", 0.0)),
                 float(checkpoint.get("risk_lambda", 0.0)), float(checkpoint.get("risk_tau", 1.0)),
                 checkpoint.get("risk_mode", "sum"), float(checkpoint.get("risk_scale", 1.0)))
        prefix_reward = lambda claim, halluc, risk=None: combine_reward_two_head(
            claim, halluc, *shape, risk_probabilities=risk)["reward"]
        print(f"length control: prefix-matched within each group; shape theta, floor, lambda, "
              f"tau, mode, scale = {shape}", flush=True)

    def hallucination_reward(completions, image_path, **kwargs):
        nonlocal reward_calls
        captions = [completion_text(completion) for completion in completions]
        scored, server_rows = score_with_central_worker(
            reward_model, image_path, captions)
        reward_calls += 1
        if rank == 0 and (reward_calls <= 3 or reward_calls % 20 == 0):
            mean = lambda key: sum(row[key] for row in server_rows) / len(server_rows)
            print(f"  [reward {reward_calls}] total={mean('reward'):.3f} "
                  f"grounding={mean('grounding'):.3f} "
                  f"groups={mean('n_groups'):.1f}", flush=True)
        if args.length_control == "none":
            return [row["reward"] for row in scored]
        # One GRPO group = the completions of one prompt, i.e. of one image.
        groups = {}
        for index, path in enumerate(image_path):
            groups.setdefault(str(path), []).append(index)
        rewards = [0.0] * len(scored)
        for indices in groups.values():
            matched = prefix_matched_rewards(
                [(scored[i]["claim_probabilities"], scored[i]["group_probabilities"],
                  scored[i].get("risk_probabilities")) for i in indices], prefix_reward)
            for i, value in zip(indices, matched):
                rewards[i] = value
        return rewards

    hallucination_reward.__name__ = "five_token_grounding"

    processor = AutoProcessor.from_pretrained(
        args.model, **({"max_pixels": args.max_pixels} if args.max_pixels else {}))
    policy = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    validate_lora_targets(policy)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_PATTERN,
    )

    config = GRPOConfig(
        output_dir=str(ROOT / args.out),
        per_device_train_batch_size=args.batch_size,
        num_generations=args.num_generations,
        gradient_accumulation_steps=args.grad_accum,
        max_completion_length=args.max_completion_length,
        max_steps=args.steps,
        learning_rate=args.lr,
        beta=args.beta,
        scale_rewards="group",
        bf16=True,
        use_vllm=False,
        gradient_checkpointing=not args.no_grad_checkpointing,
        dataloader_num_workers=args.dataloader_workers,
        dataloader_prefetch_factor=(2 if args.dataloader_workers else None),
        temperature=1.0,
        top_p=0.95,
        logging_steps=1,
        save_strategy=("steps" if args.save else "no"),
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        log_completions=args.log_completions,
        num_completions_to_print=(8 if args.log_completions else None),
    )
    # The reward GPU stays visible to rank 0. Prevent Trainer from interpreting
    # that extra visible device as a request to DataParallel-replicate a policy.
    # Accelerate still assigns exactly one policy GPU to each distributed rank.
    config._n_gpu = 1

    nan_guard = SkipNonFiniteUpdates()
    trainer = GRPOTrainer(
        model=policy,
        reward_funcs=hallucination_reward,
        args=config,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=lora,
        callbacks=[nan_guard],
    )
    trainer_device = trainer.accelerator.device
    if (trainer.args.n_gpu != 1 or trainer_device.type != "cuda"
            or trainer_device.index not in (None, local_rank)
            or torch.cuda.current_device() != local_rank):
        raise RuntimeError(f"policy device audit failed on rank {rank}: n_gpu={trainer.args.n_gpu}, "
                           f"device={trainer_device}, current={torch.cuda.current_device()}, "
                           f"expected=cuda:{local_rank}")
    print(f"trainer built: steps={args.steps} generations={args.num_generations} "
          f"beta={args.beta}; starting GRPO")
    if args.resume_from_checkpoint:
        print(f"resuming from {args.resume_from_checkpoint}", flush=True)
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if args.save:
        output = ROOT / args.out
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        trainer.save_model(str(output))
        if trainer.is_world_process_zero():
            json.dump({"skipped_steps": nan_guard.skipped},
                      open(output / "nan_guard.json", "w"), indent=1)
        if trainer.is_world_process_zero():
            processor.save_pretrained(str(output))
            print(f"saved LoRA adapter and processor -> {output}")


if __name__ == "__main__":
    main()
