"""Live frozen-base reward for five-token hallucination probes.

For each caption, the frozen base model is teacher-forced exactly as in
``src/extract/rollout_acts.py``.  Every complete group of ``group_size`` caption tokens is
represented by its LAST hidden state, or by the MEAN over the group when the checkpoint says
``pooling="mean"``.  ``group_size`` is read from the probe checkpoint, never hardcoded, so it
always matches the labels the probe was trained on. Reward inference stops as soon as that
probe layer has been computed; later decoder layers and the language-model head cannot affect
the representation and are not run.

Two reward shapes are supported, selected by the checkpoint format:

``five_token_probe_v3`` -- one calibrated head, reward is the mean grounding probability::

    mean(1 - P(hallucination))

This is dilution-hackable: appending safe text raises a mean, and dropping a risky claim also
raises it, so abstention and padding are both optimal play.

``two_head_probe_v1`` -- adds a calibrated P(specific visual claim) head::

    gate_i = max(0, claim_i - claim_floor)      sum_i gate_i * (theta - halluc_i)

Filler scores claim below the floor and so contributes EXACTLY zero -- an approximate gate is
not enough, because a small positive per filler group still pays off over a long pad. With the
floor, padding cannot inflate the reward at all, while
dropping a correct claim forfeits a positive term. The break-even hallucination probability is
exactly ``theta``. Both heads are read from the same hidden state, so the reward stays a pure
function of the probe -- no ground-truth term enters at RL time.

Captions with no complete group receive zero.
"""
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor



MODEL_ID = "llava-hf/llava-1.5-7b-hf"
PROMPT = "Describe this image in detail."
# None leaves the processor default; only Qwen-style variable-resolution models cap pixels.
MAX_PIXELS = None


def repeat_vision(inputs, n):
    """Tile one image's vision tensors for n captions, whatever layout the processor used.

    Mirrors rollout_acts.repeat_vision so the reward recreates training-time inputs: Qwen
    packs patches as [num_patches, dim] with an image_grid_thw, LLaVA passes [1, 3, H, W]
    and no grid, Gemma 4 adds image_position_ids (the patch (x, y) coordinates its vision
    tower requires). Repeating along dim 0 is correct for all three.

    This list must stay identical to rollout_acts.repeat_vision's. A key tiled there and
    dropped here would not crash -- it would silently score the policy in a different
    representation than the probe was fitted in.
    """
    out = {}
    for key in ("pixel_values", "image_grid_thw", "image_sizes", "pixel_attention_mask",
                "image_position_ids"):
        if key in inputs:
            tensor = inputs[key]
            out[key] = tensor.repeat(n, *([1] * (tensor.dim() - 1)))
    return out


def validate_probe_source(source, model_id, max_pixels):
    """Ensure live reward recreates the representation space used for probe training."""
    if not source:
        raise ValueError(
            "probe has no activation provenance; retrain it with current train_probes.py")
    expected = {
        "format": "activation_source_v1",
        "model": model_id,
        "adapter": None,
        "prompt": PROMPT,
        "max_pixels": max_pixels,
    }
    mismatches = {
        field: (source.get(field), value)
        for field, value in expected.items()
        if source.get(field) != value
    }
    if mismatches:
        details = ", ".join(
            f"{field}={old!r} (probe) vs {new!r} (reward model)"
            for field, (old, new) in mismatches.items()
        )
        raise ValueError(f"probe activation provenance mismatch: {details}")


class _ProbeLayerReached(Exception):
    """Private control flow used to stop the model at the requested hidden state."""


def hidden_state_at_layer(model, layer, **model_inputs):
    """Return ``output_hidden_states[layer]`` without running later layers.

    The hidden-state tuple is ``[embeddings, layer_1, layer_2, ...]``. The
    input to zero-based decoder block ``layer`` is therefore exactly hidden-state
    index ``layer``. A temporary pre-hook captures that tensor and stops the
    forward before the block runs. No model code or weights are modified.
    """
    decoder_layers = model.model.language_model.layers
    if not 1 <= layer < len(decoder_layers):
        raise ValueError(
            f"early-exit reward requires a layer in [1, {len(decoder_layers) - 1}], got {layer}")
    captured = []

    def capture_and_stop(module, args):
        captured.append(args[0])
        raise _ProbeLayerReached

    handle = decoder_layers[layer].register_forward_pre_hook(capture_and_stop)
    try:
        model(**model_inputs)
    except _ProbeLayerReached:
        pass
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"failed to capture hidden-state index {layer}")
    return captured[0]


class LinearProbe(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, inputs):
        return self.linear(inputs).squeeze(-1)


class MLPProbe(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, inputs):
        return self.net(inputs).squeeze(-1)


def _build(architecture, hidden_size):
    if architecture == "logreg":
        return LinearProbe(hidden_size)
    if architecture == "mlp":
        return MLPProbe(hidden_size)
    raise ValueError(f"unsupported probe architecture: {architecture!r}")


def load_probe(checkpoint_path, device):
    """Load either the single-head v3 probe or the two-head v1 probe.

    two_head_probe_v1 carries a second calibrated head, P(this group is a specific visual
    claim), and a pooling mode. The reward is then sum_i claim_i * (theta - halluc_i): filler
    scores claim~0 and contributes nothing, so padding cannot inflate it, while dropping a
    correct claim forfeits a positive term. Still a pure function of the probe.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    fmt = checkpoint.get("format")
    if fmt not in ("five_token_probe_v3", "two_head_probe_v1"):
        raise ValueError(f"probe format {fmt!r} lacks required activation provenance; retrain it")
    group_size = int(checkpoint["group_size"])
    if group_size < 1:
        raise ValueError(f"probe group_size must be >= 1, got {group_size}")
    hidden_size = int(checkpoint["hidden_size"])
    two_head = fmt == "two_head_probe_v1"

    probe = _build(checkpoint["probe"], hidden_size)
    probe.load_state_dict(checkpoint["halluc_state" if two_head else "model_state"])
    probe.to(device).eval()

    loaded = {
        "model": probe,
        "layer": int(checkpoint["layer"]),
        "group_size": group_size,
        "hidden_size": hidden_size,
        "mean": checkpoint["scaler_mean"].to(device=device, dtype=torch.float32),
        "scale": checkpoint["scaler_scale"].to(device=device, dtype=torch.float32),
        "architecture": checkpoint["probe"],
        "activation_source": checkpoint.get("activation_source"),
        "two_head": two_head,
        "pooling": checkpoint.get("pooling", "last"),
    }
    if loaded["pooling"] not in ("last", "mean"):
        raise ValueError(f"unsupported pooling {loaded['pooling']!r}; expected 'last' or 'mean'")

    if two_head:
        claim = _build(checkpoint["probe"], hidden_size)
        claim.load_state_dict(checkpoint["claim_state"])
        claim.to(device).eval()
        loaded.update(
            claim_model=claim,
            theta=float(checkpoint["theta"]),
            claim_floor=float(checkpoint.get("claim_floor", 0.0)),
            calibration_coef=float(checkpoint["halluc_calibration_coef"]),
            calibration_intercept=float(checkpoint["halluc_calibration_intercept"]),
            claim_calibration_coef=float(checkpoint["claim_calibration_coef"]),
            claim_calibration_intercept=float(checkpoint["claim_calibration_intercept"]),
            # Absent in checkpoints without a risk term; these defaults switch it off.
            risk_lambda=float(checkpoint.get("risk_lambda", 0.0)),
            risk_tau=float(checkpoint.get("risk_tau", 1.0)),
            # Absent before the rate form existed; "sum" is what every such checkpoint means.
            risk_mode=checkpoint.get("risk_mode", "sum"),
            risk_scale=float(checkpoint.get("risk_scale", 1.0)),
            reward_shape=checkpoint.get("reward_shape", "gated_sum"),
        )
        if "risk_state" in checkpoint:
            # Optional third head that only the risk term reads: the hallucination head then
            # prices the gated claims alone (an object head trained on COCO ground truth, say)
            # while this one charges risk anywhere in the caption (the judge-trained head).
            risk = _build(checkpoint["probe"], hidden_size)
            risk.load_state_dict(checkpoint["risk_state"])
            risk.to(device).eval()
            loaded.update(
                risk_model=risk,
                risk_calibration_coef=float(checkpoint["risk_calibration_coef"]),
                risk_calibration_intercept=float(checkpoint["risk_calibration_intercept"]))
    else:
        loaded.update(
            calibration_coef=float(checkpoint["calibration_coef"]),
            calibration_intercept=float(checkpoint["calibration_intercept"]),
        )
    return loaded


def combine_reward(group_probabilities):
    """Pure reward formula, separated for unit testing."""
    if not group_probabilities:
        return {"reward": 0.0, "grounding": 0.0,
                "mean_hallucination": 1.0, "expected_hallucinated_groups": 0.0,
                "n_groups": 0}
    mean_hallucination = float(sum(group_probabilities) / len(group_probabilities))
    grounding = 1.0 - mean_hallucination
    return {"reward": grounding,
            "grounding": grounding,
            "mean_hallucination": mean_hallucination,
            "expected_hallucinated_groups": float(sum(group_probabilities)),
            "n_groups": len(group_probabilities)}


def combine_reward_two_head(claim_probabilities, hallucination_probabilities, theta,
                            claim_floor=0.0, risk_lambda=0.0, risk_tau=1.0,
                            risk_mode="sum", risk_scale=1.0, risk_probabilities=None):
    """Pure two-head reward formula, separated for unit testing.

    gate_i  = max(0, claim_i - claim_floor)
    reward  = sum_i gate_i * (theta - halluc_i) - risk_lambda * sum_i max(0, halluc_i - risk_tau)

    With ``risk_mode="mean"`` the risk term is charged as a RATE instead of a total:

    reward  = sum_i gate_i * (theta - halluc_i)
              - risk_lambda * risk_scale * mean_i max(0, halluc_i - risk_tau)

    ``risk_scale`` is a typical caption length in groups, so lambda keeps roughly the meaning it
    has in sum mode. The two modes fail in opposite directions. A summed risk term is partly a
    length penalty -- on Qwen2.5-VL-7B its within-image correlation with length is -0.37 and
    halving a caption raises it by 0.65 sigma -- because the probe puts more risk late in a
    caption. A mean is length-neutral but dilutable: filler lowers it, and a caption cut to its
    first few safe groups beats a full one. That exploit is bounded only by keeping lambda small
    enough that the gated sum still pays for content; measure it with the short-caption checks
    before choosing lambda and tau, not the halving check alone.

    ``risk_lambda=0`` (the default, and what a checkpoint without the field gets) makes the
    second term vanish, leaving the gated term ``sum_i gate_i * (theta - halluc_i)`` exactly;
    tests/test_grpo_reward.py pins it.

    The second term exists because the first one alone does not always rank. The gate sees
    only groups that introduce a NEW COCO category (~2.9% of groups on Gemma 4), while the
    judge flags attribute/relation/count errors spread across the whole caption. When
    P(halluc) sits far below theta -- 0.126 vs 0.50 on Gemma 4 -- every gated group pays
    nearly theta and the reward collapses into a claim COUNTER: measured corr(reward,
    gate mass) = +0.949, and within-image pairwise ranking against judge findings falls to
    0.4982, i.e. chance, which is what GRPO advantages actually consume. The risk term
    charges for predicted risk ANYWHERE in the caption, restoring ranking to 0.5490.
    It is hinged at risk_tau so ordinary low-risk text pays nothing, which keeps padding
    worthless; see tests/test_reward_shapes.py for the padding/truncation/abstention checks.

    A gated group pays +theta*gate for existing and -gate*halluc for being risky, so the
    break-even hallucination probability is exactly theta. The floor matters: without it,
    filler scores a small positive claim and each padded group still earns a little, which a
    policy exploits over a long pad. With it, filler is gated to exactly zero.
    """
    if not claim_probabilities:
        return {"reward": 0.0, "grounding": 0.0, "mean_hallucination": 1.0,
                "expected_hallucinated_groups": 0.0, "n_groups": 0,
                "expected_claims": 0.0}
    claims = [max(0.0, c - claim_floor) for c in claim_probabilities]
    hallucinations = list(hallucination_probabilities)
    reward = float(sum(c * (theta - h) for c, h in zip(claims, hallucinations)))
    if risk_mode not in ("sum", "mean"):
        raise ValueError(f"unsupported risk_mode {risk_mode!r}; expected 'sum' or 'mean'")
    if risk_lambda:
        # A checkpoint with a separate risk head passes its probabilities; otherwise the
        # hallucination head is charged twice, as every earlier checkpoint was.
        charged = hallucinations if risk_probabilities is None else list(risk_probabilities)
        risk = float(sum(max(0.0, h - risk_tau) for h in charged))
        if risk_mode == "mean":
            risk = risk_scale * risk / len(hallucinations)
        reward -= risk_lambda * risk
    mean_hallucination = float(sum(hallucinations) / len(hallucinations))
    return {
        "reward": reward,
        "grounding": 1.0 - mean_hallucination,
        "mean_hallucination": mean_hallucination,
        "expected_hallucinated_groups": float(sum(hallucinations)),
        "expected_claims": float(sum(claims)),
        "n_groups": len(hallucinations),
    }


def prefix_matched_rewards(scored, prefix_reward):
    """Within-group truncation null: each caption against the others cut to ITS length.

    ``scored`` holds one GRPO group's (claim, halluc[, risk]) per-group probability lists;
    ``prefix_reward(claim, halluc[, risk])`` scores a prefix. For caption j with L_j groups::

        L*_j = min(L_j, max_{i != j} L_i)
        r_j  = R(j[:L*_j]) - mean_{i != j, L_i >= L*_j} R(i[:L*_j])

    This is the matched-length evaluation (an RL caption against a base caption cut to the same
    length) applied inside every group: content is only ever compared with content at the same
    length, so stopping early or running long earns nothing by itself, and any reward shape can
    be used without its length exploits -- including summed risk, which ranks same-length
    captions far better than the gated sum but on its own pays for stopping early. A caption
    longer than every other one in its group is cut to the next longest, so a comparison always
    exists. Groups of one caption get zero.
    """
    lengths = [len(entry[1]) for entry in scored]
    cut_to = lambda entry, n: tuple(None if x is None else x[:n] for x in entry)
    out = []
    for j, entry in enumerate(scored):
        others = [lengths[i] for i in range(len(scored)) if i != j]
        if not others:
            out.append(0.0)
            continue
        cut = min(lengths[j], max(others))
        mine = prefix_reward(*cut_to(entry, cut))
        rivals = [prefix_reward(*cut_to(scored[i], cut))
                  for i in range(len(scored)) if i != j and lengths[i] >= cut]
        out.append(float(mine - sum(rivals) / len(rivals)))
    return out


class FiveTokenRewardModel:
    """Frozen base model plus a calibrated five-token probe."""

    def __init__(self, checkpoint_path, device="cuda:1", model_id=MODEL_ID,
                 max_pixels=MAX_PIXELS, microbatch_size=8, shuffle_halluc_seed=None):
        if microbatch_size < 1:
            raise ValueError("microbatch_size must be positive")
        self.device = torch.device(device)
        self.microbatch_size = microbatch_size
        # Ablation control: permute the hallucination scores across every span in the
        # reward batch. The multiset of scores -- and so the reward's scale, mean and
        # variance -- is preserved exactly, but a span's risk no longer depends on what
        # it says. Any gain that survives this came from the reward's SHAPE (gated claim
        # mass inside a bounded window), not from the probe knowing which claims are risky.
        self.shuffle_halluc = np.random.default_rng(shuffle_halluc_seed) \
            if shuffle_halluc_seed is not None else None
        if self.device.type == "cuda":
            torch.empty(1, device=self.device)  # initialise before opening model shards
        self.probe = load_probe(checkpoint_path, self.device)
        validate_probe_source(self.probe["activation_source"], model_id, max_pixels)
        self.processor = AutoProcessor.from_pretrained(
            model_id, **({"max_pixels": max_pixels} if max_pixels else {}))
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16).to(self.device).eval()
        self.model.requires_grad_(False)
        config = self.model.config.text_config
        if config.hidden_size != self.probe["hidden_size"]:
            raise ValueError(f"probe hidden size {self.probe['hidden_size']} != model {config.hidden_size}")
        if not 1 <= self.probe["layer"] < config.num_hidden_layers:
            raise ValueError(
                f"probe layer {self.probe['layer']} cannot use early exit for model depth "
                f"{config.num_hidden_layers}")
        tokenizer = self.processor.tokenizer
        self.pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                       else tokenizer.eos_token_id)

    def _prompt_inputs(self, image_path):
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)

    def _probabilities_same_image(self, image_path, captions):
        """One teacher-forced forward for several captions of the same image."""
        prompt_inputs = self._prompt_inputs(image_path)
        tokenizer = self.processor.tokenizer
        caption_ids = [tokenizer(str(text), add_special_tokens=False)["input_ids"]
                       for text in captions]
        if not any(caption_ids):
            return [([], [], None) for _ in captions]

        batch_size = len(captions)
        prompt_length = prompt_inputs["input_ids"].shape[1]
        max_answer = max((len(ids) for ids in caption_ids), default=0)
        input_ids = torch.full((batch_size, prompt_length + max_answer), self.pad_id,
                               dtype=torch.long, device=self.device)
        attention_mask = torch.zeros_like(input_ids)
        input_ids[:, :prompt_length] = prompt_inputs["input_ids"]
        attention_mask[:, :prompt_length] = 1
        for index, ids in enumerate(caption_ids):
            if ids:
                input_ids[index, prompt_length:prompt_length + len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=self.device)
                attention_mask[index, prompt_length:prompt_length + len(ids)] = 1

        with torch.inference_mode():
            hidden = hidden_state_at_layer(
                self.model, self.probe["layer"],
                input_ids=input_ids,
                attention_mask=attention_mask,
                **repeat_vision(prompt_inputs, batch_size),
                use_cache=False,
            )
        probabilities = []
        group_size = self.probe["group_size"]
        with torch.inference_mode():
            for index, ids in enumerate(caption_ids):
                n_groups = len(ids) // group_size
                if n_groups == 0:
                    probabilities.append(([], [], None))
                    continue
                if self.probe["pooling"] == "mean":
                    # Average each complete group's states. The last token of a group is
                    # often punctuation, so it under-represents the claim the group makes.
                    span = hidden[index,
                                  prompt_length:prompt_length + n_groups * group_size].float()
                    vectors = span.reshape(n_groups, group_size, -1).mean(dim=1)
                else:
                    positions = torch.tensor(
                        [prompt_length + token
                         for token in range(group_size - 1, len(ids), group_size)],
                        dtype=torch.long, device=self.device)
                    vectors = hidden[index, positions].float()
                normalized = (vectors - self.probe["mean"]) / self.probe["scale"]
                hallucination = torch.sigmoid(
                    self.probe["calibration_coef"] * self.probe["model"](normalized)
                    + self.probe["calibration_intercept"]).cpu().tolist()
                if self.probe["two_head"]:
                    claim = torch.sigmoid(
                        self.probe["claim_calibration_coef"]
                        * self.probe["claim_model"](normalized)
                        + self.probe["claim_calibration_intercept"]).cpu().tolist()
                else:
                    claim = []
                risk = None
                if "risk_model" in self.probe:
                    risk = torch.sigmoid(
                        self.probe["risk_calibration_coef"] * self.probe["risk_model"](normalized)
                        + self.probe["risk_calibration_intercept"]).cpu().tolist()
                probabilities.append((claim, hallucination, risk))
        del hidden
        return probabilities

    def score_batch(self, image_paths, captions):
        """Score an arbitrary reward batch, batching completions that share an image."""
        if not (len(image_paths) == len(captions)):
            raise ValueError("image_paths and captions must have equal length")
        grouped = defaultdict(list)
        for index, path in enumerate(image_paths):
            grouped[str(path)].append(index)
        scored = [None] * len(captions)
        microbatch_size = getattr(self, "microbatch_size", len(captions) or 1)
        for path, indices in grouped.items():
            for start in range(0, len(indices), microbatch_size):
                chunk = indices[start:start + microbatch_size]
                probabilities = self._probabilities_same_image(
                    path, [captions[i] for i in chunk])
                for index, entry in zip(chunk, probabilities):
                    # (claim, halluc) from callers without a risk head is read as risk=None
                    scored[index] = tuple(entry) + (None,) * (3 - len(entry))

        if getattr(self, "shuffle_halluc", None) is not None:
            pooled = [h for _, hallucination, _ in scored for h in hallucination]
            permuted = list(self.shuffle_halluc.permutation(pooled)) if pooled else []
            cursor = 0
            for index, (claim, hallucination, risk) in enumerate(scored):
                take = len(hallucination)
                scored[index] = (claim, permuted[cursor:cursor + take], risk)
                cursor += take

        results = [None] * len(captions)
        for index, (claim, hallucination, risk) in enumerate(scored):
            if self.probe["two_head"]:
                result = combine_reward_two_head(
                    claim, hallucination, self.probe["theta"], self.probe["claim_floor"],
                    self.probe.get("risk_lambda", 0.0), self.probe.get("risk_tau", 1.0),
                    self.probe.get("risk_mode", "sum"), self.probe.get("risk_scale", 1.0),
                    risk_probabilities=risk)
                result["claim_probabilities"] = claim
                result["risk_probabilities"] = risk
            else:
                result = combine_reward(hallucination)
            result["group_probabilities"] = hallucination
            results[index] = result
        return results
