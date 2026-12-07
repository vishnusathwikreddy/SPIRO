"""TRL 0.29 compatibility fixes, applied on import: Qwen M-RoPE token types (below) and Gemma 4
image positions (``patch_image_position_ids``).

Align Qwen M-RoPE token types with TRL's left-padded input ids.

TRL 0.29 builds ``mm_token_type_ids`` from a processor call with ``padding=True``
(the Qwen tokenizer pads *right*), then re-pads ``input_ids`` *left* before both
generation and the log-prob forward, forwarding the token types unchanged
(``grpo_trainer.py`` lines 1246, 1310 and 1760).  With heterogeneous image
resolutions the two disagree:

* generation -- ``get_rope_index`` slices the right-padded types with a
  left-padded mask and dies on a shape mismatch;
* log-prob forward -- ``compute_3d_position_ids`` silently builds M-RoPE
  positions from the wrong token types.

Deriving the types from ``input_ids`` at both entry points keeps them aligned by
construction, whatever the caller padded.  For an already-aligned caller this
reproduces the processor's own tensor, so the override is a no-op there.
Covered by ``tests/test_grpo_mrope.py``.
"""
import inspect

import torch


def token_types_from_ids(config, input_ids):
    token_types = torch.zeros_like(input_ids)
    token_types[input_ids == config.image_token_id] = 1
    video_token_id = getattr(config, "video_token_id", None)
    if video_token_id is not None:
        token_types[input_ids == video_token_id] = 2
    return token_types


def patch_entry_point(cls, name):
    original = getattr(cls, name)
    if getattr(original, "_probe_mrope_patched", False):
        return
    signature = inspect.signature(original)

    def wrapped(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        input_ids = bound.arguments.get("input_ids")
        has_vision = (bound.arguments.get("image_grid_thw") is not None
                      or bound.arguments.get("video_grid_thw") is not None)
        if input_ids is not None and has_vision:
            bound.arguments["mm_token_type_ids"] = token_types_from_ids(self.config, input_ids)
        return original(*bound.args, **bound.kwargs)

    wrapped._probe_mrope_patched = True
    setattr(cls, name, wrapped)


def patch_qwen_mrope():
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    patch_entry_point(Qwen2_5_VLModel, "compute_3d_position_ids")  # log-prob forward
    patch_entry_point(Qwen2_5_VLModel, "get_rope_index")           # generation prefill


def per_sample(value, n):
    if isinstance(value, torch.Tensor):
        return value.dim() > 0 and value.size(0) == n
    return isinstance(value, list) and len(value) == n


def patch_image_position_ids():
    """Carry Gemma 4's ``image_position_ids`` through TRL's log-prob passes.

    The Gemma 4 processor returns one row of patch positions per image, and the vision tower needs
    them.  TRL forwards every processor output to ``_get_per_token_logps_and_entropies``, which has
    no such parameter (TypeError), and keeps only the multimodal keys it knows for the loss pass.
    Here the reference log-prob call records the tensor, the generation output keeps it (one row
    per sample, so TRL shuffles and splits it with the rest of the batch), the loss pass reads it
    back, and each log-prob chunk hands its own rows to the model.  Without the key, every method
    runs TRL's code unchanged.
    """
    from trl import GRPOTrainer
    if getattr(GRPOTrainer, "_probe_image_positions_patched", False):
        return
    key = "image_position_ids"
    logps = GRPOTrainer._get_per_token_logps_and_entropies
    generate = GRPOTrainer._generate_and_score_completions
    loss = GRPOTrainer._compute_loss

    def logps_wrapped(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                      compute_entropy=False, **kwargs):
        positions = kwargs.pop(key, None)
        if positions is not None:
            self._image_positions_seen = positions
        else:
            positions = getattr(self, "_image_positions_loss", None)
        if positions is None:
            return logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size,
                         compute_entropy, **kwargs)
        n = input_ids.size(0)
        batch_size = batch_size or n
        all_logps, all_entropies = [], []
        for start in range(0, n, batch_size):
            rows = slice(start, start + batch_size)
            chunk = {k: v[rows] if per_sample(v, n) else v for k, v in kwargs.items()}
            hook = model.register_forward_pre_hook(
                lambda module, args, kw, p=positions[rows]: (args, {**kw, key: p}), with_kwargs=True)
            try:
                chunk_logps, chunk_entropies = logps(self, model, input_ids[rows], attention_mask[rows],
                                                     logits_to_keep, None, compute_entropy, **chunk)
            finally:
                hook.remove()
            all_logps.append(chunk_logps)
            all_entropies.append(chunk_entropies)
        return torch.cat(all_logps), (torch.cat(all_entropies) if compute_entropy else None)

    def generate_wrapped(self, inputs):
        self._image_positions_seen = None
        output = generate(self, inputs)
        if self._image_positions_seen is not None:
            output[key] = self._image_positions_seen
            self._image_positions_seen = None
        return output

    def loss_wrapped(self, model, inputs):
        self._image_positions_loss = inputs.get(key)
        try:
            return loss(self, model, inputs)
        finally:
            self._image_positions_loss = None

    GRPOTrainer._get_per_token_logps_and_entropies = logps_wrapped
    GRPOTrainer._generate_and_score_completions = generate_wrapped
    GRPOTrainer._compute_loss = loss_wrapped
    GRPOTrainer._probe_image_positions_patched = True



patch_qwen_mrope()
patch_image_position_ids()
