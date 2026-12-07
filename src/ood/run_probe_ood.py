"""Run the OOD / capability-tax suite for a probe-reward checkpoint.

Adds two things the bare eval_*.py scripts do not do, then delegates to them:

  1. VERIFIED ADAPTER LOAD. vlm.load_hf_model calls PeftModel.from_pretrained with
     no check that the LoRA weights landed. Under peft 0.18.1 these checkpoints can
     load with LoRA-B silently all-zero, which reads as a perfect "no capability
     tax". We compare nonzero LoRA-B tensors in the live model against the
     checkpoint file, repair from the file if they disagree, and hard-fail if the
     repair does not take.

  2. STRICT SAT SCORING. eval_sat.pick_option breaks a multi-option match by taking
     the LONGEST option, which inflates accuracy and does so unequally across arms
     (verbose arms hit more options). We re-score the written jsonl with no
     tiebreak -- ambiguous means no credit -- and record strict accuracy and the
     multi-hit rate next to the original numbers, which are left untouched so old
     runs stay comparable.

  CUDA_VISIBLE_DEVICES=0 python src/ood/run_probe_ood.py --backend qwen \
      --adapter <store>/runs/<run>/grpo/s42 --tag-prefix spiro_s42 --out-dir <store>/ood/<run>
  CUDA_VISIBLE_DEVICES=1 python src/ood/run_probe_ood.py --backend qwen \
      --base --tag-prefix base --out-dir <store>/ood/<run>   # base arm, same env (Qwen drifts ~0.006 across versions)
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import torch

# <store>/ood, beside the runs (git-ignored); PROBE_STORE moves it with the store.
DEFAULT_OUT = Path(os.environ.get("PROBE_STORE", HERE.resolve().parents[1] / "store")) / "ood"


# --------------------------------------------------------- verified adapter load
def _nonzero_lora_b(named_tensors):
    return sum(1 for name, t in named_tensors if "lora_B" in name and torch.count_nonzero(t).item())


def _install_verifying_loader(vlm):
    """Wrap vlm.load_hf_model so every adapter load is audited and repaired."""
    original = vlm.load_hf_model

    def loader(device="cuda:0", adapter=None, **kw):
        model = original(device=device, adapter=adapter, **kw)
        if adapter is None:
            print("[adapter] none (base model)", flush=True)
            return model

        from safetensors.torch import load_file
        from peft.utils.save_and_load import set_peft_model_state_dict

        state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        on_disk = _nonzero_lora_b(state.items())
        live = _nonzero_lora_b(model.named_parameters())
        print(f"[adapter] {adapter}\n[adapter] nonzero lora_B: file={on_disk} model={live}",
              flush=True)

        if live < on_disk:
            print("[adapter] mismatch -> restoring state dict explicitly", flush=True)
            set_peft_model_state_dict(model, state, adapter_name="default")
            live = _nonzero_lora_b(model.named_parameters())
            print(f"[adapter] after repair: model={live}", flush=True)

        if on_disk == 0:
            raise SystemExit(f"checkpoint has no nonzero lora_B tensors: {adapter}")
        if live < on_disk:
            raise SystemExit(
                f"adapter did not load: {live}/{on_disk} nonzero lora_B in the live model. "
                "Refusing to report a capability tax measured on the base model.")
        return model

    vlm.load_hf_model = loader


def _assert_family_matches(adapter, vlm):
    """Fail before any weights download if the adapter is for another backend.

    SPIRO_MODEL is read from the ambient environment by vlm.py, so a stale export
    (e.g. SPIRO_MODEL=gemma4_12b) would otherwise send a Qwen LoRA to a Gemma backbone.
    """
    cfg = json.load(open(Path(adapter) / "adapter_config.json"))
    trained_on = cfg["base_model_name_or_path"]
    if trained_on != vlm.MODEL_ID:
        raise SystemExit(
            f"backend mismatch: adapter was trained on {trained_on!r} but the "
            f"{vlm.BACKEND!r} backend loads {vlm.MODEL_ID!r}. "
            f"Pass --backend for the right family.")
    print(f"[adapter] family OK: {trained_on}", flush=True)


# ------------------------------------------------------------- strict SAT rescore
def _strict_pick(pred, options, sat):
    """eval_sat.pick_option with the longest-option tiebreak removed.

    Returns (selected|None, ambiguous). A multi-option hit is ambiguous and earns
    no credit, rather than silently resolving to the longest candidate.
    """
    canon = [(sat._canon(o), o) for o in options]
    for scope in (sat._answer_span(pred), pred):
        p = sat._canon(scope)
        for c, o in canon:
            if p == c:
                return o, False
        hits = [o for c, o in canon if sat._contains(p, c)]
        if len(hits) == 1:
            return hits[0], False
        if hits:
            return None, True
    return None, False


def rescore_sat_strict(jsonl_path, summary_path):
    """Add strict accuracy + multi-hit rate to a written SAT summary, in place."""
    import eval_sat as sat

    rows = [json.loads(line) for line in open(jsonl_path)]
    for r in rows:
        if not r["options"]:
            r["strict_correct"] = r["correct"]      # no options -> containment fallback, unchanged
            r["ambiguous"] = False
            continue
        selected, ambiguous = _strict_pick(r["answer"], r["options"], sat)
        r["strict_correct"] = selected is not None and sat._canon(selected) == sat._canon(r["gold"])
        r["ambiguous"] = ambiguous

    def agg(rs):
        n = len(rs)
        return {"n": n,
                "strict_accuracy": sum(r["strict_correct"] for r in rs) / n if n else 0.0,
                "multi_hit_rate": sum(r["ambiguous"] for r in rs) / n if n else 0.0}

    by = defaultdict(list)
    for r in rows:
        by[r["qtype"]].append(r)

    summary = json.load(open(summary_path))
    summary["strict"] = {"overall": agg(rows),
                         "by_qtype": {k: agg(v) for k, v in sorted(by.items())}}
    json.dump(summary, open(summary_path, "w"), indent=2)

    o, s = summary["overall"], summary["strict"]["overall"]
    print(f"[sat-strict] lenient {o['accuracy']:.4f} -> strict {s['strict_accuracy']:.4f}"
          f"  (multi-hit {s['multi_hit_rate']:.4f}, inflation "
          f"{o['accuracy'] - s['strict_accuracy']:+.4f})", flush=True)
    return summary


# --------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="LoRA dir; leave out and pass --base for the base arm")
    ap.add_argument("--base", action="store_true", help="evaluate the base model (no adapter)")
    ap.add_argument("--tag-prefix", required=True, help="names this arm's output files, e.g. spiro_s42 or base")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=None, help="N examples per benchmark (smoke test)")
    ap.add_argument("--benchmarks", default="countbench,sat,mtvqa")
    ap.add_argument("--shard", type=int, default=0, help="run only examples shard::num_shards")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split each benchmark across processes; merge with merge_ood_shards.py")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "qwen7b", "llava", "llava13b", "gemma4_12b"],
                    help="pinned explicitly; vlm.py otherwise reads a stale SPIRO_MODEL export")
    args = ap.parse_args()
    if not args.base and not args.adapter:
        raise SystemExit("give --adapter, or --base for the base model")

    # Must precede the vlm import: BACKEND is bound at module load from the env.
    os.environ["SPIRO_MODEL"] = args.backend
    import vlm

    adapter = None if (args.base or not args.adapter) else args.adapter
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if adapter:
        _assert_family_matches(adapter, vlm)
    _install_verifying_loader(vlm)

    print(f"=== OOD suite: arm='{args.tag_prefix}' adapter={adapter}\n"
          f"=== backend={vlm.BACKEND} model={vlm.MODEL_ID} out={out}", flush=True)

    wanted = args.benchmarks.split(",")
    common = dict(adapter=adapter, out_dir=str(out), limit=args.limit)
    sfx = f".shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    if args.num_shards > 1:
        common.update(shard=args.shard, num_shards=args.num_shards)

    if "countbench" in wanted:
        import eval_countbench
        eval_countbench.run(tag=f"{args.tag_prefix}_countbench{sfx}", **common)

    if "sat" in wanted:
        import eval_sat
        tag = f"{args.tag_prefix}_sat{sfx}"
        eval_sat.run(tag=tag, split="trainval", **common)
        if not sfx:      # sharded runs are rescored after merge_ood_shards.py joins them
            rescore_sat_strict(out / f"{tag}.jsonl", out / f"{tag}.summary.json")

    if "mtvqa" in wanted:
        import eval_mtvqa
        eval_mtvqa.run(tag=f"{args.tag_prefix}_mtvqa{sfx}", split="test", **common)

    print(f"\n=== done: {args.tag_prefix} -> {out}", flush=True)


if __name__ == "__main__":
    main()
