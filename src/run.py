"""One entrypoint for the whole pipeline, addressed by run name.

    python src/run.py --run qwen3b --config cfg/qwen2.5-vl-3b.json   # create + plan
    python src/run.py --run qwen3b                                   # replan / resume
    python src/run.py --run qwen3b --execute                         # actually do it

Planning is the DEFAULT and executing needs --execute, because four of these stages cost GPU
hours or judge API spend and the composed command is the thing worth checking first. A plan
prints, for every stage, whether it is done / stale / pending and the exact argv that would
run -- copy any one of them and run it by hand, the orchestrator holds no secret state.

Every stage writes below runs/<name>/ and is addressed from that run name. Per-image
stages resume by checking their expected image files; single-output stages use run.json plus
their output marker. A stale stage REFUSES rather than silently rebuilding. Config is frozen
at creation for the same reason -- passing a different --config
to an existing run is an error, not an update, so a half-migrated run cannot exist.
"""
import argparse
import copy
import json
import os
import subprocess
import shlex
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]

import runlib as R

DEFAULTS = {
    "model": "llava-hf/llava-1.5-7b-hf",
    "gpus": "0,1",
    # new_data/coco_v2: train splits from train2014, test splits from the val2014 images in
    # val2017 (src/prepare/prepare_coco.py).
    "datasets": {
        "probe_train": {"manifest": "new_data/coco_v2/probe_train.json",
                        "num_rollouts": 8, "greedy": False, "acts": True},
        "probe_test": {"manifest": "new_data/coco_v2/probe_test.json",
                       "num_rollouts": 8, "greedy": False, "acts": True},
        "rl_test_base": {"manifest": "new_data/coco_v2/rl_test.json",
                         "num_rollouts": 1, "greedy": True, "acts": False},
    },
    # max_pixels caps a variable-resolution processor (Qwen); null keeps the processor
    # default, which is what a fixed-resolution model such as LLaVA needs.
    "rollout": {"max_new_tokens": 512, "max_pixels": None,
                "temperature": 1.0, "top_p": 0.95},
    "judge": {"model": "gpt-5.1", "sys_file": "src/extract/judge_v3.txt",
              "detail": "high", "concurrency": 16},
    "labels": {"splits": ["probe_train", "probe_test"], "group_size": 5,
               "types": "object,attribute,count,relation", "min_confidence": "low"},
    "probes": {"train_split": "probe_train", "test_split": "probe_test",
               "probes": "logreg,mlp", "layers": "all", "calib_fraction": 0.1,
               "logreg_epochs": 20, "mlp_epochs": 3, "batch_size": 1024,
               "lr": 1e-3, "weight_decay": 1e-4, "device": "cuda:0"},
    # Only the FIRST mention of a COCO category counts as a claim; restatements become hard
    # negatives. Without this the claim head scores a repeat above a first mention and the
    # reward pays for padding.
    "dedup": {"splits": ["probe_train", "probe_test"]},
    # layer must be the one rollout_acts.py extracts, 3L/4: 24 for the default 32-layer LLaVA;
    # Qwen2.5-VL-3B has L=36, so 27. theta .. risk_scale are only the parameters written into
    # the twohead checkpoint; the SPIRO reward's own are set in "reward" below.
    "twohead": {"layer": 24, "probe": "mlp", "pooling": "mean", "theta": 0.5,
                "claim_floor": 0.35, "risk_lambda": 0.0, "risk_tau": 1.0,
                # "mean" charges risk as a rate (length-neutral, dilutable); see
                # grpo_reward.combine_reward_two_head
                "risk_mode": "sum", "risk_scale": 1.0,
                "repeat_weight": 10.0, "calib_fraction": 0.1,
                "epochs": 0, "batch_size": 1024, "lr": 1e-3, "weight_decay": 1e-4,
                "device": "cuda:0"},
    # The SPIRO reward (the paper's Eq. 1), built from the twohead checkpoint when grpo.reward
    # is "spiro". reward:object trains the object probe p_o on first mentions of COCO categories
    # (train_object_head.py; epochs/lr/weight_decay/batch_size/calib_fraction are its training
    # settings). reward then sets the reward parameters and makes the twohead's judge-trained
    # head the hallucination probe p_h (reshape_twohead.py). Paper notation: claim_floor = tau,
    # theta = theta, risk_lambda = lambda, risk_tau = tau_r.
    "reward": {"claim_floor": 0.35, "theta": 0.3, "risk_lambda": 0.1, "risk_tau": 0.35,
               "epochs": 3, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256,
               "calib_fraction": 0.1, "device": "cuda:0"},
    # reward "spiro" takes the SPIRO reward above; "twohead" the gated two-head probe; "single"
    # probes/<probe>.pt, a mean over groups (dilution-hackable; not used in the paper).
    # length_control "prefix" scores each caption against the other captions of its image cut to
    # its own length (the paper's length-matched GRPO); null leaves rewards as they are.
    "grpo": {"reward": "twohead", "probe": "logreg_layer24", "length_control": None,
             "manifest": "new_data/coco_v2/rl_train.json",
             "n_images": 3000, "steps": 750, "num_generations": 8, "batch_size": 8,
             "grad_accum": 2, "max_completion_length": 512, "lr": 1e-5, "beta": 0.04,
             "reward_device": "cuda:1", "colocate_reward": True,
             "reward_microbatch_size": 8, "save_steps": 50, "seed": 42,
             # seeds: one grpo + eval chain per seed (grpo:s42, eval:rollout:s42, ...), all
             # sharing the probe stages; null keeps the single "grpo" stage trained on "seed".
             # processes: GRPO ranks, one per GPU in "gpus" when null. 1 trains a seed on one
             # card with the reward colocated, so two seeds share a two-GPU job; the caller
             # picks the card with CUDA_VISIBLE_DEVICES.
             "seeds": None, "processes": None,
             # arms: GRPO runs that differ from the run's reward only in the probe file,
             # {"<arm>": {"reward_probe": "<path>", "seeds": [42]}}, each seed its own chain
             # (grpo:<arm>:s42, eval:*:<arm>:s42) below grpo/<arm>/ and eval/<arm>/.
             "arms": {}},
    # checkpoint: the adapter eval captions with, the final one when null, else
    # grpo/checkpoint-<n> (the trainer keeps the last two). extra_checkpoints: more saved
    # checkpoints to caption and judge the same way, each as its own chain (eval:*:ck<n>)
    # below eval/ck<n>; secondary results beside the primary, fixed before training.
    "eval": {"base_split": "rl_test_base", "manifest": "new_data/coco_v2/rl_test.json",
             "bootstrap": 10000, "seed": 42, "checkpoint": None, "extra_checkpoints": []},
    # transfer: GRPO on another image set with this run's reward (the paper's DOCCI and Open
    # Images runs), {"<name>": {"train_manifest": ..., "test_manifest": ..., "seeds": [44],
    # "test_judge": {"sys_file": ...}, "test_main_seeds": [42, 43, 44]}}. Each seed trains
    # grpo:<name>:s<seed>, the main GRPO command with only --manifest changed, evaluated like a
    # main chain on the COCO test (eval/<name>/s<seed>/). Its own test images are captioned and
    # judged with the run's judge updated by test_judge: for the base model
    # (rollouts/<name>_test_base), the transfer-trained adapter (eval/<name>/s<seed>/<name>_test/)
    # and the COCO-trained adapter of each seed in test_main_seeds (eval/s<seed>/<name>_test/).
    # Entries can be added to an existing run.
    "transfer": {},
}
TRANSFER_KEYS = {"train_manifest", "test_manifest", "seeds", "test_judge", "test_main_seeds"}


def merge(base, over):
    """Deep merge for dicts, replace for everything else.

    An empty dict default (grpo.arms) is a map keyed by the run's own names, taken whole.
    """
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise SystemExit(f"unknown config key: {k}")
        nested = isinstance(v, dict) and isinstance(out[k], dict) and out[k]
        out[k] = merge(out[k], v) if nested else v
    return out


# twohead keys added after runs were frozen. load_config fills them in from DEFAULTS, so a
# frozen run now carries them; left in the stage cfg they would change its fingerprint and
# mark twohead and everything downstream stale. At their defaults they change nothing the
# stage produces, so they are fingerprinted only when a run sets them to something else.
TWOHEAD_LATE_KEYS = {"risk_mode": "sum", "risk_scale": 1.0}
GRPO_LATE_KEYS = {"seeds": None, "processes": None, "arms": {}, "length_control": None}
EVAL_LATE_KEYS = {"checkpoint": None, "extra_checkpoints": []}


def without_late_defaults(section, late):
    return {k: v for k, v in section.items() if not (k in late and v == late[k])}


def twohead_fingerprint_cfg(th):
    return without_late_defaults(th, TWOHEAD_LATE_KEYS)


def manifest_ids(manifest):
    return R.manifest_ids(manifest)


def rollout_meta(cfg, ds):
    """The meta.json rollout_acts.py will write for this dataset config.

    Kept in one place so the dataset-vs-config check compares like with like.
    """
    r = cfg["rollout"]
    return {"model": cfg["model"], "adapter": ds.get("adapter"),
            "manifest": ds["manifest"], "manifest_sha256": R.manifest_sha256(ds["manifest"]),
            "prompt": "Describe this image in detail.",
            "n_rollouts_per_image": ds["num_rollouts"],
            "decoding": "greedy" if ds["greedy"] else "sampling",
            "temperature": None if ds["greedy"] else r["temperature"],
            "top_p": None if ds["greedy"] else r["top_p"],
            "max_new_tokens": r["max_new_tokens"], "max_pixels": r["max_pixels"],
            "acts": ds["acts"], "n_images": len(manifest_ids(ds["manifest"]))}


def rollout_cmd(cfg, ds, rundir):
    r = cfg["rollout"]
    # PROBE_ROLLOUT_GPUS spreads rollouts over more GPUs than the run's "gpus", which also sets
    # the GRPO process count and so cannot change once frozen. Shard count changes only which
    # seed samples an image, so it is not part of rollout_meta or any fingerprint.
    gpus = os.environ.get("PROBE_ROLLOUT_GPUS") or cfg["gpus"]
    cmd = ["src/extract/launch_rollout_acts.sh", gpus,
           "--model", cfg["model"], "--manifest", ds["manifest"], "--rundir", rundir,
           "--num_rollouts", str(ds["num_rollouts"]),
           "--max-new-tokens", str(r["max_new_tokens"]),
           "--max-pixels", str(r["max_pixels"] or 0)]
    if ds.get("adapter"):
        cmd += ["--adapter", ds["adapter"]]
    if ds["greedy"]:
        cmd += ["--greedy"]
    else:
        cmd += ["--temperature", str(r["temperature"]), "--top-p", str(r["top_p"])]
    if not ds["acts"]:
        cmd += ["--no-acts"]
    return cmd


def judge_cmd(cfg, rundir, outdir):
    j = cfg["judge"]
    return ["python", "src/extract/judge_openai.py", "--rundir", rundir, "--outdir", outdir,
            "--sys-file", j["sys_file"], "--model", j["model"], "--detail", j["detail"],
            "--concurrency", str(j["concurrency"])]


def plan(cfg, run):
    """Every stage in dependency order, each self-describing enough to check by eye."""
    rd = R.run_dir(run)
    out = []

    for key, ds in cfg["datasets"].items():
        d = R.rollout_dir(run, key)
        meta = rollout_meta(cfg, ds)
        out.append({"name": f"dataset:{key}", "needs": [], "dir": d,
                    "cfg": meta, "ids": R.manifest_ids(ds["manifest"]),
                    "meta": True, "extensions": ([".json", ".safetensors"] if ds["acts"] else [".json"]),
                    "cmd": rollout_cmd(cfg, ds, d)})
        jd = R.judged_dir(run, key, cfg["judge"])
        out.append({"name": f"judge:{key}", "needs": [f"dataset:{key}"],
                    "dir": jd, "cfg": dict(cfg["judge"], tag=R.judge_tag(cfg["judge"])),
                    "ids": R.manifest_ids(ds["manifest"]), "judge_source": d,
                    "cmd": judge_cmd(cfg, d, jd)})

    lab = cfg["labels"]
    for split in lab["splits"]:
        ds = cfg["datasets"][split]
        ldir = os.path.join(rd, "labels", split)
        out.append({"name": f"labels:{split}", "needs": [f"judge:{split}"],
                    "dir": ldir, "cfg": {k: lab[k] for k in
                                         ("group_size", "types", "min_confidence")},
                    "expect": os.path.join(ldir, "judge_labels.json"),
                    "cmd": ["python", "src/train/judge_labels.py",
                            "--rundir", R.rollout_dir(run, split),
                            "--judgedir", R.judged_dir(run, split, cfg["judge"]),
                            "--outdir", ldir, "--types", lab["types"],
                            "--min-confidence", lab["min_confidence"],
                            "--group-size", str(lab["group_size"])]})

    p = cfg["probes"]
    tr, te = p["train_split"], p["test_split"]
    pdir = os.path.join(rd, "probes")
    out.append({"name": "probes",
                "needs": [f"labels:{tr}", f"labels:{te}"], "dir": pdir, "cfg": p,
                "cmd": ["python", "src/train/train_probes.py",
                        "--train-rundir", R.rollout_dir(run, tr),
                        "--train-labels", os.path.join(rd, "labels", tr),
                        "--test-rundir", R.rollout_dir(run, te),
                        "--test-labels", os.path.join(rd, "labels", te),
                        "--outdir", pdir, "--probes", p["probes"], "--layers", p["layers"],
                        "--calib-fraction", str(p["calib_fraction"]),
                        "--logreg-epochs", str(p["logreg_epochs"]),
                        "--mlp-epochs", str(p["mlp_epochs"]),
                        "--batch-size", str(p["batch_size"]), "--lr", str(p["lr"]),
                        "--weight-decay", str(p["weight_decay"]),
                        "--device", p["device"]],
                "expect": os.path.join(pdir, "results.json")})

    ded = cfg["dedup"]
    unknown_splits = [s for s in ded["splits"] if s not in lab["splits"]]
    if unknown_splits:
        raise SystemExit(f"dedup splits not labelled: {unknown_splits}; "
                         f"labels.splits={lab['splits']}")
    for split in ded["splits"]:
        ddir = os.path.join(rd, "dedup", split)
        out.append({"name": f"dedup:{split}", "needs": [f"labels:{split}"], "dir": ddir,
                    "cfg": {"split": split, "group_size": lab["group_size"]},
                    "expect": os.path.join(ddir, f"{split}_coco_first.npy"),
                    "cmd": ["python", "src/train/dedup_claim_labels.py",
                            "--rundir", R.rollout_dir(run, split),
                            "--judgedir", os.path.join(rd, "labels", split),
                            "--outdir", ddir, "--split", split]})

    th = cfg["twohead"]
    # Both heads read the same hidden states as the probes stage, so they share its splits
    # rather than carrying a second copy that could drift out of step with it.
    if not {tr, te} <= set(ded["splits"]):
        raise SystemExit(f"twohead needs dedup labels for {tr} and {te}; "
                         f"dedup.splits={ded['splits']}")
    tdir = os.path.join(rd, "twohead")
    twohead_ckpt = os.path.join(tdir, f"twohead_{th['probe']}_layer{th['layer']}.pt")
    out.append({"name": "twohead", "needs": [f"dedup:{tr}", f"dedup:{te}"],
                "dir": tdir, "cfg": dict(twohead_fingerprint_cfg(th), train_split=tr,
                                         test_split=te),
                "expect": twohead_ckpt,
                "cmd": ["python", "src/train/train_twohead_probe.py",
                        "--train-rundir", R.rollout_dir(run, tr),
                        "--train-labels", os.path.join(rd, "labels", tr),
                        "--train-dedup", os.path.join(rd, "dedup", tr),
                        "--test-rundir", R.rollout_dir(run, te),
                        "--test-labels", os.path.join(rd, "labels", te),
                        "--test-dedup", os.path.join(rd, "dedup", te),
                        "--train-split", tr, "--test-split", te,
                        "--outdir", tdir, "--layer", str(th["layer"]),
                        "--probe", th["probe"], "--pooling", th["pooling"],
                        "--theta", str(th["theta"]),
                        "--claim-floor", str(th["claim_floor"]),
                        "--risk-lambda", str(th["risk_lambda"]),
                        "--risk-tau", str(th["risk_tau"]),
                        "--repeat-weight", str(th["repeat_weight"]),
                        "--calib-fraction", str(th["calib_fraction"]),
                        "--epochs", str(th["epochs"]),
                        "--batch-size", str(th["batch_size"]), "--lr", str(th["lr"]),
                        "--weight-decay", str(th["weight_decay"]),
                        "--device", th["device"],
                        "--risk-mode", th["risk_mode"], "--risk-scale", str(th["risk_scale"])]})

    g = cfg["grpo"]
    if g["reward"] not in ("spiro", "twohead", "single"):
        raise SystemExit(f"grpo.reward must be 'spiro', 'twohead' or 'single', got {g['reward']!r}")

    odir = os.path.join(rd, "object_head")
    object_ckpt = os.path.join(odir, "object_head.pt")
    rwdir = os.path.join(rd, "reward")
    spiro_ckpt = os.path.join(rwdir, "spiro_reward.pt")
    if g["reward"] == "spiro":
        rw = cfg["reward"]
        manifest_dirs = {os.path.dirname(cfg["datasets"][s]["manifest"]) for s in (tr, te)}
        if len(manifest_dirs) != 1:
            raise SystemExit(f"reward: the {tr} and {te} manifests must share one directory "
                             f"(train_object_head.py --manifests), got {sorted(manifest_dirs)}")
        out.append({"name": "reward:object", "needs": ["twohead"], "dir": odir,
                    "cfg": {k: rw[k] for k in ("epochs", "lr", "weight_decay", "batch_size",
                                               "calib_fraction")},
                    "expect": object_ckpt,
                    # --theta is only recorded in this intermediate file; the reward stage sets it.
                    "cmd": ["python", "src/train/train_object_head.py",
                            "--twohead", twohead_ckpt, "--cache", tdir,
                            "--rollouts", os.path.join(rd, "rollouts"),
                            "--labels", os.path.join(rd, "labels"),
                            "--manifests", manifest_dirs.pop(), "--theta", str(rw["theta"]),
                            "--epochs", str(rw["epochs"]), "--lr", str(rw["lr"]),
                            "--weight-decay", str(rw["weight_decay"]),
                            "--batch-size", str(rw["batch_size"]),
                            "--calib-fraction", str(rw["calib_fraction"]),
                            "--device", rw["device"], "--out", object_ckpt]})
        out.append({"name": "reward", "needs": ["reward:object"], "dir": rwdir,
                    "cfg": {k: rw[k] for k in ("claim_floor", "theta", "risk_lambda", "risk_tau")},
                    "expect": spiro_ckpt,
                    "cmd": ["python", "src/train/reshape_twohead.py",
                            "--src", object_ckpt, "--out", spiro_ckpt,
                            "--claim-floor", str(rw["claim_floor"]), "--theta", str(rw["theta"]),
                            "--risk-lambda", str(rw["risk_lambda"]),
                            "--risk-tau", str(rw["risk_tau"]),
                            "--risk-mode", "sum", "--risk-scale", "1.0",
                            "--risk-head-from", twohead_ckpt]})

    reward_stage = {"spiro": "reward", "twohead": "twohead", "single": "probes"}[g["reward"]]
    reward_probe = {"spiro": spiro_ckpt, "twohead": twohead_ckpt,
                    "single": os.path.join(pdir, g["probe"] + ".pt")}[g["reward"]]
    processes = g["processes"] or len(cfg["gpus"].split(","))
    e = cfg["eval"]
    base = cfg["datasets"][e["base_split"]]

    # Without seeds this is the single chain every earlier run has (grpo, eval:*), at the same
    # paths and fingerprints. With seeds each seed gets its own chain below grpo/s<seed> and
    # eval/s<seed>, and its fingerprint carries its own seed rather than the whole list, so
    # adding a seed later leaves the finished ones done. Each arm adds chains below
    # grpo/<arm>/s<seed> trained on its own probe file; neither the arm list nor another arm
    # enters a chain's fingerprint, so adding an arm leaves every finished chain done.
    chains = [([] if seed is None else [f"s{seed}"], seed, reward_probe, [reward_stage], {})
              for seed in g["seeds"] or [None]]
    for arm, spec in sorted(g["arms"].items()):
        unknown = set(spec) - {"reward_probe", "seeds", "length_control", "lr"}
        if unknown or not spec.get("reward_probe") or not spec.get("seeds"):
            raise SystemExit(f"grpo.arms.{arm} takes reward_probe and seeds (optionally "
                             f"length_control, lr), got {sorted(spec)}")
        if not os.path.isfile(spec["reward_probe"]):
            raise SystemExit(f"grpo.arms.{arm}: no probe file {spec['reward_probe']}")
        # The file is fingerprinted by content: the arm's probe is made outside the pipeline,
        # so a changed file has to mark the arm stale by itself.
        extra = {"arm": arm, "reward_probe": spec["reward_probe"],
                 "reward_probe_sha256": R.file_sha256(spec["reward_probe"])}
        # Only set when the arm asks, so arms written before these keys keep their fingerprints.
        extra.update({k: spec[k] for k in ("length_control", "lr") if k in spec})
        chains += [([arm, f"s{seed}"], seed, spec["reward_probe"], [], extra)
                   for seed in spec["seeds"]]
    transfer = cfg["transfer"]
    for name, spec in sorted(transfer.items()):
        check_transfer(cfg, name, spec)
        chains += [([name, f"s{seed}"], seed, reward_probe, [reward_stage],
                    {"transfer": name, "manifest": spec["train_manifest"]})
                   for seed in spec["seeds"]]
    for tag, seed, probe_file, needs, extra in chains:
        sfx = "".join(":" + t for t in tag)
        gcfg = without_late_defaults(g, GRPO_LATE_KEYS)
        gcfg.pop("arms", None)
        if seed is not None:
            gcfg = dict({k: v for k, v in gcfg.items() if k != "seeds"}, seed=seed, **extra)
        gdir = os.path.join(rd, "grpo", *tag)
        gcmd = ["accelerate", "launch", "--num_processes", str(processes),
                "src/rl/train_grpo.py", "--manifest", gcfg["manifest"],
                "--model", cfg["model"],
                "--max-pixels", str(cfg["rollout"]["max_pixels"] or 0),
                "--probe", probe_file, "--out", gdir,
                "--reward-device", g["reward_device"],
                "--reward-microbatch-size", str(g["reward_microbatch_size"]),
                "--n-images", str(g["n_images"]), "--steps", str(g["steps"]),
                "--num-generations", str(g["num_generations"]),
                "--batch-size", str(g["batch_size"]), "--grad-accum", str(g["grad_accum"]),
                "--max-completion-length", str(g["max_completion_length"]),
                "--lr", str(gcfg["lr"]), "--beta", str(g["beta"]),
                "--seed", str(g["seed"] if seed is None else seed),
                "--save", "--save-steps", str(g["save_steps"]), "--log-completions"]
        if g["colocate_reward"]:
            gcmd += ["--allow-reward-policy-colocation"]
        if gcfg.get("length_control"):
            gcmd += ["--length-control", gcfg["length_control"]]
        out.append({"name": "grpo" + sfx, "needs": needs, "dir": gdir, "cfg": gcfg,
                    "cmd": gcmd, "expect": os.path.join(gdir, "adapter_model.safetensors")})

        edir = os.path.join(rd, "eval", *tag)
        chains = [(e["checkpoint"], sfx, edir)] + [
            (c, f"{sfx}:ck{c}", os.path.join(edir, f"ck{c}")) for c in e["extra_checkpoints"]]
        for checkpoint, esfx, cdir in chains:
            post = os.path.join(cdir, "post_greedy")
            pj = os.path.join(cdir, "judged", R.judge_tag(cfg["judge"]))
            arms = ["--pre-rollouts", R.rollout_dir(run, e["base_split"]),
                    "--pre-judged", R.judged_dir(run, e["base_split"], cfg["judge"]),
                    "--post-rollouts", post, "--post-judged", pj, "--manifest", e["manifest"]]
            adapter = (gdir if checkpoint is None
                       else os.path.join(gdir, f"checkpoint-{checkpoint}"))
            post_ds = dict(base, adapter=adapter)
            # Each chain fingerprints its own checkpoint, not the list, so adding an extra
            # checkpoint later leaves the finished chains done.
            ecfg = {k: v for k, v in e.items() if k not in EVAL_LATE_KEYS}
            if checkpoint is not None:
                ecfg["checkpoint"] = checkpoint
            out.append({"name": "eval:rollout" + esfx, "needs": ["grpo" + sfx], "dir": post,
                        "cfg": rollout_meta(cfg, post_ds), "ids": R.manifest_ids(e["manifest"]),
                        "meta": True, "extensions": [".json"],
                        "cmd": rollout_cmd(cfg, post_ds, post)})
            out.append({"name": "eval:judge" + esfx, "needs": ["eval:rollout" + esfx],
                        "dir": pj, "cfg": dict(cfg["judge"], tag=R.judge_tag(cfg["judge"])),
                        "ids": R.manifest_ids(e["manifest"]), "judge_source": post,
                        "cmd": judge_cmd(cfg, post, pj)})
            out.append({"name": "eval:compare" + esfx,
                        "needs": ["eval:judge" + esfx, f"judge:{e['base_split']}"],
                        "dir": cdir, "cfg": ecfg,
                        "cmd": ["python", "src/eval/compare_greedy_arms.py"] + arms +
                               ["--out", os.path.join(cdir, "report.json"),
                                "--tokenizer", cfg["model"],
                                "--bootstrap", str(e["bootstrap"]), "--seed", str(e["seed"])],
                        "expect": os.path.join(cdir, "report.json")})
    for name, spec in sorted(transfer.items()):
        out += transfer_test_stages(cfg, run, name, spec)
    return out


def check_transfer(cfg, name, spec):
    unknown = set(spec) - TRANSFER_KEYS
    missing = {"train_manifest", "test_manifest", "seeds"} - set(spec)
    if unknown or missing or not spec["seeds"]:
        raise SystemExit(f"transfer.{name} takes train_manifest, test_manifest, seeds and optionally "
                         f"test_judge and test_main_seeds, got {sorted(spec)}")
    not_main = set(spec.get("test_main_seeds", [])) - set(cfg["grpo"]["seeds"] or [])
    if not_main:
        raise SystemExit(f"transfer.{name}.test_main_seeds: {sorted(not_main)} are not grpo.seeds")
    if name in cfg["grpo"]["arms"] or f"{name}_test_base" in cfg["datasets"]:
        raise SystemExit(f"transfer.{name}: the name is already used by an arm or a dataset")
    unknown_judge = set(spec.get("test_judge", {})) - set(cfg["judge"])
    if unknown_judge:
        raise SystemExit(f"transfer.{name}.test_judge: unknown judge keys {sorted(unknown_judge)}")


def transfer_test_stages(cfg, run, name, spec):
    """Base, COCO-trained and transfer-trained captions of one transfer set's test images."""
    rd = R.run_dir(run)
    e = cfg["eval"]
    judge = dict(cfg["judge"], **spec.get("test_judge", {}))
    jcfg = dict(cfg, judge=judge)
    tag = R.judge_tag(judge)
    ids = R.manifest_ids(spec["test_manifest"])
    base = {"manifest": spec["test_manifest"], "num_rollouts": 1, "greedy": True, "acts": False}
    split = f"{name}_test_base"
    bdir, bjudged = R.rollout_dir(run, split), R.judged_dir(run, split, judge)
    out = [{"name": f"dataset:{split}", "needs": [], "dir": bdir, "cfg": rollout_meta(cfg, base),
            "ids": ids, "meta": True, "extensions": [".json"], "cmd": rollout_cmd(cfg, base, bdir)},
           {"name": f"judge:{split}", "needs": [f"dataset:{split}"], "dir": bjudged,
            "cfg": dict(judge, tag=tag), "ids": ids, "judge_source": bdir,
            "cmd": judge_cmd(jcfg, bdir, bjudged)}]
    chains = [[f"s{seed}"] for seed in spec.get("test_main_seeds", [])]
    chains += [[name, f"s{seed}"] for seed in spec["seeds"]]
    for chain in chains:
        sfx = "".join(":" + t for t in chain)
        adapter = os.path.join(rd, "grpo", *chain)
        cdir = os.path.join(rd, "eval", *chain, f"{name}_test")
        post, pj = os.path.join(cdir, "post_greedy"), os.path.join(cdir, "judged", tag)
        post_ds = dict(base, adapter=adapter)
        stage = f"{name}_test:"
        out += [{"name": stage + "rollout" + sfx, "needs": ["grpo" + sfx], "dir": post,
                 "cfg": rollout_meta(cfg, post_ds), "ids": ids, "meta": True,
                 "extensions": [".json"], "cmd": rollout_cmd(cfg, post_ds, post)},
                {"name": stage + "judge" + sfx, "needs": [stage + "rollout" + sfx], "dir": pj,
                 "cfg": dict(judge, tag=tag), "ids": ids, "judge_source": post,
                 "cmd": judge_cmd(jcfg, post, pj)},
                {"name": stage + "compare" + sfx, "needs": [stage + "judge" + sfx, f"judge:{split}"],
                 "dir": cdir, "cfg": {"manifest": spec["test_manifest"], "bootstrap": e["bootstrap"],
                                      "seed": e["seed"]},
                 "cmd": ["python", "src/eval/compare_greedy_arms.py",
                         "--pre-rollouts", bdir, "--pre-judged", bjudged,
                         "--post-rollouts", post, "--post-judged", pj,
                         "--manifest", spec["test_manifest"],
                         "--out", os.path.join(cdir, "report.json"), "--tokenizer", cfg["model"],
                         "--bootstrap", str(e["bootstrap"]), "--seed", str(e["seed"])],
                 "expect": os.path.join(cdir, "report.json")}]
    return out


def status_of(stage, prints, ledger):
    """Return done, pending, stale or conflict, with a human-readable reason."""
    fp = R.fingerprint({"cfg": stage["cfg"],
                        "up": {name: prints[name] for name in stage["needs"]}})
    prints[stage["name"]] = fp
    entry = ledger["stages"].get(stage["name"])

    # A fingerprint mismatch wins over completeness: existing bytes came from old inputs.
    if entry is not None and entry["fingerprint"] != fp:
        return fp, "stale", f"fingerprint changed since {entry['finished']}"

    meta_issue = None
    if stage.get("meta"):
        bad = R.meta_mismatches(stage["dir"], stage["cfg"])
        recoverable = {"meta.json is missing", "meta.json is unreadable"}
        if bad and bad[0] not in recoverable:
            return fp, "conflict", "; ".join(bad)
        meta_issue = bad

    if "ids" in stage:
        gap = (R.missing_judgements(stage["judge_source"], stage["dir"], stage["ids"])
               if stage.get("judge_source") else
               R.missing(stage["dir"], stage["ids"],
                         stage.get("extensions", [".json"])))
        if gap:
            why = f"{len(stage['ids']) - len(gap)}/{len(stage['ids'])} images"
            if ".safetensors" in stage.get("extensions", []):
                # rollout_acts.py teacher-forces these from their saved token ids on resume.
                captions_only = len(gap) - len(R.missing(stage["dir"], gap, [".json"]))
                if captions_only:
                    why += (f"; {captions_only} have captions but no activations "
                            f"(rebuilt from the saved token ids, not re-sampled)")
            return fp, "pending", why
        if meta_issue:
            return fp, "pending", meta_issue[0]
        return fp, "done", f"{len(stage['ids'])} images"

    if entry is None:
        return fp, "pending", "never run"
    expected = stage.get("expect")
    if expected and not os.path.isfile(expected):
        return fp, "pending", f"missing {os.path.basename(expected)}"
    return fp, "done", entry.get("summary", "")


def output_problem(stage):
    """Return why a successful process still failed its declared output contract."""
    if stage.get("meta"):
        bad = R.meta_mismatches(stage["dir"], stage["cfg"])
        if bad:
            return "; ".join(bad)
    if "ids" in stage:
        gap = (R.missing_judgements(stage["judge_source"], stage["dir"], stage["ids"])
               if stage.get("judge_source") else
               R.missing(stage["dir"], stage["ids"],
                         stage.get("extensions", [".json"])))
        if gap:
            return f"missing or invalid artifacts for {len(gap)} images"
    expected = stage.get("expect")
    if expected and not os.path.isfile(expected):
        return f"missing expected output {expected}"
    return None


def downstream_stages(stages, start):
    """The selected stage and its dependency descendants, in plan order."""
    selected = {start}
    for stage in stages:
        if any(need in selected for need in stage["needs"]):
            selected.add(stage["name"])
    return selected

def resolve_config(args):
    """Config is frozen at creation; a later --config that differs is an error."""
    ledger = R.load_ledger(args.run)
    given = merge(DEFAULTS, json.load(open(args.config))) if args.config else None
    if ledger is None:
        if given is None:
            raise SystemExit(f"run {args.run!r} does not exist; create it with --config FILE "
                             f"(pass an empty {{}} to take every default)")
        return given, None
    frozen_transfer = ledger["config"].get("transfer", {})
    if given is not None:
        without = lambda c: {k: v for k, v in c.items() if k != "transfer"}
        changed = [k for k in frozen_transfer if given["transfer"].get(k) != frozen_transfer[k]]
        if R.canonical(without(given)) != R.canonical(without(ledger["config"])) or changed:
            raise SystemExit(
                f"--config disagrees with the frozen config of run {args.run!r}.\n"
                f"  frozen: {R.ledger_path(args.run)}\n"
                f"A config change is a new run, not an update. Start a new --run, or drop "
                f"--config to resume this one. (New transfer entries are the one exception: "
                f"they may be added to an existing run.)")
        # Only new transfer entries get here; they add stages and change no existing one.
        added = {k: v for k, v in given["transfer"].items() if k not in frozen_transfer}
        if added:
            R.record_config(args.run, ledger, "transfer", dict(frozen_transfer, **added))
            print(f"added transfer entries to run {args.run!r}: {', '.join(sorted(added))}")
    # New DEFAULTS keys are filled in for a run frozen before they existed; values the run
    # already froze always win, so this extends an old config without unfreezing any of it.
    return merge(DEFAULTS, ledger["config"]), ledger

def captions_only(stages):
    """The dataset stages alone, sampling captions now and leaving activations for later.

    A stage whose config asks for activations runs with --defer-acts, which writes the
    captions and a meta.json that still says acts=true, and counts as done here once every
    caption .json exists. A normal plan then shows it pending with "captions but no
    activations", and resuming it teacher-forces them from the saved token ids rather than
    re-sampling, so captions judged in the meantime stay the ones the states belong to.
    """
    out = []
    for stage in stages:
        if not stage["name"].startswith("dataset:"):
            continue
        if ".safetensors" in stage.get("extensions", []):
            stage = dict(stage, extensions=[".json"], cmd=stage["cmd"] + ["--defer-acts"],
                         deferred=True)
        out.append(stage)
    return out


def command_for(stage, state):
    cmd = list(stage["cmd"])
    if state == "redo" and "ids" in stage:
        cmd.append("--overwrite")
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=R.validate_run_name)
    p.add_argument("--config", help="JSON of deviations from DEFAULTS; creation only")
    p.add_argument("--execute", action="store_true",
                   help="actually run pending stages (default: print the plan only)")
    p.add_argument("--stage", help="restrict to this one stage")
    p.add_argument("--redo-from", help="redo this stage and its dependency descendants")
    p.add_argument("--captions-only", action="store_true",
                   help="dataset stages only, text now and activations later (see captions_only)")
    args = p.parse_args()
    if args.stage and args.redo_from:
        p.error("--stage and --redo-from cannot be used together")
    if args.captions_only and args.redo_from:
        p.error("--captions-only and --redo-from cannot be used together")

    cfg, ledger = resolve_config(args)
    if ledger is None:
        ledger = {"run": args.run, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "git_commit": R.git_commit(), "config": cfg, "stages": {}}

    stages = plan(cfg, args.run)
    if args.captions_only:
        stages = captions_only(stages)
    names = [stage["name"] for stage in stages]
    if args.stage and args.stage not in names:
        raise SystemExit(f"unknown stage {args.stage!r}; known: {', '.join(names)}")
    if args.redo_from and args.redo_from not in names:
        raise SystemExit(f"unknown stage {args.redo_from!r}; known: {', '.join(names)}")
    redo = downstream_stages(stages, args.redo_from) if args.redo_from else set()

    prints, rows, todo, raw_states = {}, [], [], {}
    for stage in stages:
        fp, state, why = status_of(stage, prints, ledger)
        raw_states[stage["name"]] = state
        if stage["name"] in redo and state in ("done", "stale"):
            state, why = "redo", f"downstream of {args.redo_from}"
        if args.stage and stage["name"] != args.stage:
            state, why = "skip", "not --stage"
        elif args.stage:
            blocked_needs = [need for need in stage["needs"] if raw_states[need] != "done"]
            if blocked_needs:
                state = "blocked"
                why = f"unfinished dependencies: {', '.join(blocked_needs)}"
        rows.append((stage["name"], state, fp, why))
        if state in ("pending", "stale", "redo"):
            todo.append((stage, fp, state))

    print(f"\nrun {args.run}   store {R.run_dir(args.run)}   commit {ledger['git_commit']}")
    width = max(len(name) for name in names)
    print(f"\n{'stage'.ljust(width)}  {'state'.ljust(8)}  {'fp'.ljust(12)}  detail")
    print(f"{'-' * width}  {'-' * 8}  {'-' * 12}  {'-' * 40}")
    for name, state, fp, why in rows:
        print(f"{name.ljust(width)}  {state.ljust(8)}  {fp}  {why}")

    conflicts = [row for row in rows if row[1] == "conflict"]
    if conflicts:
        print("\nCONFLICT: existing artifacts contradict this run. Use a new run name "
              "for changed inputs; this run is intentionally immutable.")
        raise SystemExit(2)

    stale = [row for row in rows if row[1] == "stale"]
    if stale and not args.stage:
        print(f"\nSTALE: {', '.join(row[0] for row in stale)}")
        print(f"Their inputs changed since they last ran. Rerun with "
              f"--redo-from {stale[0][0]} to rebuild that stage and its descendants.")
        raise SystemExit(2)

    blocked = [row for row in rows if row[1] == "blocked"]
    if blocked:
        raise SystemExit(f"cannot run {blocked[0][0]}: {blocked[0][3]}")

    if not todo:
        print("\nnothing to do: every selected stage is done")
        return

    print(f"\n{len(todo)} stage(s) to run, in this order:")
    for stage, fp, state in todo:
        cmd = command_for(stage, state)
        print(f"\n  # {stage['name']}  ({state})  ->  {stage['dir']}")
        print(f"  cd {shlex.quote(R.ROOT)} && {shlex.join(cmd)}")

    if not args.execute:
        print("\nplan only. add --execute to run it.")
        R.record_stage(args.run, ledger)
        print(f"ledger: {R.ledger_path(args.run)}")
        return

    for stage, fp, state in todo:
        print(f"\n=== {stage['name']} ===", flush=True)
        os.makedirs(stage["dir"], exist_ok=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%S")
        cmd = command_for(stage, state)
        done = subprocess.run(cmd, cwd=R.ROOT)
        if done.returncode != 0:
            print(f"{stage['name']} exited {done.returncode}; stopping")
            R.record_stage(args.run, ledger)
            raise SystemExit(done.returncode)
        problem = output_problem(stage)
        if problem:
            print(f"{stage['name']} exited successfully but is incomplete: {problem}")
            R.record_stage(args.run, ledger)
            raise SystemExit(2)
        if stage.get("deferred"):
            # Not done: no ledger entry until a normal run has rebuilt the activations.
            print(f"{stage['name']}: captions complete, activations deferred")
            continue
        count = len(R.image_jsons(stage["dir"])) if "ids" in stage else 0
        R.record_stage(args.run, ledger, stage["name"], {
            "status": "done", "fingerprint": fp, "started": started,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "summary": f"{count} images" if count else os.path.basename(stage.get("expect", "")),
            "dir": stage["dir"], "cmd": shlex.join(cmd)})
    print(f"\ndone. ledger: {R.ledger_path(args.run)}")


if __name__ == "__main__":
    main()
