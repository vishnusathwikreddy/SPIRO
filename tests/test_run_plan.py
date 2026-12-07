"""CPU tests for run-name addressing: what goes stale, and what refuses.

The orchestrator's whole value is that a plan can be trusted without reading the code, so the
properties worth pinning are the ones a wrong answer would hide: a dump that contradicts the
config must stop the plan rather than queue work, and an edit to the judge system prompt must
reach every stage downstream of it.
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import run as RUN
import runlib as R


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A fresh artifact store; run.py reads it through runlib module globals."""
    monkeypatch.setattr(R, "STORE", str(tmp_path))
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    return tmp_path


def config(**over):
    return RUN.merge(RUN.DEFAULTS, over)


def states(cfg, run, ledger=None):
    ledger = ledger or {"stages": {}}
    prints, out = {}, {}
    for s in RUN.plan(cfg, run):
        fp, state, why = RUN.status_of(s, prints, ledger)
        out[s["name"]] = (state, fp)
    return out


def done_ledger(cfg, run):
    """A ledger claiming every stage finished at its current fingerprint."""
    led = {"run": run, "config": cfg, "git_commit": "test", "stages": {}}
    prints = {}
    for s in RUN.plan(cfg, run):
        fp, _, _ = RUN.status_of(s, prints, led)
        led["stages"][s["name"]] = {"status": "done", "fingerprint": fp,
                                    "finished": "2026-01-01T00:00:00", "dir": s["dir"]}
    return led


def test_merge_rejects_an_unknown_key():
    with pytest.raises(SystemExit):
        config(labls={"group_size": 5})


def test_merge_is_deep_and_leaves_siblings_alone():
    cfg = config(labels={"group_size": 10})
    assert cfg["labels"]["group_size"] == 10
    assert cfg["labels"]["min_confidence"] == RUN.DEFAULTS["labels"]["min_confidence"]


def test_empty_dataset_is_pending_not_done(store):
    assert states(config(), "r")["dataset:probe_train"][0] == "pending"


def test_dump_contradicting_the_config_is_a_conflict(store):
    """Wrong bytes are unfixable by rerunning, so this must not be reported as pending."""
    d = store / "runs" / "r" / "rollouts" / "probe_train"
    d.mkdir(parents=True)
    meta = RUN.rollout_meta(config(), RUN.DEFAULTS["datasets"]["probe_train"])
    json.dump(dict(meta, acts=False), open(d / "meta.json", "w"))
    state, _ = states(config(), "r")["dataset:probe_train"]
    assert state == "conflict"


def test_a_complete_dump_is_done(store):
    cfg = config(datasets={"probe_train": {"acts": False}})
    ds = cfg["datasets"]["probe_train"]
    d = store / "runs" / "r" / "rollouts" / "probe_train"
    d.mkdir(parents=True)
    json.dump(RUN.rollout_meta(cfg, ds), open(d / "meta.json", "w"))
    for image_id in R.manifest_ids(ds["manifest"]):
        (d / f"{image_id}.json").write_text(json.dumps(
            {"image_id": image_id, "rollouts": [{"rollout": 0, "text": "a"}]}))
    assert states(cfg, "r")["dataset:probe_train"][0] == "done"

def test_group_size_changes_the_label_and_probe_fingerprints():
    a = states(config(), "r")
    b = states(config(labels={"group_size": 10}), "r")
    assert a["labels:probe_train"][1] != b["labels:probe_train"][1]
    assert a["probes"][1] != b["probes"][1]
    assert a["dataset:probe_train"][1] == b["dataset:probe_train"][1]


def test_growing_a_manifest_invalidates_everything_trained_on_it(store, tmp_path):
    """The config is identical either way; only the image count differs."""
    small = tmp_path / "small.json"
    big = tmp_path / "big.json"
    ids = json.load(open(ROOT / "new_data" / "coco_v2" / "probe_train.json"))
    json.dump(ids[:10], open(small, "w"))
    json.dump(ids[:20], open(big, "w"))
    a = states(config(datasets={"probe_train": {"manifest": str(small)}}), "r")
    b = states(config(datasets={"probe_train": {"manifest": str(big)}}), "r")
    assert a["dataset:probe_train"][1] != b["dataset:probe_train"][1]
    assert a["probes"][1] != b["probes"][1]


def test_editing_the_judge_prompt_goes_stale_all_the_way_down(store, tmp_path):
    sysfile = tmp_path / "judge.txt"
    sysfile.write_text("rubric v1")
    cfg = config(judge={"sys_file": str(sysfile)})
    led = done_ledger(cfg, "r")
    assert all(s[0] != "stale" for s in states(cfg, "r", led).values())

    sysfile.write_text("rubric v2")
    after = states(cfg, "r", led)
    for name in ("labels:probe_train", "probes", "dedup:probe_train", "twohead", "grpo",
                 "eval:rollout", "eval:compare"):
        assert after[name][0] == "stale", name


def test_judge_tag_tracks_content_not_path(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("same")
    b.write_text("same")
    j = dict(RUN.DEFAULTS["judge"])
    assert R.judge_tag(dict(j, sys_file=str(a))) == R.judge_tag(dict(j, sys_file=str(b)))
    b.write_text("different")
    assert R.judge_tag(dict(j, sys_file=str(a))) != R.judge_tag(dict(j, sys_file=str(b)))


def test_every_stage_declares_a_dependency_that_exists():
    names = [s["name"] for s in RUN.plan(config(), "r")]
    for i, s in enumerate(RUN.plan(config(), "r")):
        for need in s["needs"]:
            assert need in names[:i], f"{s['name']} needs {need}, which is not earlier"


def test_every_artifact_directory_is_inside_the_named_run(store):
    root = R.run_dir("rigid-run")
    for stage in RUN.plan(config(), "rigid-run"):
        assert os.path.commonpath([root, stage["dir"]]) == root
        if stage.get("expect"):
            assert os.path.commonpath([root, stage["expect"]]) == root


def test_run_name_cannot_escape_the_store(store):
    for name in ("../escape", "/tmp/escape", "a/b", ".."):
        with pytest.raises(ValueError):
            R.run_dir(name)


def test_missing_declared_output_is_pending(store):
    cfg = config()
    ledger = done_ledger(cfg, "r")
    assert states(cfg, "r", ledger)["probes"][0] == "pending"


def test_redo_selects_only_dependency_descendants():
    stages = RUN.plan(config(), "r")
    selected = RUN.downstream_stages(stages, "dataset:probe_train")
    assert "judge:probe_train" in selected
    assert "probes" in selected
    assert "dataset:probe_test" not in selected
    assert "judge:rl_test_base" not in selected


def test_corrupt_per_image_json_is_pending(store):
    cfg = config(datasets={"probe_train": {"acts": False}})
    ds = cfg["datasets"]["probe_train"]
    d = Path(R.rollout_dir("r", "probe_train"))
    d.mkdir(parents=True)
    json.dump(RUN.rollout_meta(cfg, ds), open(d / "meta.json", "w"))
    for image_id in R.manifest_ids(ds["manifest"]):
        (d / f"{image_id}.json").write_text(json.dumps(
            {"image_id": image_id, "rollouts": [{"rollout": 0, "text": "a"}]}))
    first = R.manifest_ids(ds["manifest"])[0]
    (d / f"{first}.json").write_text("{")
    assert states(cfg, "r")["dataset:probe_train"][0] == "pending"


def test_corrupt_activation_is_missing_not_an_exception(tmp_path):
    (tmp_path / "1.json").write_text(json.dumps(
        {"image_id": 1, "rollouts": [{"rollout": 0, "text": "a"}]}))
    (tmp_path / "1.safetensors").write_bytes(b"interrupted")
    assert R.missing(str(tmp_path), [1], [".json", ".safetensors"]) == [1]


def test_redo_overwrites_only_per_image_stages():
    stages = {stage["name"]: stage for stage in RUN.plan(config(), "r")}
    assert RUN.command_for(stages["dataset:probe_train"], "redo")[-1] == "--overwrite"
    assert "--overwrite" not in RUN.command_for(stages["probes"], "redo")


def test_complete_images_without_meta_are_pending(store):
    cfg = config(datasets={"probe_train": {"acts": False}})
    ds = cfg["datasets"]["probe_train"]
    directory = Path(R.rollout_dir("r", "probe_train"))
    directory.mkdir(parents=True)
    for image_id in R.manifest_ids(ds["manifest"]):
        (directory / f"{image_id}.json").write_text(json.dumps(
            {"image_id": image_id, "rollouts": [{"rollout": 0, "text": "a"}]}))
    assert states(cfg, "r")["dataset:probe_train"][0] == "pending"


# --- the planner's completeness must match what the stage scripts would actually redo -------
# Two implementations exist on purpose: runlib restates the rollout check to avoid importing
# rollout_acts.py (4.4 s of torch) on every plan. Restating it means it can drift, and a
# planner that is more lenient than the script reports done, skips the stage, and preserves
# exactly the corruption the script's check exists to catch. These tests are that guard.

def _stage_module(relpath):
    import importlib.util
    spec = importlib.util.spec_from_file_location("sm_" + Path(relpath).stem, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_rollout(d, image_id, acts, rollouts=None, corrupt_acts=False, bad_json=False):
    import torch
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    if acts:
        p = d / f"{image_id}.safetensors"
        save_file({"h": torch.zeros(4, 5, 8), "qt": torch.zeros(5, 8)}, str(p))
        if corrupt_acts:
            size = p.stat().st_size
            with open(p, "r+b") as fh:
                fh.truncate(size // 2)
    body = "{not json" if bad_json else json.dumps(
        {"image_id": image_id, "path": "x.jpg", "n_rollouts": 1,
         "rollouts": rollouts if rollouts is not None else [{"rollout": 0, "text": "a"}]})
    (d / f"{image_id}.json").write_text(body)


@pytest.mark.parametrize("acts", [False, True])
@pytest.mark.parametrize("case", ["good", "bad_json", "wrong_id", "no_rollout_list",
                                  "corrupt_acts", "absent"])
def test_missing_agrees_with_rollout_acts_image_complete(tmp_path, acts, case):
    rollout_acts = _stage_module("src/extract/rollout_acts.py")
    d = tmp_path / "dump"
    d.mkdir()
    iid = 42
    if case == "good":
        _write_rollout(d, iid, acts)
    elif case == "bad_json":
        _write_rollout(d, iid, acts, bad_json=True)
    elif case == "wrong_id":
        _write_rollout(d, iid, acts)
        (d / f"{iid}.json").write_text(json.dumps({"image_id": 999, "rollouts": []}))
    elif case == "no_rollout_list":
        _write_rollout(d, iid, acts)
        (d / f"{iid}.json").write_text(json.dumps({"image_id": iid, "rollouts": "nope"}))
    elif case == "corrupt_acts":
        _write_rollout(d, iid, acts, corrupt_acts=True)
    # "absent" writes nothing

    exts = [".json", ".safetensors"] if acts else [".json"]
    planner_says_done = not R.missing(str(d), [iid], exts)
    script_says_done = rollout_acts.image_complete(str(d), iid, acts)
    assert planner_says_done == script_says_done, (
        f"{case} acts={acts}: planner done={planner_says_done}, script done={script_says_done}")


@pytest.mark.parametrize("raw,label", [
    ('{"hallucinations": []}', "clean reply"),
    ('{"hallucinations": [{"quote": "a hat"}]}', "reply with a finding"),
    ("__error__ APITimeoutError: Request timed out.", "retries exhausted on a timeout"),
    ("__error__ RateLimitError: 429", "retries exhausted on a 429"),
    ("sure, here you go", "not JSON at all"),
    ('{"other": 1}', "JSON without a hallucinations list"),
    (None, "raw is null"),
])
def test_missing_judgements_agrees_with_judge_openai_image_complete(tmp_path, raw, label):
    judge = _stage_module("src/extract/judge_openai.py")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(); out.mkdir()
    iid = 7
    (src / f"{iid}.json").write_text(json.dumps(
        {"image_id": iid, "path": "x.jpg", "rollouts": [{"rollout": 0, "text": "a"}]}))
    (out / f"{iid}.json").write_text(json.dumps(
        {"image_id": iid, "path": "x.jpg", "rollouts": [{"rollout": 0, "raw": raw}]}))

    planner_says_done = not R.missing_judgements(str(src), str(out), [iid])
    script_says_done = judge.image_complete(str(src / f"{iid}.json"), str(out))
    assert planner_says_done == script_says_done, (
        f"{label}: planner done={planner_says_done}, script done={script_says_done}")


def test_an_errored_reply_is_not_coverage(tmp_path):
    """The regression that motivated the guard: a lost rollout must not read as judged."""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(); out.mkdir()
    (src / "7.json").write_text(json.dumps(
        {"image_id": 7, "rollouts": [{"rollout": 0}, {"rollout": 1}]}))
    (out / "7.json").write_text(json.dumps({"image_id": 7, "rollouts": [
        {"rollout": 0, "raw": '{"hallucinations": []}'},
        {"rollout": 1, "raw": "__error__ RateLimitError: 429"}]}))
    assert R.missing_judgements(str(src), str(out), [7]) == [7]


def stage(cfg, name, run="r"):
    return next(s for s in RUN.plan(cfg, run) if s["name"] == name)


def test_grpo_reward_chooses_which_probe_stage_it_depends_on():
    """The reward the config asks for must be the one GRPO is handed, and the only one it waits
    on. Pointing at the wrong checkpoint is silent -- both are loadable probes."""
    two = stage(config(grpo={"reward": "twohead"}), "grpo")
    assert two["needs"] == ["twohead"]
    assert two["cmd"][two["cmd"].index("--probe") + 1].endswith("twohead/twohead_mlp_layer24.pt")

    single = stage(config(grpo={"reward": "single"}), "grpo")
    assert single["needs"] == ["probes"]
    assert single["cmd"][single["cmd"].index("--probe") + 1].endswith("probes/logreg_layer24.pt")


def test_an_unknown_grpo_reward_is_refused():
    with pytest.raises(SystemExit):
        RUN.plan(config(grpo={"reward": "mean"}), "r")


def test_dedup_cannot_ask_for_an_unlabelled_split():
    with pytest.raises(SystemExit):
        RUN.plan(config(dedup={"splits": ["probe_train", "rl_test_base"]}), "r")


def test_twohead_needs_dedup_labels_for_both_probe_splits():
    with pytest.raises(SystemExit):
        RUN.plan(config(dedup={"splits": ["probe_train"]}), "r")


def test_repeat_weight_reaches_the_trainer():
    """The hard-negative weight is the difference between a claim head that separates a first
    mention from a restatement and one that pays for padding, so it must not be dropped."""
    cmd = stage(config(twohead={"repeat_weight": 4.0}), "twohead")["cmd"]
    assert cmd[cmd.index("--repeat-weight") + 1] == "4.0"


def test_a_config_frozen_before_the_twohead_stage_existed_still_plans(store):
    """Old runs keep every value they froze and pick up defaults only for keys that did not
    exist when they were created."""
    frozen = config()
    for key in ("dedup", "twohead"):
        del frozen[key]
    frozen["grpo"] = {k: v for k, v in frozen["grpo"].items() if k != "reward"}
    migrated = RUN.merge(RUN.DEFAULTS, frozen)
    assert migrated["twohead"]["layer"] == RUN.DEFAULTS["twohead"]["layer"]
    assert migrated["grpo"]["steps"] == frozen["grpo"]["steps"]
    assert [s["name"] for s in RUN.plan(migrated, "r")].count("twohead") == 1


def test_rollout_gpus_override_changes_the_command_not_the_fingerprint(store, monkeypatch):
    before = states(config(), "r")
    monkeypatch.setenv("PROBE_ROLLOUT_GPUS", "0,1,2,3")
    stage = next(s for s in RUN.plan(config(), "r") if s["name"] == "dataset:probe_train")
    assert stage["cmd"][1] == "0,1,2,3"
    assert states(config(), "r") == before
    grpo = next(s for s in RUN.plan(config(), "r") if s["name"] == "grpo")
    assert grpo["cmd"][grpo["cmd"].index("--num_processes") + 1] == "2"


def test_seed_and_checkpoint_keys_at_their_defaults_change_no_fingerprint():
    """grpo.seeds, grpo.processes and eval.checkpoint arrived after runs were frozen; at their
    defaults they must leave the single grpo chain exactly as it was, names and fingerprints."""
    stages = {s["name"]: s for s in RUN.plan(config(), "r")}
    assert {"grpo", "eval:rollout", "eval:judge", "eval:compare"} <= set(stages)
    assert not any(":s" in name for name in stages)
    assert not {"seeds", "processes"} & set(stages["grpo"]["cfg"])
    assert "checkpoint" not in stages["eval:compare"]["cfg"]
    assert stages["grpo"]["dir"].endswith(os.path.join("r", "grpo"))
    assert stages["eval:rollout"]["cfg"]["adapter"] == stages["grpo"]["dir"]


def test_each_seed_gets_its_own_chain_and_adding_one_keeps_the_rest_done(store):
    cfg = config(grpo={"seeds": [42, 43]})
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    assert "grpo" not in stages and "eval:rollout" not in stages
    for seed in (42, 43):
        g = stages[f"grpo:s{seed}"]
        assert g["needs"] == ["twohead"]
        assert g["dir"].endswith(os.path.join("grpo", f"s{seed}"))
        assert g["cmd"][g["cmd"].index("--seed") + 1] == str(seed)
        assert g["cmd"][g["cmd"].index("--out") + 1] == g["dir"]
        assert stages[f"eval:rollout:s{seed}"]["needs"] == [f"grpo:s{seed}"]
        assert stages[f"eval:rollout:s{seed}"]["cfg"]["adapter"] == g["dir"]
        assert stages[f"eval:compare:s{seed}"]["expect"].endswith(
            os.path.join("eval", f"s{seed}", "report.json"))
    two = states(cfg, "r")
    three = states(config(grpo={"seeds": [42, 43, 44]}), "r")
    assert two["grpo:s42"][1] != two["grpo:s43"][1]
    assert all(three[name] == two[name] for name in two)


def test_processes_sets_the_rank_count_and_the_fingerprint():
    default = stage(config(), "grpo")
    one = stage(config(grpo={"processes": 1}), "grpo")
    assert one["cmd"][one["cmd"].index("--num_processes") + 1] == "1"
    assert default["cmd"][default["cmd"].index("--num_processes") + 1] == "2"
    assert states(config(grpo={"processes": 1}), "r")["grpo"][1] != states(config(), "r")["grpo"][1]


def test_eval_checkpoint_captions_with_that_checkpoint():
    s = stage(config(eval={"checkpoint": 250}), "eval:rollout")
    assert s["cfg"]["adapter"].endswith(os.path.join("grpo", "checkpoint-250"))
    assert s["cmd"][s["cmd"].index("--adapter") + 1] == s["cfg"]["adapter"]


def test_two_processes_recording_stages_keep_both_entries(store):
    """Two seeds finish in separate run.py processes that each loaded the ledger at start."""
    R.save_ledger("r", {"run": "r", "config": config(), "stages": {}})
    first, second = R.load_ledger("r"), R.load_ledger("r")
    R.record_stage("r", first, "grpo:s42", {"status": "done", "fingerprint": "a"})
    R.record_stage("r", second, "grpo:s43", {"status": "done", "fingerprint": "b"})
    R.record_stage("r", second)          # a failure path's save must not drop s42 either
    assert set(R.load_ledger("r")["stages"]) == {"grpo:s42", "grpo:s43"}


def test_an_extra_checkpoint_is_its_own_chain_beside_the_primary():
    cfg = config(grpo={"seeds": [42]}, eval={"extra_checkpoints": [250]})
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    primary, extra = stages["eval:rollout:s42"], stages["eval:rollout:s42:ck250"]
    assert primary["cfg"]["adapter"] == stages["grpo:s42"]["dir"]
    assert extra["cfg"]["adapter"] == os.path.join(stages["grpo:s42"]["dir"], "checkpoint-250")
    assert extra["needs"] == ["grpo:s42"]
    assert stages["eval:compare:s42:ck250"]["expect"].endswith(
        os.path.join("eval", "s42", "ck250", "report.json"))
    with_extra = states(cfg, "r")
    without = states(config(grpo={"seeds": [42]}), "r")
    assert all(with_extra[name] == without[name] for name in without)


def test_an_arm_trains_on_its_own_probe_and_adding_one_keeps_the_rest_done(store, tmp_path):
    probe = tmp_path / "rate.pt"
    probe.write_bytes(b"shape a")
    arms = {"rate": {"reward_probe": str(probe), "seeds": [42]}}
    cfg = config(grpo={"seeds": [42, 43], "arms": arms}, eval={"extra_checkpoints": [250]})
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    g = stages["grpo:rate:s42"]
    assert g["needs"] == []
    assert g["cmd"][g["cmd"].index("--probe") + 1] == str(probe)
    assert g["cmd"][g["cmd"].index("--seed") + 1] == "42"
    assert g["dir"].endswith(os.path.join("r", "grpo", "rate", "s42"))
    assert stages["grpo:s42"]["cmd"][stages["grpo:s42"]["cmd"].index("--probe") + 1] != str(probe)
    assert stages["eval:rollout:rate:s42"]["cfg"]["adapter"] == g["dir"]
    assert stages["eval:rollout:rate:s42:ck250"]["cfg"]["adapter"] == os.path.join(
        g["dir"], "checkpoint-250")
    assert stages["eval:compare:rate:s42"]["expect"].endswith(
        os.path.join("r", "eval", "rate", "s42", "report.json"))
    with_arm = states(cfg, "r")
    without = states(config(grpo={"seeds": [42, 43]}, eval={"extra_checkpoints": [250]}), "r")
    assert all(with_arm[name] == without[name] for name in without)
    # Same seed, other probe file: a different run, and a changed file marks the arm stale.
    assert with_arm["grpo:rate:s42"][1] != with_arm["grpo:s42"][1]
    probe.write_bytes(b"shape b")
    assert states(cfg, "r")["grpo:rate:s42"][1] != with_arm["grpo:rate:s42"][1]


def test_an_arm_needs_a_probe_file_and_seeds(tmp_path):
    with pytest.raises(SystemExit):
        RUN.plan(config(grpo={"arms": {"a": {"reward_probe": str(tmp_path / "none.pt"),
                                                 "seeds": [42]}}}), "r")
    (tmp_path / "p.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        RUN.plan(config(grpo={"arms": {"a": {"reward_probe": str(tmp_path / "p.pt")}}}), "r")
    with pytest.raises(SystemExit):
        RUN.plan(config(grpo={"arms": {"a": {"reward_probe": str(tmp_path / "p.pt"),
                                                 "seeds": [42], "beta": 1}}}), "r")


def test_an_arm_can_set_length_control_and_lr_without_touching_other_arms(store, tmp_path):
    probe = tmp_path / "p.pt"
    probe.write_bytes(b"x")
    plain = {"a": {"reward_probe": str(probe), "seeds": [42]}}
    both = dict(plain, b={"reward_probe": str(probe), "seeds": [42],
                          "length_control": "prefix", "lr": 2e-5})
    stages = {s["name"]: s for s in RUN.plan(config(grpo={"arms": both}), "r")}
    cmd = stages["grpo:b:s42"]["cmd"]
    assert cmd[cmd.index("--length-control") + 1] == "prefix"
    assert cmd[cmd.index("--lr") + 1] == "2e-05"
    assert "--length-control" not in stages["grpo:a:s42"]["cmd"]
    assert states(config(grpo={"arms": both}), "r")["grpo:a:s42"] == \
        states(config(grpo={"arms": plain}), "r")["grpo:a:s42"]


def test_spiro_reward_is_built_from_the_twohead_and_is_what_grpo_trains_on():
    """grpo.reward "spiro": the object probe is trained on the twohead's features, the reward
    stage sets the paper's parameters and takes the twohead's judge-trained head as p_h, and
    GRPO is handed that file and waits on that stage only."""
    cfg = config(reward={"claim_floor": 0.1, "theta": 0.45, "risk_lambda": 0.1, "risk_tau": 0.25},
                 grpo={"reward": "spiro"})
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    obj, rew, grpo = stages["reward:object"], stages["reward"], stages["grpo"]
    twohead_ckpt = stages["twohead"]["expect"]
    assert obj["needs"] == ["twohead"] and rew["needs"] == ["reward:object"]
    assert grpo["needs"] == ["reward"]
    assert obj["cmd"][obj["cmd"].index("--twohead") + 1] == twohead_ckpt
    assert rew["cmd"][rew["cmd"].index("--src") + 1] == obj["expect"]
    assert rew["cmd"][rew["cmd"].index("--risk-head-from") + 1] == twohead_ckpt
    flags = {f: rew["cmd"][rew["cmd"].index(f) + 1] for f in
             ("--claim-floor", "--theta", "--risk-lambda", "--risk-tau", "--risk-mode")}
    assert flags == {"--claim-floor": "0.1", "--theta": "0.45", "--risk-lambda": "0.1",
                     "--risk-tau": "0.25", "--risk-mode": "sum"}
    assert grpo["cmd"][grpo["cmd"].index("--probe") + 1] == rew["expect"]


def test_the_reward_stages_exist_only_for_the_spiro_reward():
    names = {s["name"] for s in RUN.plan(config(grpo={"reward": "twohead"}), "r")}
    assert not {"reward:object", "reward"} & names


def test_a_reward_parameter_restales_the_reward_and_grpo_but_not_the_object_probe():
    """theta reaches the object-probe command only as a label, so changing it must not retrain
    the object probe; it must change the reward file and every chain trained on it."""
    a = states(config(grpo={"reward": "spiro"}), "r")
    b = states(config(grpo={"reward": "spiro"}, reward={"theta": 0.5}), "r")
    assert a["reward:object"] == b["reward:object"]
    assert a["reward"] != b["reward"] and a["grpo"] != b["grpo"]


def test_run_level_length_control_reaches_the_trainer_and_its_default_changes_nothing():
    assert "length_control" not in stage(config(), "grpo")["cfg"]
    assert "--length-control" not in stage(config(), "grpo")["cmd"]
    cmd = stage(config(grpo={"length_control": "prefix"}), "grpo")["cmd"]
    assert cmd[cmd.index("--length-control") + 1] == "prefix"


@pytest.mark.parametrize("path", sorted((ROOT / "cfg").glob("*.json")), ids=lambda p: p.stem)
def test_each_release_config_plans_the_paper_recipe(path):
    """Every shipped config trains SPIRO: its own reward, length-matched, three seeds, 300 steps."""
    cfg = config(**json.load(open(path)))
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    assert {"reward:object", "reward"} <= set(stages)
    for seed in (42, 43, 44):
        cmd = stages[f"grpo:s{seed}"]["cmd"]
        assert cmd[cmd.index("--probe") + 1] == stages["reward"]["expect"]
        assert cmd[cmd.index("--length-control") + 1] == "prefix"
        assert cmd[cmd.index("--steps") + 1] == "300"
        assert cmd[cmd.index("--lr") + 1] == "2e-05"


TRANSFER = {"docci": {"train_manifest": "new_data/docci/train3000.json",
                      "test_manifest": "new_data/docci/test300.json",
                      "test_judge": {"sys_file": "src/extract/judge_v3_nohedge.txt"}, "seeds": [44],
                      "test_main_seeds": [42, 43, 44]}}


def spiro_config(**over):
    return config(**dict(json.load(open(ROOT / "cfg" / "qwen2.5-vl-3b.json")), **over))


def _value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_transfer_trains_the_main_command_on_its_own_images_with_the_runs_reward():
    stages = {s["name"]: s for s in RUN.plan(spiro_config(transfer=TRANSFER), "r")}
    main, tr = stages["grpo:s44"], stages["grpo:docci:s44"]
    assert tr["needs"] == ["reward"]
    assert _value(tr["cmd"], "--manifest") == "new_data/docci/train3000.json"
    assert _value(tr["cmd"], "--probe") == _value(main["cmd"], "--probe")
    assert tr["dir"].endswith(os.path.join("grpo", "docci", "s44"))
    strip = lambda c: [x for i, x in enumerate(c) if c[i - 1] not in ("--manifest", "--out")]
    assert strip(tr["cmd"]) == strip(main["cmd"])
    # and it is evaluated on the COCO test like a main chain
    assert _value(stages["eval:rollout:docci:s44"]["cmd"], "--adapter") == tr["dir"]


def test_transfer_test_images_are_judged_with_their_own_judge_for_base_coco_and_transfer():
    cfg = spiro_config(transfer=TRANSFER)
    stages = {s["name"]: s for s in RUN.plan(cfg, "r")}
    for name in ("judge:docci_test_base", "docci_test:judge:s44", "docci_test:judge:docci:s44"):
        assert _value(stages[name]["cmd"], "--sys-file") == "src/extract/judge_v3_nohedge.txt"
    assert _value(stages["judge:rl_test_base"]["cmd"], "--sys-file") == cfg["judge"]["sys_file"]
    assert _value(stages["docci_test:rollout:s44"]["cmd"], "--adapter").endswith(os.path.join("grpo", "s44"))
    assert _value(stages["docci_test:rollout:docci:s44"]["cmd"], "--adapter").endswith(
        os.path.join("grpo", "docci", "s44"))
    compare = stages["docci_test:compare:docci:s44"]
    assert "judge:docci_test_base" in compare["needs"]
    assert _value(compare["cmd"], "--manifest") == "new_data/docci/test300.json"
    assert _value(compare["cmd"], "--pre-judged") == stages["judge:docci_test_base"]["dir"]
    # COCO-trained adapters are captioned on the test images only for test_main_seeds
    assert {"docci_test:rollout:s42", "docci_test:rollout:s43"} <= set(stages)
    only44 = {"docci": dict(TRANSFER["docci"], test_main_seeds=[44])}
    names = {s["name"] for s in RUN.plan(spiro_config(transfer=only44), "r")}
    assert "docci_test:rollout:s44" in names and "docci_test:rollout:s42" not in names
    none = {"docci": {k: v for k, v in TRANSFER["docci"].items() if k != "test_main_seeds"}}
    names = {s["name"] for s in RUN.plan(spiro_config(transfer=none), "r")}
    assert not any(n.startswith("docci_test:rollout:s4") for n in names)


def test_transfer_leaves_every_main_stage_as_it_was():
    plain = states(spiro_config(), "r")
    with_transfer = states(spiro_config(transfer=TRANSFER), "r")
    assert all(with_transfer[name] == plain[name] for name in plain)
    assert len(with_transfer) > len(plain)


def test_a_transfer_entry_needs_manifests_and_seeds_and_a_known_judge():
    for bad in ({"train_manifest": "a.json", "seeds": [44]},
                dict(TRANSFER["docci"], seeds=[]),
                dict(TRANSFER["docci"], extra=1),
                dict(TRANSFER["docci"], test_judge={"prompt": "x"}),
                dict(TRANSFER["docci"], test_main_seeds=[45])):
        with pytest.raises(SystemExit):
            RUN.plan(spiro_config(transfer={"docci": bad}), "r")


def _resolve(run, cfg_path):
    import types
    return RUN.resolve_config(types.SimpleNamespace(run=run, config=str(cfg_path)))


def test_a_transfer_entry_can_be_added_to_a_frozen_run_but_not_changed(store, tmp_path):
    main = json.load(open(ROOT / "cfg" / "qwen2.5-vl-3b.json"))
    first, later = tmp_path / "main.json", tmp_path / "transfer.json"
    first.write_text(json.dumps(main))
    later.write_text(json.dumps(dict(main, transfer=TRANSFER)))
    cfg, ledger = _resolve("r", first)
    R.record_stage("r", {"run": "r", "config": cfg, "stages": {}})

    cfg, ledger = _resolve("r", later)
    assert cfg["transfer"] == TRANSFER
    assert R.load_ledger("r")["config"]["transfer"] == TRANSFER      # kept for the next resume
    assert RUN.resolve_config(__import__("types").SimpleNamespace(run="r", config=None))[0][
        "transfer"] == TRANSFER

    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(dict(main, transfer={"docci": dict(TRANSFER["docci"], seeds=[42])})))
    with pytest.raises(SystemExit, match="disagrees"):
        _resolve("r", edited)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(dict(main, transfer=TRANSFER, gpus="0,1")))
    with pytest.raises(SystemExit, match="disagrees"):
        _resolve("r", other)


@pytest.mark.parametrize("path", sorted((ROOT / "cfg" / "transfer").glob("*.json")), ids=lambda p: p.stem)
def test_each_transfer_config_is_its_main_config_plus_docci_and_open_images(path):
    cfg = json.load(open(path))
    main = json.load(open(ROOT / "cfg" / path.name))
    assert {k: v for k, v in cfg.items() if k != "transfer"} == main
    assert set(cfg["transfer"]) == {"docci", "openimages"}
    for name, spec in cfg["transfer"].items():
        assert spec["seeds"] == [44]
        assert spec["train_manifest"] == f"new_data/{name}/train3000.json"
        assert spec["test_manifest"] == f"new_data/{name}/test300.json"
        assert spec["test_judge"] == {"sys_file": "src/extract/judge_v3_nohedge.txt"}
    assert cfg["transfer"]["docci"]["test_main_seeds"] == [42, 43, 44]     # tab:supp_docci_seeds
    assert "test_main_seeds" not in cfg["transfer"]["openimages"]
    stages = {s["name"] for s in RUN.plan(config(**cfg), "r")}
    assert {"grpo:docci:s44", "grpo:openimages:s44", "docci_test:compare:docci:s44",
            "openimages_test:compare:openimages:s44", "docci_test:compare:s44"} <= stages
