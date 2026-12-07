"""CPU tests for the Batch API judge: same requests as judge_openai.py, and output run.py accepts.

No network. A fake run with two images of two captions each goes through prepare; hand-written
batch output lines go through merge; the judged dir must then satisfy the same completeness
check run.py applies to the synchronous judge.
"""
import argparse
import base64
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "extract"), str(ROOT / "src")]

import judge_batch as JB  # noqa: E402
import run as RUN  # noqa: E402
import runlib as R  # noqa: E402

SPLIT = "rl_test_base"
JUDGED = '{"hallucinations": []}'


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "STORE", str(tmp_path))
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    cfg = RUN.merge(RUN.DEFAULTS, {})
    R.save_ledger("r", {"run": "r", "config": cfg, "stages": {}})
    image = tmp_path / "COCO_val2014_000000000042.jpg"
    image.write_bytes(b"\xff\xd8 not really a jpeg")
    source = Path(R.rollout_dir("r", SPLIT))
    source.mkdir(parents=True)
    for image_id in (1, 2):
        rollouts = [{"rollout": i, "text": f"caption {image_id}.{i}"} for i in (0, 1)]
        (source / f"{image_id}.json").write_text(json.dumps(
            {"image_id": image_id, "path": str(image), "rollouts": rollouts}))
    return {"cfg": cfg, "image": image, "source": source,
            "judged": Path(R.judged_dir("r", SPLIT, cfg["judge"]))}


def prepare(name, **over):
    args = argparse.Namespace(runs=["r"], splits=[SPLIT], name=name, image_source="base64",
                              limit_images=0, max_requests=50000, max_mb=190,
                              requests_dir=None, dry_run=False)
    vars(args).update(over)
    JB.prepare(args)
    state = JB.load_state(name)
    lines = []
    for chunk in state["chunks"]:
        lines += [json.loads(x) for x in Path(chunk["file"]).read_text().splitlines()]
    return state, lines


def output_line(cid, content=JUDGED, status=200):
    body = ({"choices": [{"message": {"content": content}}],
             "usage": {"prompt_tokens": 900, "completion_tokens": 40}}
            if status == 200 else {"error": {"code": "server_error", "message": "boom"}})
    return {"custom_id": cid, "response": {"status_code": status, "body": body}, "error": None}


def test_request_is_judge_openais():
    judge = {"model": "gpt-5.1", "detail": "high"}
    body = JB.request_body(judge, "SYSTEM", "a cat on a mat", "data:image/jpeg;base64,AAAA")
    assert body["model"] == "gpt-5.1"
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM"}
    text, image = body["messages"][1]["content"]
    assert text["text"] == JB.JUDGE_USER.format(caption="a cat on a mat")
    assert image["image_url"] == {"url": "data:image/jpeg;base64,AAAA", "detail": "high"}
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_completion_tokens"] == 4000
    assert "temperature" not in body        # gpt-5.1 rejects a non-default temperature


def test_coco_url_is_the_public_copy_of_the_local_file():
    assert JB.coco_url("new_data/coco_val2014/COCO_val2014_000000001993.jpg") == \
        "http://images.cocodataset.org/val2014/COCO_val2014_000000001993.jpg"
    assert JB.coco_url("new_data/coco_train2014/COCO_train2014_000000001006.jpg") == \
        "http://images.cocodataset.org/train2014/COCO_train2014_000000001006.jpg"


def test_prepare_takes_only_unjudged_rollouts_and_splits_files(fake_run):
    judged = fake_run["judged"]
    judged.mkdir(parents=True)
    (judged / "1.json").write_text(json.dumps({"image_id": 1, "rollouts": [
        {"rollout": 0, "raw": JUDGED, "attempts": 1},
        {"rollout": 1, "raw": "__error__ RateLimitError: 429", "attempts": 4}]}))
    state, lines = prepare("c1", max_requests=2)
    assert [x["custom_id"] for x in lines] == ["r|rl_test_base|1|1", "r|rl_test_base|2|0",
                                              "r|rl_test_base|2|1"]
    assert [c["n_requests"] for c in state["chunks"]] == [2, 1]
    url = lines[0]["body"]["messages"][1]["content"][1]["image_url"]["url"]
    assert url == "data:image/jpeg;base64," + base64.b64encode(
        fake_run["image"].read_bytes()).decode()
    assert lines[0]["url"] == JB.ENDPOINT and lines[0]["method"] == "POST"


def test_merged_output_is_what_run_py_counts_as_judged(fake_run):
    state, lines = prepare("c2")
    out = [output_line(x["custom_id"]) for x in lines]
    out[-1] = output_line(lines[-1]["custom_id"], status=500)      # image 2, rollout 1 fails
    good, bad, tok_in, tok_out = JB.merge(state, out, "batch_a")
    assert (good, bad) == (3, 1) and tok_in == 2700 and tok_out == 120
    source, judged = str(fake_run["source"]), str(fake_run["judged"])
    assert R.missing_judgements(source, judged, [1, 2]) == [2]

    # A second campaign takes only the failure, and its success completes the image.
    state2, lines2 = prepare("c3")
    assert [x["custom_id"] for x in lines2] == ["r|rl_test_base|2|1"]
    JB.merge(state2, [output_line(lines2[0]["custom_id"])], "batch_b")
    assert R.missing_judgements(source, judged, [1, 2]) == []
    rows = json.load(open(Path(judged) / "2.json"))["rollouts"]
    assert [(r["rollout"], r["attempts"], r["batch"]) for r in rows] == \
        [(0, 1, "batch_a"), (1, 2, "batch_b")]
    meta = json.load(open(Path(judged) / "meta.json"))
    assert meta["campaigns"] == ["c2", "c3"] and meta["transport"] == "openai-batch"


def test_a_judgement_is_never_replaced(fake_run):
    """Two campaigns prepared before either is collected cover the same captions; the first
    readable judgement stands, and neither a failure nor a second reply replaces it."""
    state, lines = prepare("c4")
    cid = lines[0]["custom_id"]
    JB.merge(state, [output_line(cid)], "batch_a")
    JB.merge(state, [output_line(cid, status=500)], "batch_b")
    JB.merge(state, [output_line(cid, '{"hallucinations": [{"quote": "x"}]}')], "batch_c")
    row = json.load(open(fake_run["judged"] / "1.json"))["rollouts"][0]
    assert row["raw"] == JUDGED and row["batch"] == "batch_a"


def test_dry_run_writes_nothing(fake_run, tmp_path):
    args = argparse.Namespace(runs=["r"], splits=[SPLIT], name="dry", image_source="url",
                              limit_images=0, max_requests=50000, max_mb=190,
                              requests_dir=str(tmp_path / "req"), dry_run=True)
    JB.prepare(args)
    assert not Path(JB.campaign_dir("dry")).exists() and not (tmp_path / "req").exists()


def test_only_a_full_queue_counts_as_resubmittable():
    full = {"status": "failed",
            "errors": ["Enqueued token limit reached for gpt-5.4-nano in organization org-x."]}
    assert JB.queue_limited(full)
    assert not JB.queue_limited({"status": "failed", "errors": ["Invalid request on line 3"]})
    assert not JB.queue_limited({"status": "completed", "errors": None})


def test_split_cuts_only_unsubmitted_files_and_keeps_every_request(fake_run):
    state, lines = prepare("c5", max_requests=2)            # two files of two requests
    state["chunks"][0]["batch_id"] = "batch_live"            # the first is already submitted
    JB.save_state(state)
    original = state["chunks"][1]["file"]
    JB.split(argparse.Namespace(campaign="c5", max_requests=1))
    after = JB.load_state("c5")
    assert after["chunks"][0]["batch_id"] == "batch_live"
    assert [c["n_requests"] for c in after["chunks"]] == [2, 1, 1]
    assert not Path(original).exists()
    resplit = [json.loads(Path(c["file"]).read_text()) for c in after["chunks"][1:]]
    assert [x["custom_id"] for x in resplit] == [x["custom_id"] for x in lines[2:]]
    assert all(c["targets"] == ["r|rl_test_base"] for c in after["chunks"])


def test_an_eval_split_judges_into_run_pys_eval_stage_dirs(fake_run):
    """Post-GRPO greedy captions go to exactly the dirs eval:judge:s<seed> checks, so run.py
    sees them as judged; a seed the config does not list is refused, not invented."""
    ledger = R.load_ledger("r")
    ledger["config"]["grpo"]["seeds"] = [42, 43]
    R.save_ledger("r", ledger)
    stages = {s["name"]: s for s in RUN.plan(JB.run_config("r"), "r")}
    t = JB.targets(["r"], ["eval:s43"])["r|eval:s43"]
    assert t["source_dir"] == stages["eval:judge:s43"]["judge_source"]
    assert t["judged_dir"] == stages["eval:judge:s43"]["dir"]
    assert t["source_dir"].endswith(os.path.join("eval", "s43", "post_greedy"))
    trunc = JB.targets(["r"], ["trunc:s43"])["r|trunc:s43"]
    chain = stages["eval:compare:s43"]["dir"]
    assert trunc["source_dir"] == os.path.join(chain, "base_trunc_token")
    assert trunc["judged_dir"].startswith(os.path.join(chain, "base_trunc_token_judged") + os.sep)
    with pytest.raises(SystemExit):
        JB.targets(["r"], ["eval:s44"])
    with pytest.raises(SystemExit):
        JB.targets(["r"], ["eval"])          # a seeded run has no unseeded chain


def test_an_arm_eval_split_judges_into_that_arms_stage_dirs(fake_run, tmp_path):
    probe = tmp_path / "rate.pt"
    probe.write_bytes(b"x")
    ledger = R.load_ledger("r")
    ledger["config"]["grpo"].update(seeds=[42], arms={"rate": {"reward_probe": str(probe),
                                                               "seeds": [42]}})
    R.save_ledger("r", ledger)
    stages = {s["name"]: s for s in RUN.plan(JB.run_config("r"), "r")}
    t = JB.targets(["r"], ["eval:rate:s42"])["r|eval:rate:s42"]
    assert t["judged_dir"] == stages["eval:judge:rate:s42"]["dir"]
    assert t["source_dir"].endswith(os.path.join("eval", "rate", "s42", "post_greedy"))
    trunc = JB.targets(["r"], ["trunc:rate:s42"])["r|trunc:rate:s42"]
    assert trunc["source_dir"] == os.path.join(stages["eval:compare:rate:s42"]["dir"],
                                               "base_trunc_token")
    with pytest.raises(SystemExit):
        JB.targets(["r"], ["eval:rate:s43"])

def test_a_clipped_split_judges_into_its_own_dirs(fake_run):
    t = JB.targets(["r"], ["rl_test_base_clip200"])["r|rl_test_base_clip200"]
    assert t["source_dir"] == R.rollout_dir("r", "rl_test_base_clip200")
    assert t["judged_dir"] == R.judged_dir("r", "rl_test_base_clip200", fake_run["cfg"]["judge"])
    with pytest.raises(SystemExit):
        JB.targets(["r"], ["nonexistent_clip200"])
    with pytest.raises(SystemExit):
        JB.targets(["r"], ["rl_test_base_clipX"])
