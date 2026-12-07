"""Deleting a rollout dump's activations must never re-sample its captions.

The .safetensors files are ~99.9% of a dump, so they are the thing to delete for space; the
.json keeps every caption's exact token ids, and teacher forcing those ids again reproduces
the states. The danger is the resume path: it used to treat a .json without its
activations as unfinished and sample that image afresh, overwriting captions the judge had
already labelled. The judge stage checks rollout indices, not text, so it would still report
done and labels would be built from the old findings on the new captions.
"""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "extract"), str(ROOT / "src")]

import rollout_acts as RA  # noqa: E402
import run as RUN  # noqa: E402
import runlib as R  # noqa: E402


def _caption_json(d, image_id, captions=((5, 6, 7), (8, 9))):
    rollouts, off = [], 0
    for i, ids in enumerate(captions):
        rollouts.append({"rollout": i, "offset": off, "n_tokens": len(ids), "finished": True,
                         "text": "x" * len(ids), "token_ids": list(ids),
                         "token_char_spans": [[j, j + 1] for j in range(len(ids))]})
        off += len(ids)
    doc = {"image_id": image_id, "path": f"{image_id}.jpg", "n_rollouts": len(rollouts),
           "n_tokens": off, "rollouts": rollouts}
    (d / f"{image_id}.json").write_text(json.dumps(doc))
    return doc


def _acts(d, image_id):
    save_file({"h": torch.zeros(5, 5, 8), "qt": torch.zeros(5, 8)},
              str(d / f"{image_id}.safetensors"))


def test_captions_without_activations_are_rebuilt_not_resampled(tmp_path):
    _caption_json(tmp_path, 1)
    _acts(tmp_path, 1)                       # complete
    _caption_json(tmp_path, 2)               # activations deleted
    _caption_json(tmp_path, 3)
    (tmp_path / "3.safetensors").write_bytes(b"torn")   # activations unreadable
    images = [{"image_id": i, "path": f"{i}.jpg"} for i in (1, 2, 3, 4)]   # 4: nothing

    to_sample, to_rebuild = RA.plan_images(images, str(tmp_path), acts=True, overwrite=False)
    assert [m["image_id"] for m in to_rebuild] == [2, 3]
    assert [m["image_id"] for m in to_sample] == [4]
    assert [RA.image_state(str(tmp_path), i, True) for i in (1, 2, 3, 4)] == [
        "done", "captions", "captions", "todo"]


def test_overwrite_still_resamples_everything(tmp_path):
    _caption_json(tmp_path, 1)
    images = [{"image_id": 1, "path": "1.jpg"}]
    assert RA.plan_images(images, str(tmp_path), acts=True, overwrite=True) == (images, [])


def test_a_text_only_dump_is_done_without_activations(tmp_path):
    _caption_json(tmp_path, 1)
    assert RA.image_state(str(tmp_path), 1, False) == "done"
    assert RA.plan_images([{"image_id": 1, "path": "1.jpg"}], str(tmp_path),
                          acts=False, overwrite=False) == ([], [])


def test_saved_caption_ids_come_back_in_row_order(tmp_path):
    doc = _caption_json(tmp_path, 1, captions=((5, 6, 7), (8, 9), (10,)))
    assert RA.saved_caption_ids(doc) == [[5, 6, 7], [8, 9], [10]]


@pytest.mark.parametrize("field,value", [("offset", 2), ("n_tokens", 4)])
def test_saved_caption_ids_refuse_offsets_that_disagree(tmp_path, field, value):
    doc = _caption_json(tmp_path, 1)
    doc["rollouts"][1][field] = value
    with pytest.raises(ValueError):
        RA.saved_caption_ids(doc)


def test_saved_caption_ids_refuse_a_wrong_total(tmp_path):
    doc = _caption_json(tmp_path, 1)
    doc["n_tokens"] += 1
    with pytest.raises(ValueError):
        RA.saved_caption_ids(doc)


def test_a_rebuild_in_another_representation_is_named():
    have = {"model": "m", "adapter": None, "max_pixels": 1003520, "layers": [1, 7, 14, 21, 28],
            "hidden_size": 3584, "n_hidden_layers": 28}
    assert RA.meta_disagreements(have, dict(have)) == []
    bad = RA.meta_disagreements(have, dict(have, max_pixels=None))
    assert len(bad) == 1 and bad[0].startswith("max_pixels")


def test_new_dumps_store_only_three_quarter_depth():
    assert RA.extract_layers(36) == [27]
    assert RA.extract_layers(32, {"layers": [24], "n_hidden_layers": 32}) == [24]


def test_an_existing_dump_keeps_its_recorded_layers():
    sweep = {"layers": [1, 7, 14, 21, 28], "n_hidden_layers": 28}
    assert RA.extract_layers(28, sweep) == [1, 7, 14, 21, 28]
    # Another depth is another model: meta_disagreements refuses that, not this.
    assert RA.extract_layers(36, sweep) == [27]


def test_the_planner_says_the_activations_will_be_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "STORE", str(tmp_path))
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    cfg = RUN.merge(RUN.DEFAULTS, {})
    directory = Path(R.rollout_dir("r", "probe_train"))
    directory.mkdir(parents=True)
    for image_id in R.manifest_ids(cfg["datasets"]["probe_train"]["manifest"]):
        _caption_json(directory, image_id)
    stage = next(s for s in RUN.plan(cfg, "r") if s["name"] == "dataset:probe_train")
    _, state, why = RUN.status_of(stage, {}, {"stages": {}})
    assert state == "pending"
    assert "have captions but no activations" in why


def test_captions_only_defers_activations_and_counts_captions_as_done(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "STORE", str(tmp_path))
    monkeypatch.setattr(R, "RUNS", str(tmp_path / "runs"))
    cfg = RUN.merge(RUN.DEFAULTS, {})
    stages = {s["name"]: s for s in RUN.captions_only(RUN.plan(cfg, "r"))}
    assert set(stages) == {f"dataset:{key}" for key in cfg["datasets"]}
    assert stages["dataset:probe_train"]["cmd"][-1] == "--defer-acts"
    assert "--defer-acts" not in stages["dataset:rl_test_base"]["cmd"]  # text-only by config

    ds = cfg["datasets"]["probe_train"]
    directory = Path(R.rollout_dir("r", "probe_train"))
    directory.mkdir(parents=True)
    # --defer-acts writes the meta of a dump WITH activations; only the .safetensors are absent.
    json.dump(RUN.rollout_meta(cfg, ds), open(directory / "meta.json", "w"))
    for image_id in R.manifest_ids(ds["manifest"]):
        _caption_json(directory, image_id)
    _, state, _ = RUN.status_of(stages["dataset:probe_train"], {}, {"stages": {}})
    assert state == "done"

    # The same dump in a normal plan is pending a rebuild: not a conflict, not a re-sample.
    full = next(s for s in RUN.plan(cfg, "r") if s["name"] == "dataset:probe_train")
    _, state, why = RUN.status_of(full, {}, {"stages": {}})
    assert state == "pending"
    assert "have captions but no activations" in why


@pytest.mark.parametrize("other", ["--no-acts", "--acts-only"])
def test_defer_acts_refuses_flags_that_contradict_it(monkeypatch, other):
    monkeypatch.setattr(sys, "argv", ["rollout_acts.py", "--manifest", "m.json", "--rundir", "r",
                                      "--defer-acts", other])
    with pytest.raises(SystemExit, match="--defer-acts"):
        RA.main()
