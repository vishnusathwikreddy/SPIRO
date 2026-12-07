"""CPU test for clip_rollouts.py: a cut caption stays internally consistent, an uncut one and
its judgement are reused unchanged, and the cut split is one judge_batch.py can target."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "eval")]

import clip_rollouts as C  # noqa: E402


def rollout(i, words):
    text, spans, pos = "", [], 0
    for w in words:
        piece = (" " if text else "") + w
        spans.append([pos, pos + len(piece)])
        text += piece
        pos += len(piece)
    return {"rollout": i, "n_tokens": len(words), "finished": True,
            "token_ids": list(range(len(words))), "token_char_spans": spans, "text": text}


def test_cut_keeps_tokens_spans_and_text_in_step():
    r = rollout(0, ["a", "red", "bus", "on", "the", "road"])
    cut, changed = C.clip_rollout(r, 3)
    assert changed and cut["n_tokens"] == 3 and cut["text"] == "a red bus"
    assert cut["token_ids"] == [0, 1, 2] and len(cut["token_char_spans"]) == 3
    assert cut["finished"] is False and cut["clipped_from"] == 6
    same, changed = C.clip_rollout(r, 6)
    assert not changed and same == r


def test_only_cut_captions_lose_their_judgement(tmp_path):
    src, out = tmp_path / "probe_test", tmp_path / "probe_test_clip3"
    jsrc, jout = tmp_path / "j", tmp_path / "jclip"
    src.mkdir(); jsrc.mkdir()
    (src / "meta.json").write_text(json.dumps({"model": "m"}))
    rows = [rollout(0, ["a", "cat"]), rollout(1, ["a", "dog", "on", "a", "mat"])]
    (src / "7.json").write_text(json.dumps({"image_id": 7, "path": "p", "rollouts": rows}))
    (jsrc / "7.json").write_text(json.dumps({"image_id": 7, "path": "p", "n_rollouts": 2, "rollouts": [
        {"rollout": 0, "raw": '{"hallucinations": []}'},
        {"rollout": 1, "raw": '{"hallucinations": [{"quote": "mat"}]}'}]}))
    subprocess.run([sys.executable, str(ROOT / "src/eval/clip_rollouts.py"), "--src", str(src),
                    "--out", str(out), "--max-tokens", "3", "--reuse-judged", str(jsrc),
                    "--judged-out", str(jout)], check=True, capture_output=True)
    doc = json.loads((out / "7.json").read_text())
    assert [r["text"] for r in doc["rollouts"]] == ["a cat", "a dog on"]
    assert json.loads((out / "meta.json").read_text())["clip_tokens"] == 3
    reused = json.loads((jout / "7.json").read_text())["rollouts"]
    assert [r["rollout"] for r in reused] == [0]
