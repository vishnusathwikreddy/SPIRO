import sys
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src" / "train")]

from train_object_head import object_labels  # noqa: E402


def _row(image_id, words):
    """One caption whose tokens are its words (each followed by a space), five per group."""
    text, spans, pos = "", [], 0
    for w in words:
        spans.append([pos, pos + len(w)])
        text += w + " "
        pos += len(w) + 1
    groups = [{"token_start": s, "token_end": s + 5} for s in range(0, len(words) - 4, 5)]
    return {"image_id": image_id, "text": text, "token_char_spans": spans, "five_token_groups": groups}


def test_first_mentions_are_labelled_by_ground_truth_and_the_rest_ignored():
    words = ("a dog sits by the "      # dog: present -> 0
             "cat on a red mat "       # cat: absent  -> 1
             "the dog looks at it "    # dog again: not a first mention -> -1
             "under a blue sky now").split()   # no category -> -1
    rows = [_row(7, words)]
    labels = object_labels(SimpleNamespace(rows=rows), [{"image_id": 7, "objects": ["dog"]}])
    assert labels.tolist() == [0, 1, -1, -1]
