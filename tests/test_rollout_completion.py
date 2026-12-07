"""A sampled caption ends at its first stop token, whatever the model pads with afterwards.

generate() pads every sequence that finished early out to the longest one in the
num_return_sequences batch. Qwen pads with a stop id, so the old strip-trailing-stops loop
happened to work; LLaVA and Gemma 4 pad with a separate <pad> id, and 87% of LLaVA's
sampled probe captions came out as "...</s><pad><pad>...", pads and all.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "extract")]

from rollout_acts import completion_ids  # noqa: E402


def test_qwen_pads_with_a_stop_id():
    stops = {151645, 151643}                       # <|im_end|>, <|endoftext|> (= pad)
    assert completion_ids([5, 6, 7, 151645, 151643, 151643], stops) == ([5, 6, 7], True)


def test_llava_pads_with_a_non_stop_id():
    stops = {2}                                    # </s>; pad is <pad> = 32001
    assert completion_ids([5, 6, 7, 2, 32001, 32001], stops) == ([5, 6, 7], True)


def test_gemma4_pads_with_a_non_stop_id():
    stops = {1, 106, 50}                           # <eos>, <end_of_turn>, ...; pad is 0
    assert completion_ids([5, 6, 7, 106, 0, 0, 0], stops) == ([5, 6, 7], True)


def test_longest_sequence_in_the_batch_is_not_padded():
    assert completion_ids([5, 6, 7, 2], {2}) == ([5, 6, 7], True)


def test_cut_off_by_the_budget():
    assert completion_ids([5, 6, 7, 8], {2}) == ([5, 6, 7, 8], False)
