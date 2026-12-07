"""Load hunarbatra/SAT-Spatial-VQA-3k (Spatial Aptitude Training, VQA form).

Dataset schema (HF parquet, splits: train=2700, val=300):
    images : PIL.Image                       -- one image per row
    problem: str  "<image> Answer in natural language. ... Choose between the
                   following options: left or right"
    answer : str  "<answer> right </answer>"

The `problem` already carries a literal "<image>" placeholder and its own
instruction, so we strip the placeholder (Qwen2.5-VL inserts its OWN vision tokens
via the chat template) and use the rest verbatim -- that is the benchmark's intended
prompt. The gold choice is always one of the stated options (verified 100/100 on a
sample), which is what makes exact-option-match scoring well defined.

Question types are heterogeneous (spatial / yes-no / counting / letter-MCQ /
object-identification); we tag a coarse `qtype` so eval can break accuracy down.

"""

import re
from dataclasses import dataclass

DATASET_ID = "hunarbatra/SAT-Spatial-VQA-3k"

# spatial-relation vocabulary used to tag the "spatial" question type
_SPATIAL_WORDS = ("left", "right", "above", "below", "in front", "further away",
                  "behind", "front", "closer", "farther", "top", "bottom")


@dataclass
class SATExample:
    qid: str
    image: object        # PIL.Image (RGB conversion deferred to generation)
    problem: str         # cleaned prompt (leading "<image>" removed)
    options: list        # stated options, original casing
    gold: str            # gold option text (<answer> tags stripped)
    qtype: str           # spatial | yesno | count | mcq_letter | identify


def _clean_problem(problem):
    """Drop the literal '<image>' placeholder; the processor adds real vision tokens."""
    return re.sub(r"^\s*<image>\s*", "", problem).strip()


def _parse_options(problem):
    """"... options: a, b, c or d"  ->  ['a', 'b', 'c', 'd'] (original casing)."""
    if "options:" not in problem:
        return []
    tail = problem.rsplit("options:", 1)[1].strip().rstrip(".")
    tail = re.sub(r"\bor\b", ",", tail)           # "a, b or c" -> "a, b , c"
    return [o.strip() for o in tail.split(",") if o.strip()]


def _parse_gold(answer):
    """'<answer> right </answer>' -> 'right'."""
    return re.sub(r"</?answer>", "", answer, flags=re.I).strip().rstrip(".")


def _qtype(options):
    low = [o.lower() for o in options]
    if not low:
        return "open"
    if set(low) <= {"yes", "no"}:
        return "yesno"
    if all(re.fullmatch(r"-?\d+", o) for o in low):
        return "count"
    if all(re.fullmatch(r"[a-z]", o) for o in low):
        return "mcq_letter"
    if any(any(w in o for w in _SPATIAL_WORDS) for o in low):
        return "spatial"
    return "identify"


def load_sat(split="val", limit=None, seed=0):
    """Return a list of SATExample. `split` is 'val' (300), 'train' (2700), or
    'trainval'/'all' (both, 3000). With `limit`, deterministically shuffle (fixed
    seed) then take the first N so a capped run stays representative."""
    from datasets import load_dataset
    splits = ["train", "val"] if split in ("trainval", "all", "train+val") else [split]
    out = []
    for s in splits:
        for i, row in enumerate(load_dataset(DATASET_ID, split=s)):
            options = _parse_options(row["problem"])
            out.append(SATExample(
                qid=f"{s}-{i}",
                image=row["images"],
                problem=_clean_problem(row["problem"]),
                options=options,
                gold=_parse_gold(row["answer"]),
                qtype=_qtype(options),
            ))
    if limit is not None and limit < len(out):
        import random
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out
