"""Load vikhyatk/CountBenchQA (CountBench, VQA form).

CountBench ("Teaching CLIP to Count to Ten", Paiss et al. 2023, arxiv 2302.12066) is
an image-text object-counting benchmark; this HF port asks one natural-language count
question per image. Counts are small positive integers (originally 2-10).

Row schema (config 'default', split 'test', 491 rows):
    image   : PIL.Image
    text    : the original caption the count was mined from (not used for scoring)
    question: "How many X are there in the image?"
    number  : gold count as a string integer, e.g. "10"

Loader style mirrors sat_data.py.
"""

from dataclasses import dataclass

DATASET_ID = "vikhyatk/CountBenchQA"


@dataclass
class CountExample:
    qid: str
    image: object        # PIL.Image (RGB conversion deferred to generation)
    question: str
    gold: int            # gold count


def load_countbench(split="test", limit=None, seed=0):
    """Return a list of CountExample. CountBenchQA has a single 'test' split (491).
    With `limit`, deterministically shuffle (fixed seed) then take the first N."""
    from datasets import load_dataset
    ds = load_dataset(DATASET_ID, split=split)
    if limit is not None and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    out = []
    for i, row in enumerate(ds):
        question = (row.get("question") or "").strip()
        try:
            gold = int(str(row.get("number")).strip())
        except (TypeError, ValueError):
            continue                       # skip rows with no parseable gold count
        if not question:
            continue
        out.append(CountExample(qid=f"{split}-{i}", image=row["image"],
                                question=question, gold=gold))
    return out
