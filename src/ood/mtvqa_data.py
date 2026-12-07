"""Load ByteDance/MTVQA (Multilingual Text-centric VQA).

MTVQA ("MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering",
Tang et al. 2024, arxiv 2405.11985): 9 languages, human-annotated, text-heavy images.
Config 'default'; splits train=6678, test=2116. The benchmark reported in the paper is
the TEST split. Rows are IMAGES and each carries several QA pairs, so we FLATTEN to one
example per question.

Row schema:
    image    : PIL.Image
    id       : str, e.g. 'AR_0'  (prefix before '_' is the language code)
    qa_pairs : str  -- a PYTHON-LITERAL list "[{'question': ..., 'answer': ...}, ...]"
                       (single-quoted -> parse with ast.literal_eval, NOT json.loads)
    lang     : str, 2-letter code (AR DE FR IT JA KO RU TH VI)

Loader style mirrors sat_data.py / countbench_data.py.
"""

import ast
from dataclasses import dataclass

DATASET_ID = "ByteDance/MTVQA"


@dataclass
class MTVQAExample:
    qid: str
    image: object        # {"bytes", "path"}: the compressed image, decoded per question with
                         # decode_image() (decoding all 2116 test images up front costs >10 GB per process)
    question: str
    gold: str
    lang: str


def _parse_qa(raw):
    """qa_pairs is stored as a Python-literal string; return the list of dicts."""
    if isinstance(raw, list):
        return raw
    try:
        parsed = ast.literal_eval(raw)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def decode_image(image):
    """PIL image from the stored bytes, decoded the way datasets' Image feature decodes."""
    if not isinstance(image, dict):
        return image
    import io
    from PIL import Image as PILImage
    img = PILImage.open(io.BytesIO(image["bytes"]) if image.get("bytes") else image["path"])
    img.load()
    return img


def load_mtvqa(split="test", limit=None, seed=0):
    """Return a flattened list of MTVQAExample (one per question). `split` is 'test'
    (the benchmark), 'train', or 'all' (train+test). With `limit`, deterministically
    shuffle (fixed seed) then take the first N."""
    from datasets import Image, load_dataset
    splits = ["train", "test"] if split in ("all", "trainval", "train+test") else [split]
    out = []
    for s in splits:
        for row in load_dataset(DATASET_ID, split=s).cast_column("image", Image(decode=False)):
            lang = row.get("lang") or str(row.get("id", "")).split("_")[0]
            for j, qa in enumerate(_parse_qa(row.get("qa_pairs"))):
                question = (qa.get("question") or "").strip()
                gold = (qa.get("answer") or "").strip()
                if not question or not gold:
                    continue
                out.append(MTVQAExample(qid=f"{row.get('id')}::{j}", image=row["image"],
                                        question=question, gold=gold, lang=lang))
    if limit is not None and limit < len(out):
        import random
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out
