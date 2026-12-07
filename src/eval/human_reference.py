"""Human descriptions as a reference: COCO Localized Narratives (Pont-Tuset et al., ECCV 2020) of the 1000
RL-test images, scored exactly as the model captions are -- reference CHAIR (OPERA's copy of Rohrbach et al.'s
chair.py; ground truth = COCO segmentation + objects named in the human captions) for CHAIR_S, CHAIR_I and
recall, and our synonym matcher (truncation_null.py's object_counts, segmentation ground truth) for wrong
objects per caption and precision. One narrative per image: the first in the file (823 images have only one).
The narrators did not write the COCO captions, so the reference ground truth does not contain their words.
Each run's base and SPIRO captions are rescored on the same path as a check against the paper's numbers.

    NLTK_DATA=... python src/eval/human_reference.py <OPERA chair.py> new_data/coco_v2/ln_rl_test.jsonl \
        --coco-ann <dir with instances_val2014.json and captions_val2014.json> --runs <run> [<run> ...]

new_data/coco_v2/ln_rl_test.jsonl holds the narratives of the test images. Writes
<store>/analysis/human_reference.json unless --out is given."""
import argparse
import importlib.util
import json
import os
import statistics
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import runlib as R  # noqa: E402
from compare_greedy_arms import load_rollouts  # noqa: E402
from truncation_null import object_counts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ref_chair", help="OPERA's chair.py (reference CHAIR)")
ap.add_argument("narratives", help="Localized Narratives of the test images, one JSON object per line")
ap.add_argument("--coco-ann", required=True,
                help="directory with instances_val2014.json and captions_val2014.json (annotations_trainval2014.zip)")
ap.add_argument("--runs", nargs="+", default=[], help="run names under <store>/runs to rescore alongside")
ap.add_argument("--seeds", nargs="+", default=["s42", "s43", "s44"], help="eval chain dirs under eval/")
ap.add_argument("--base-split", default="rl_test_base")
ap.add_argument("--out", default=os.path.join(R.STORE, "analysis", "human_reference.json"))
args = ap.parse_args()
REF, LN, ANN, OUT, SEEDS = args.ref_chair, args.narratives, args.coco_ann, args.out, tuple(args.seeds)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)

spec = importlib.util.spec_from_file_location("ref_chair", REF)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
# All test images are val2014 files.
ref.combine_coco_instances = lambda p: json.load(open(f"{ANN}/instances_val2014.json"))
ref.combine_coco_captions = lambda p: json.load(open(f"{ANN}/captions_val2014.json"))
ev = ref.CHAIR(ANN)
man = {m["image_id"]: m for m in json.load(open(f"{REPO}/new_data/coco_v2/rl_test.json"))}
ids = sorted(man)

narr = defaultdict(list)
for line in open(LN):
    d = json.loads(line)
    narr[d["image_id"]].append(d["caption"])
assert set(narr) == set(ids), "a test image has no narrative"


def score(texts):
    """texts: image_id -> caption. The paper's columns: reference CHAIR, and truncation_null.py's matcher."""
    path = f"{os.path.dirname(os.path.abspath(OUT))}/.human_reference_caps.jsonl"
    with open(path, "w") as f:
        for i in ids:
            f.write(json.dumps({"image_id": i, "caption": texts[i]}) + "\n")
    rows = {s["image_id"]: s for s in ev.compute_chair(path, "image_id", "caption")["sentences"]}
    os.remove(path)
    hall = [len(rows[i]["mscoco_hallucinated_words"]) for i in ids]
    ment = [len(rows[i]["mscoco_generated_words"]) for i in ids]
    hit = [len(set(rows[i]["mscoco_generated_words"]) & set(rows[i]["mscoco_gt_words"])) for i in ids]
    ngt = [len(rows[i]["mscoco_gt_words"]) for i in ids]
    correct, mentioned, _ = object_counts([texts[i] for i in ids], man, ids)
    return {"CHAIR_s": 100 * sum(h > 0 for h in hall) / len(ids), "CHAIR_i": 100 * sum(hall) / sum(ment),
            "recall": 100 * sum(hit) / sum(ngt), "wrong_per_caption": float((mentioned - correct).mean()),
            "precision": 100 * float(correct.sum() / mentioned.sum()),
            "words": statistics.mean(len(texts[i].split()) for i in ids)}


def captions(d):
    return {i: r["text"] for i, r in load_rollouts(d, 0).items() if i in man}


result = {"source": "COCO Localized Narratives, first narrative per image", "n_images": len(ids),
          "narratives_per_image": {str(k): sum(len(v) == k for v in narr.values()) for k in range(1, 6)},
          "human": score({i: narr[i][0] for i in ids}), "models": {}}
multi = [i for i in ids if len(narr[i]) >= 3]   # spread across narrators, on the images that have three or more
result["human_narrators_1to3_on_multi"] = {"n_images": len(multi), "CHAIR_s": [], "recall": []}
for k in range(3):
    s = score({i: narr[i][k] if i in multi else narr[i][0] for i in ids})
    for m in ("CHAIR_s", "recall"):
        result["human_narrators_1to3_on_multi"][m].append(s[m])
for run in args.runs:
    base = score(captions(R.rollout_dir(run, args.base_split)))
    rl = [score(captions(os.path.join(R.run_dir(run), "eval", s, "post_greedy"))) for s in SEEDS]
    result["models"][run] = {"base": base,
                             "rl_mean": {k: statistics.mean(r[k] for r in rl) for k in base},
                             "rl_seeds": dict(zip(SEEDS, rl))}
json.dump(result, open(OUT, "w"), indent=1)

cols = ("CHAIR_s", "CHAIR_i", "wrong_per_caption", "recall", "precision", "words")
print(f"{'':28s}" + "".join(f"{c:>18s}" for c in cols))
show = lambda name, r: print(f"{name:28s}" + "".join(f"{r[c]:18.3f}" if c == "wrong_per_caption" else f"{r[c]:18.1f}"
                                                     for c in cols))
show("human (Localized Narratives)", result["human"])
for run, m in result["models"].items():
    show(f"{run} base", m["base"])
    show(f"{run} SPIRO mean", m["rl_mean"])
