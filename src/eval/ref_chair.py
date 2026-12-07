"""Reference CHAIR and object recall for caption directories, as reported in the paper.

CHAIR (Rohrbach et al., 2018) through OPERA's copy of chair.py: ground truth is the COCO
segmentation plus the objects named in the image's five human captions. Every number is pooled
over the images of --manifest:

  CHAIR_s  % of captions with at least one hallucinated object
  CHAIR_i  hallucinated object mentions / all object mentions, %
  recall   ground-truth objects mentioned / ground-truth objects, %

    NLTK_DATA=... python src/eval/ref_chair.py <OPERA chair.py> \\
        --coco-ann <dir with instances_val2014.json and captions_val2014.json> \\
        <store>/runs/<run>/rollouts/rl_test_base <store>/runs/<run>/eval/s42/post_greedy \\
        <store>/runs/<run>/eval/s42/base_trunc_token

base_trunc_token (the base captions cut to the RL captions' token counts) is written by
src/eval/truncation_null.py --emit-rollouts; scoring it against post_greedy gives the matched-length
numbers of the CHAIR table. OPERA's chair.py: https://github.com/shikiw/OPERA (chair.py); it needs
the NLTK punkt, wordnet and averaged_perceptron_tagger data.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_greedy_arms import load_rollouts  # noqa: E402


def load_reference(chair_py, ann):
    spec = importlib.util.spec_from_file_location("ref_chair", chair_py)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    # All test images are val2014 files; read the 2014 val annotations only.
    ref.combine_coco_instances = lambda p: json.load(open(os.path.join(ann, "instances_val2014.json")))
    ref.combine_coco_captions = lambda p: json.load(open(os.path.join(ann, "captions_val2014.json")))
    return ref.CHAIR(ann)


def score(ev, texts, ids):
    """texts: image_id -> caption. Pooled CHAIR_s, CHAIR_i and recall over ids, in %."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for i in ids:
            f.write(json.dumps({"image_id": i, "caption": texts[i]}) + "\n")
    try:
        rows = {s["image_id"]: s for s in ev.compute_chair(f.name, "image_id", "caption")["sentences"]}
    finally:
        os.remove(f.name)
    hall = [len(rows[i]["mscoco_hallucinated_words"]) for i in ids]
    ment = [len(rows[i]["mscoco_generated_words"]) for i in ids]
    hit = [len(set(rows[i]["mscoco_generated_words"]) & set(rows[i]["mscoco_gt_words"])) for i in ids]
    ngt = [len(rows[i]["mscoco_gt_words"]) for i in ids]
    return {"CHAIR_s": 100 * sum(h > 0 for h in hall) / len(ids),
            "CHAIR_i": 100 * sum(hall) / max(sum(ment), 1),
            "recall": 100 * sum(hit) / max(sum(ngt), 1), "n_images": len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_chair", help="OPERA's chair.py")
    ap.add_argument("captions", nargs="+", help="caption directories (one <image_id>.json per image)")
    ap.add_argument("--coco-ann", required=True,
                    help="directory with instances_val2014.json and captions_val2014.json (annotations_trainval2014.zip)")
    ap.add_argument("--manifest", default="new_data/coco_v2/rl_test.json")
    ap.add_argument("--rollout", type=int, default=0)
    ap.add_argument("--json", help="also write the results here")
    a = ap.parse_args()

    ev = load_reference(a.ref_chair, a.coco_ann)
    ids = sorted(m["image_id"] for m in json.load(open(a.manifest)))
    out = {}
    print(f"{'':60s}{'CHAIR_s':>10s}{'CHAIR_i':>10s}{'recall':>10s}")
    for d in a.captions:
        rows = load_rollouts(d, a.rollout)
        missing = set(ids) - set(rows)
        if missing:
            raise SystemExit(f"{d}: no caption for {len(missing)} manifest images")
        out[d] = score(ev, {i: rows[i]["text"] for i in ids}, ids)
        r = out[d]
        print(f"{d[-60:]:60s}{r['CHAIR_s']:10.1f}{r['CHAIR_i']:10.1f}{r['recall']:10.1f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
