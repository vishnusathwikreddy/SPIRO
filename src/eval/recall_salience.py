"""Matched-length object recall split by how salient the object is: how many of the image's five COCO
human captions name it (3-5: main objects; 0: objects only in the segmentation labels). Same ground
truth and matcher as the reference CHAIR (Rohrbach et al., OPERA's chair.py): COCO segmentation plus
objects named in the human captions.

    NLTK_DATA=... python src/eval/recall_salience.py <OPERA chair.py> <run> s42 s43 s44 \
        --coco-ann <dir with instances_val2014.json and captions_val2014.json>

Writes <store>/runs/<run>/analysis/recall_salience.json, one entry per eval chain under eval/ (e.g. s42):
recall of the RL caption and of the base caption cut to its length, per stratum, with a paired image
bootstrap; and distinct correct objects (main / other) and wrong objects per caption."""
import argparse
import collections
import glob
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))
import runlib as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ref_chair", help="OPERA's chair.py (reference CHAIR)")
ap.add_argument("run", help="run name under <store>/runs")
ap.add_argument("arms", nargs="+", help="eval chain dirs under <store>/runs/<run>/eval/, e.g. s42")
ap.add_argument("--coco-ann", required=True,
                help="directory with instances_val2014.json and captions_val2014.json (annotations_trainval2014.zip)")
args = ap.parse_args()
REF, RUN, ARMS, ANN = args.ref_chair, args.run, args.arms, args.coco_ann
RD = R.run_dir(RUN)
spec = importlib.util.spec_from_file_location("ref_chair", REF)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
# All test images are val2014 files.
ref.combine_coco_instances = lambda p: json.load(open(f"{ANN}/instances_val2014.json"))
ref.combine_coco_captions = lambda p: json.load(open(f"{ANN}/captions_val2014.json"))
ev = ref.CHAIR(ANN)
ids = sorted(m["image_id"] for m in json.load(open(f"{REPO}/new_data/coco_v2/rl_test.json")))
idset = set(ids)
hum = collections.Counter()
for a in json.load(open(f"{ANN}/captions_val2014.json"))["annotations"]:
    if a["image_id"] in idset:
        for w in set(ev.caption_to_words(a["caption"])[1]):
            hum[(a["image_id"], w)] += 1
STRATA = {"main": lambda h: h >= 3, "some": lambda h: 1 <= h <= 2, "none": lambda h: h == 0, "all": lambda h: True}


def captions(d):
    out = {}
    for f in glob.glob(f"{d}/[0-9]*.json"):
        doc = json.load(open(f))
        out[int(doc["image_id"])] = [r for r in doc["rollouts"] if r["rollout"] == 0][0]["text"]
    assert set(out) == idset, d
    return out


def boot(b, r, img, n=10000, seed=0):
    u, gi = np.unique(img, return_inverse=True)
    B, R, N = (np.bincount(gi, w, len(u)) for w in (b, r, None))
    s = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    d = (R[s].sum(1) - B[s].sum(1)) / N[s].sum(1)
    return [float((r.sum() - b.sum()) / len(r)), *np.percentile(d, [2.5, 97.5]).tolist()]


out_path = f"{RD}/analysis/recall_salience.json"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
result = json.load(open(out_path)) if os.path.exists(out_path) else {}
for arm in ARMS:
    rl, bm = captions(f"{RD}/eval/{arm}/post_greedy"), captions(f"{RD}/eval/{arm}/base_trunc_token")
    pairs, counts = [], {"base": [0, 0, 0], "rl": [0, 0, 0]}
    for i in ids:
        gt = ev.imid_to_objects[i]
        nb, nr = set(ev.caption_to_words(bm[i])[1]), set(ev.caption_to_words(rl[i])[1])
        for side, n in (("base", nb), ("rl", nr)):
            c = counts[side]
            c[0] += sum(hum[(i, w)] >= 3 for w in n & gt)
            c[1] += sum(hum[(i, w)] < 3 for w in n & gt)
            c[2] += len(n - gt)
        pairs += [(i, hum[(i, w)], w in nb, w in nr) for w in gt]
    img = np.array([p[0] for p in pairs])
    h = np.array([p[1] for p in pairs])
    b, r = (np.array([p[k] for p in pairs], float) for k in (2, 3))
    entry = {"n_images": len(ids), "objects_per_image": len(pairs) / len(ids), "strata": {}}
    for name, f in STRATA.items():
        m = np.array([f(x) for x in h])
        entry["strata"][name] = {"n": int(m.sum()), "base": float(b[m].mean()), "rl": float(r[m].mean()),
                                 "delta": boot(b[m], r[m], img[m])}
    entry["per_caption"] = {side: dict(zip(("main_correct", "other_correct", "wrong"), [x / len(ids) for x in c]))
                            for side, c in counts.items()}
    result[arm] = entry
    s = entry["strata"]
    print(f"{RUN} {arm}: recall all {100 * s['all']['delta'][0]:+.1f}  main {100 * s['main']['delta'][0]:+.1f}  "
          f"none {100 * s['none']['delta'][0]:+.1f}  per caption {entry['per_caption']}")
json.dump(result, open(out_path, "w"), indent=1)
