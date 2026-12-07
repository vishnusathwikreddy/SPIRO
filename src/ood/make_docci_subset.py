"""A fixed random sample of a DOCCI split as a captioning manifest in the rl_test.json format.

DOCCI (Onoe et al., ECCV 2024): https://google.github.io/docci. Download into an empty directory:
    docci_descriptions.jsonlines  https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines
    docci_images.tar.gz           https://storage.googleapis.com/docci/data/docci_images.tar.gz

    # the shipped new_data/docci/{test300,train3000}.json
    python -I src/ood/make_docci_subset.py --download-dir <download dir> \
        --n 300 --seed 42 --out-dir new_data/docci --name test300
    python -I src/ood/make_docci_subset.py --download-dir <download dir> --split train \
        --n 3000 --seed 42 --out-dir new_data/docci --name train3000 --img-dir new_data/docci/train3000_images

The sample is drawn uniformly without replacement from the sorted example_ids of --split (default
test), so it depends only on --split, --n and --seed. Images are resized to --max-side px on the longest side (COCO scale) and
written as JPEG; only members of the sample are read from the archive, by basename, never
extracted with their archive paths. `objects` is empty: DOCCI has no COCO labels, so only judged
metrics apply (compare_greedy_arms.py reports gt_object_recall as NaN for such images).
"""
import argparse
import io
import json
import os
import tarfile

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--out-dir", default="new_data/docci")
    ap.add_argument("--name", default="test300")
    ap.add_argument("--split", default="test", choices=["train", "test", "qual_dev", "qual_test"])
    ap.add_argument("--img-dir", default=None, help="where the resized images go; default <out-dir>/images")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(os.path.join(args.download_dir, "docci_descriptions.jsonlines"))]
    pool = sorted((r for r in rows if r["split"] == args.split), key=lambda r: r["example_id"])
    pick = np.random.default_rng(args.seed).choice(len(pool), size=args.n, replace=False)
    sample = {pool[i]["image_file"]: pool[i] for i in sorted(pick)}
    print(f"{len(pool)} {args.split} examples, sampled {len(sample)}")

    img_dir = args.img_dir or os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    sizes = {}
    with tarfile.open(os.path.join(args.download_dir, "docci_images.tar.gz"), "r:gz") as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if not member.isfile() or name not in sample:
                continue
            im = Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            sizes[name] = im.size
            scale = args.max_side / max(im.size)
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            im.save(os.path.join(img_dir, name), "JPEG", quality=95)
            if len(sizes) == len(sample):
                break
    missing = sorted(set(sample) - set(sizes))
    if missing:
        raise SystemExit(f"{len(missing)} sampled images not in the archive, e.g. {missing[:3]}")

    manifest = []
    for name, r in sample.items():
        manifest.append({"image_id": int(r["example_id"].split("_")[-1]), "example_id": r["example_id"],
                         "file_name": name, "path": os.path.join(img_dir, name), "objects": [],
                         "docci_split": args.split, "original_size": list(sizes[name]),
                         "description": r["description"]})
    assert len({m["image_id"] for m in manifest}) == len(manifest)
    out = os.path.join(args.out_dir, f"{args.name}.json")
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1)
    w = [max(s) for s in sizes.values()]
    print(f"wrote {out}: {len(manifest)} images, original longest side median {int(np.median(w))} px")


if __name__ == "__main__":
    main()
