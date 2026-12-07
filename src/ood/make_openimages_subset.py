"""A fixed random sample of an Open Images V7 split as a captioning manifest in the rl_test.json format.
Open Images (Kuznetsova et al., IJCV 2020):
https://storage.googleapis.com/openimages/web/download_v7.html. Download into an empty directory:
    train-images-boxable-with-rotation.csv  https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv
    test-images-with-rotation.csv           https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv
    oidv7-test-annotations-human-imagelabels.csv, oidv7-class-descriptions.csv   https://storage.googleapis.com/openimages/v7/
and the COCO 2014 annotations (http://images.cocodataset.org/annotations/annotations_trainval2014.zip) for --coco-ann.

    # the shipped new_data/openimages/{test300,train3000}.json
    python -I src/ood/make_openimages_subset.py --download-dir <download dir> --coco-ann <COCO annotations dir> \
        --split test --n 300 --seed 42 --out-dir new_data/openimages --name test300
    python -I src/ood/make_openimages_subset.py --download-dir <download dir> --coco-ann <COCO annotations dir> \
        --split train --n 3000 --seed 42 --out-dir new_data/openimages --name train3000 \
        --img-dir new_data/openimages/train3000_images

Pool: the sorted ImageIDs of the split's boxable image list, minus every image whose Flickr photo id (from
OriginalURL) is the Flickr photo id of a COCO 2014 train or val image. The sample is drawn uniformly without
replacement from the pool with numpy.random.default_rng(seed), so it depends only on --split, --n, --seed and the COCO
exclusion. No image is inspected or filtered after the draw.

Images: the CVDF copies, https://open-images-dataset.s3.amazonaws.com/<split>/<ImageID>.jpg (longest side 1024, no
EXIF), rotated counterclockwise by the Rotation column (the angle that restores the Flickr user's orientation; an empty
value means unknown and the image is left as stored), then resized to --max-side px on the longest side (Lanczos) and
written as JPEG quality 95. The raw downloads stay in <download-dir>/raw/<split>/.

image_id is the image's position in the sorted ImageIDs of the whole split list (before the COCO exclusion), so it is
stable and small. `objects` is empty: Open Images labels are not COCO's exhaustive object lists, so only judged metrics
apply. For test images the human-verified image-level labels are kept (oi_labels_pos / oi_labels_neg, display names)
for later analysis; nothing in the evaluation reads them.
"""
import argparse
import csv
import io
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

LISTS = {"train": "train-images-boxable-with-rotation.csv", "test": "test-images-with-rotation.csv",
         "validation": "validation-images-with-rotation.csv"}  # validation: the offline reward check's images
URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"


def flickr_id(url):
    return os.path.basename(url).split("_")[0] if url else None


def coco_flickr_ids(ann_dir):
    ids = set()
    for f in ("instances_train2014.json", "instances_val2014.json"):
        for im in json.load(open(os.path.join(ann_dir, f)))["images"]:
            ids.add(flickr_id(im.get("flickr_url")))
    ids.discard(None)
    return ids


def fetch(split, iid, raw_dir, tries=4):
    path = os.path.join(raw_dir, f"{iid}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for k in range(tries):
        try:
            with urllib.request.urlopen(URL.format(split=split, id=iid), timeout=60) as r:
                data = r.read()
            Image.open(io.BytesIO(data)).verify()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** k)
    raise RuntimeError(f"{split}/{iid}: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--coco-ann", required=True, help="directory with instances_{train,val}2014.json")
    ap.add_argument("--split", default="test", choices=sorted(LISTS))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--out-dir", default="new_data/openimages")
    ap.add_argument("--name", default="test300")
    ap.add_argument("--img-dir", default=None, help="where the resized images go; default <out-dir>/images")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    rows = sorted(csv.DictReader(open(os.path.join(args.download_dir, LISTS[args.split]))), key=lambda r: r["ImageID"])
    assert len({r["ImageID"] for r in rows}) == len(rows)
    index = {r["ImageID"]: i for i, r in enumerate(rows)}
    coco = coco_flickr_ids(args.coco_ann)
    pool = [r for r in rows if flickr_id(r["OriginalURL"]) not in coco]
    print(f"{len(rows)} {args.split} images, {len(rows) - len(pool)} share a Flickr photo id with COCO 2014 "
          f"({len(coco)} COCO ids) and are excluded; pool {len(pool)}")
    pick = np.random.default_rng(args.seed).choice(len(pool), size=args.n, replace=False)
    sample = [pool[i] for i in sorted(pick)]

    raw_dir = os.path.join(args.download_dir, "raw", args.split)
    img_dir = args.img_dir or os.path.join(args.out_dir, "images")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        raws = list(ex.map(lambda r: fetch(args.split, r["ImageID"], raw_dir), sample))
    print(f"downloaded {len(raws)} images -> {raw_dir}")

    labels = {}
    if args.split == "test":
        names = {r[0]: r[1] for r in csv.reader(open(os.path.join(args.download_dir, "oidv7-class-descriptions.csv")))}
        want = {r["ImageID"] for r in sample}
        for r in csv.DictReader(open(os.path.join(args.download_dir, "oidv7-test-annotations-human-imagelabels.csv"))):
            if r["ImageID"] in want:
                pos, neg = labels.setdefault(r["ImageID"], (set(), set()))
                (pos if float(r["Confidence"]) > 0 else neg).add(names.get(r["LabelName"], r["LabelName"]))

    manifest, rotated = [], 0
    for r, raw in zip(sample, raws):
        im = Image.open(raw).convert("RGB")
        stored = im.size
        rot = int(float(r["Rotation"])) if r["Rotation"] else 0
        if rot:
            im = im.rotate(rot, expand=True)
            rotated += 1
        scale = args.max_side / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        name = f"{r['ImageID']}.jpg"
        im.save(os.path.join(img_dir, name), "JPEG", quality=95)
        m = {"image_id": index[r["ImageID"]], "oi_image_id": r["ImageID"], "file_name": name,
             "path": os.path.join(img_dir, name), "objects": [], "oi_split": args.split,
             "rotation": r["Rotation"] or None, "stored_size": list(stored), "size": list(im.size),
             "flickr_url": r["OriginalURL"], "flickr_page": r["OriginalLandingURL"], "author": r["Author"],
             "license": r["License"]}
        if args.split == "test":
            pos, neg = labels.get(r["ImageID"], (set(), set()))
            m["oi_labels_pos"], m["oi_labels_neg"] = sorted(pos), sorted(neg)
        manifest.append(m)
    assert len({m["image_id"] for m in manifest}) == len(manifest)
    out = os.path.join(args.out_dir, f"{args.name}.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1)
    w = [max(m["stored_size"]) for m in manifest]
    print(f"wrote {out}: {len(manifest)} images, {rotated} rotated, stored longest side median {int(np.median(w))} px, "
          f"{sum(x < args.max_side for x in w)} below {args.max_side} px")


if __name__ == "__main__":
    main()
