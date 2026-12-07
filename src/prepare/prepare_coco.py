"""Build the COCO probe / RL manifests and download their images.

    probe_train, rl_train   <- train2014
    probe_test,  rl_test    <- val2014, only the images COCO 2017 kept out of train2017

COCO's test2014 has no public annotations, and the GT objects are what image selection,
CHAIR and object recall need, so val2014 is the held-out side. Only its val2017 part is used:
COCO 2017 moved the other ~35.5k val2014 images into train2017, and LLaVA-1.5's instruction
data draws its images from train2017. val2017 is a subset of val2014 with the same image ids,
so every image here is still a COCO 2014 file.

Images are drawn at random (--seed) from those with >= --min-objects distinct categories,
each source shuffled once so a split's images do not depend on the size of a later split.
The four splits are disjoint by image id, and no two selected images may have identical bytes.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval%s.zip"
IMG_URL = "http://images.cocodataset.org/%s/COCO_%s_%012d.jpg"

# split -> the COCO 2014 image set it draws from, in the order each source is carved up
SOURCE = {
    "probe_train": "train2014",
    "rl_train": "train2014",
    "probe_test": "val2014",
    "rl_test": "val2014",
}


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--gt-prefix",
        default="new_data/coco_",
        help="ground truth is <prefix><train2014|val2014>_gt.json",
    )
    p.add_argument("--val2017-ids", default="new_data/coco_val2017_ids.json")
    p.add_argument(
        "--image-prefix",
        default="new_data/coco_",
        help="images land in <prefix><train2014|val2014>/",
    )
    p.add_argument("--manifest-dir", default="new_data/coco_v2")
    p.add_argument(
        "--raw-dir",
        default="new_data/raw",
        help="scratch space for the annotation zips",
    )

    p.add_argument(
        "--min-objects",
        type=int,
        default=2,
        help="minimum number of distinct object categories in an image",
    )
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--probe_train_size", type=int, default=1000)
    p.add_argument("--probe_test_size", type=int, default=300)
    p.add_argument("--rl_train_size", type=int, default=3000)
    p.add_argument("--rl_test_size", type=int, default=1000)

    p.add_argument("--workers", type=int, default=16)

    p.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep the annotation zips + extracted json",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="rebuild ground truth even if it already exists",
    )

    return p.parse_args()


def ensure_parent_dir(path):
    """Create the parent directory of path if one is specified."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def download(url, dest):
    """Stream url -> dest, printing progress. Writes .part then renames."""
    part = dest + ".part"

    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0

        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break

            f.write(chunk)
            done += len(chunk)

            if total:
                print(
                    f"\r  {os.path.basename(dest)} "
                    f"{done >> 20}/{total >> 20} MB",
                    end="",
                    flush=True,
                )

    print()
    os.replace(part, dest)


def gt_path(args, source):
    return f"{args.gt_prefix}{source}_gt.json"


def image_path(args, source, image_id):
    return os.path.join(
        f"{args.image_prefix}{source}",
        f"COCO_{source}_{int(image_id):012d}.jpg",
    )


def load_instances(args, year, source):
    """Download the year's annotation zip if needed and load instances_<source>.json."""
    os.makedirs(args.raw_dir, exist_ok=True)

    zip_path = os.path.join(args.raw_dir, f"annotations_trainval{year}.zip")
    ann_path = os.path.join(args.raw_dir, f"instances_{source}.json")

    if not os.path.exists(ann_path):
        if not os.path.exists(zip_path):
            print(f"[1/4] downloading {os.path.basename(zip_path)} (241 MB)")
            download(ANN_URL % year, zip_path)

        print(f"[1/4] extracting instances_{source}.json")

        with (
            zipfile.ZipFile(zip_path) as z,
            z.open(f"annotations/instances_{source}.json") as src,
            open(ann_path, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)

    with open(ann_path) as f:
        return json.load(f)


def build_gt(args):
    """
    Write, for train2014 and val2014:

        image_id (str) -> sorted list of distinct COCO category names

    and the list of val2017 image ids. 'min_objects' therefore counts DISTINCT categories,
    not object instances.
    """
    for source in ("train2014", "val2014"):
        path = gt_path(args, source)

        if os.path.exists(path) and not args.force:
            print(f"[1/4] gt exists, skipping: {path}")
            continue

        ann = load_instances(args, "2014", source)
        cat_name = {c["id"]: c["name"] for c in ann["categories"]}

        gt = {}
        for annotation in ann["annotations"]:
            image_id = str(annotation["image_id"])
            gt.setdefault(image_id, set()).add(cat_name[annotation["category_id"]])

        gt = {
            image_id: sorted(categories)
            for image_id, categories in sorted(gt.items(), key=lambda kv: int(kv[0]))
        }

        ensure_parent_dir(path)
        with open(path, "w") as f:
            json.dump(gt, f)

        print(f"[1/4] wrote {path}  images={len(gt)}  categories={len(cat_name)}")

    if os.path.exists(args.val2017_ids) and not args.force:
        print(f"[1/4] val2017 ids exist, skipping: {args.val2017_ids}")
    else:
        ann = load_instances(args, "2017", "val2017")
        ids = sorted(image["id"] for image in ann["images"])

        ensure_parent_dir(args.val2017_ids)
        with open(args.val2017_ids, "w") as f:
            json.dump(ids, f)

        print(f"[1/4] wrote {args.val2017_ids}  images={len(ids)}")

    if not args.keep_raw and os.path.isdir(args.raw_dir):
        raw = [
            name
            for name in os.listdir(args.raw_dir)
            if name.startswith(("annotations_trainval", "instances_"))
        ]

        for name in raw:
            os.remove(os.path.join(args.raw_dir, name))

        if raw:
            print("[1/4] removed raw annotation files (pass --keep-raw to keep them)")


def select_ids(args, sizes):
    """
    Draw each source's splits from one seeded shuffle of its eligible images.

    Returns the merged ground truth and {split: sorted image ids}.
    """
    with open(gt_path(args, "train2014")) as f:
        train_gt = json.load(f)

    with open(gt_path(args, "val2014")) as f:
        val_gt = json.load(f)

    with open(args.val2017_ids) as f:
        val2017 = {str(image_id) for image_id in json.load(f)}

    # COCO ids are unique across the 2014 sets, and val2017 is carved out of val2014, so the
    # held-out pool (val2014 gt restricted to val2017) can never reach a train2014 image.
    assert set(train_gt).isdisjoint(val_gt), "train2014 and val2014 share image ids"
    assert val2017.isdisjoint(train_gt), "val2017 ids found in train2014"

    pools = {
        "train2014": train_gt,
        "val2014": {i: objs for i, objs in val_gt.items() if i in val2017},
    }

    split_ids = {}

    for source, gt in pools.items():
        names = [name for name in SOURCE if SOURCE[name] == source]
        need = sum(sizes[name] for name in names)

        eligible = sorted(
            (i for i, objects in gt.items() if len(objects) >= args.min_objects),
            key=int,
        )

        if len(eligible) < need:
            raise RuntimeError(
                f"Need {need} {source} images, but only {len(eligible)} have "
                f">={args.min_objects} distinct categories. Lower the split sizes "
                f"or --min-objects."
            )

        # shuffle, not sample: a prefix of a shuffle does not move when a later split grows
        random.Random(args.seed).shuffle(eligible)

        start = 0
        for name in names:
            split_ids[name] = sorted(eligible[start:start + sizes[name]], key=int)
            start += sizes[name]

        label = "val2014 ∩ val2017" if source == "val2014" else source
        print(
            f"[2/4] {label}: {len(gt)} annotated images -> {len(eligible)} with "
            f">={args.min_objects} distinct categories -> {need} drawn "
            f"({' + '.join(f'{sizes[n]} {n}' for n in names)})"
        )

    names = list(split_ids)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert set(split_ids[names[i]]).isdisjoint(split_ids[names[j]]), (
                f"{names[i]} and {names[j]} overlap"
            )

    return {**train_gt, **val_gt}, split_ids


def fetch_image(args, source, image_id):
    """Download one COCO image if it is not already present."""
    dest = image_path(args, source, image_id)

    if os.path.exists(dest):
        return 0

    part = dest + ".part"

    with urllib.request.urlopen(IMG_URL % (source, source, int(image_id))) as r, open(
        part, "wb"
    ) as f:
        shutil.copyfileobj(r, f)

    os.replace(part, dest)

    return 1


def check_distinct_content(args, split_ids):
    """No two selected images may be byte-identical, within a split or across splits."""
    seen = {}

    for name, ids in split_ids.items():
        for image_id in ids:
            with open(image_path(args, SOURCE[name], image_id), "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()

            seen.setdefault(digest, []).append(f"{name}:{image_id}")

    dupes = [where for where in seen.values() if len(where) > 1]
    if dupes:
        raise RuntimeError(f"byte-identical images selected: {dupes}")

    print(f"[4/4] {len(seen)} images, all byte-distinct")


def write_manifests(args, gt, split_ids):
    """Write one manifest JSON file for each split."""
    os.makedirs(args.manifest_dir, exist_ok=True)

    for name, ids in split_ids.items():
        source = SOURCE[name]
        manifest = [
            {
                "image_id": int(image_id),
                "file_name": os.path.basename(image_path(args, source, image_id)),
                "path": image_path(args, source, image_id),
                "objects": gt[image_id],
                "coco_split": source,
            }
            for image_id in ids
        ]

        path = os.path.join(args.manifest_dir, f"{name}.json")

        with open(path, "w") as f:
            json.dump(manifest, f, indent=1)

        mb = sum(os.path.getsize(m["path"]) for m in manifest) >> 20
        objs = sum(len(m["objects"]) for m in manifest) / len(manifest)

        print(
            f"      {name:<12} {len(manifest):5d} images  {mb:4d} MB  "
            f"{objs:.1f} categories/image  {source}  -> {path}"
        )


def main():
    args = parse_args()

    sizes = {
        "probe_train": args.probe_train_size,
        "probe_test": args.probe_test_size,
        "rl_train": args.rl_train_size,
        "rl_test": args.rl_test_size,
    }

    if any(size <= 0 for size in sizes.values()):
        raise ValueError("Split sizes must be positive.")

    for name, size in sizes.items():
        print(f"  {name:<12} {size:5d}  from {SOURCE[name]}")

    build_gt(args)

    gt, split_ids = select_ids(args, sizes)

    jobs = [(SOURCE[name], image_id) for name, ids in split_ids.items() for image_id in ids]

    for source in set(SOURCE.values()):
        os.makedirs(f"{args.image_prefix}{source}", exist_ok=True)

    print(f"[3/4] downloading {len(jobs)} images...")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        got = list(ex.map(lambda job: fetch_image(args, *job), jobs))

    print(f"[3/4] images: {sum(got)} downloaded, {len(got) - sum(got)} already present")

    check_distinct_content(args, split_ids)

    write_manifests(args, gt, split_ids)

    all_ids = [image_id for ids in split_ids.values() for image_id in ids]
    assert len(all_ids) == len(set(all_ids))
    print(f"\nDONE  {len(all_ids)} unique images across {len(split_ids)} disjoint splits")


if __name__ == "__main__":
    main()
