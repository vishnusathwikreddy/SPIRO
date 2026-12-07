"""Read the rollout activations written by src/extract/rollout_acts.py.

Activations stay on disk and are memory-mapped -- indexing a rollout reads only that
rollout's bytes, so a 37 GB cache can be used from a laptop-sized process.

    from rollout_data import Rollouts
    R = Rollouts("<store>/runs/<run>/rollouts/probe_train")
    print(len(R))                 # rollouts
    r = R.rows[0]                 # dict: image_id, text, token_char_spans, finished, ...
    h = R.acts(0)                 # [n_tokens, n_layers, d] fp16, this rollout only
    q = R.qt(0)                   # [n_layers, d]  last prompt token (pre-generation)

    for image_id, idxs in R.by_image().items():   # GRPO groups: same prompt, N rollouts
        ...

A rollout carries NO LABEL of its own -- rollout_acts.py extracts, it does not judge. Pass
judgedir= to attach the labels written by src/train/judge_labels.py:

    R = Rollouts("<store>/runs/<run>/rollouts/probe_train", judgedir="<store>/runs/<run>/labels/probe_train")
    R.rows[0]["judge_count"]     # findings in this rollout -- the GRPO reward
    R.rows[0]["judge_spans"]     # [(start, end)] the judge quoted -- the POSITIVES
    R.rows[0]["five_token_groups"] # representation-token indices and binary labels
    R.group_size                 # tokens per labelled unit (5 unless judge_labels.py changed it)
    R.five_token_acts(0)         # [n_complete_groups, n_layers, d]
    R.rows[0]["judge_findings"]  # quote / type / confidence / reason per finding

Rollouts with no judge label are dropped and the count is printed; see _attach_judge.

On disk, each image has `<image_id>.json` and `<image_id>.safetensors`; `meta.json`
describes the run. A row index is only stable within one run, so group by `image_id`
rather than relying on position.

`has_acts` is False for a --no-acts run (text sampled, no safetensors written); acts() and
qt() raise there rather than returning something empty.
"""
import glob
import hashlib
import json
import os

from safetensors import safe_open


def rollout_fingerprint(row):
    """Stable identity for the caption whose token labels/activations are being joined."""
    payload = json.dumps(
        {"text": row["text"], "token_ids": row["token_ids"]},
        ensure_ascii=False, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


ACTIVATION_SOURCE_FIELDS = (
    "model", "adapter", "prompt", "max_pixels", "layers", "hidden_size",
    "n_hidden_layers",
)


def activation_source(meta):
    """The run properties that determine the meaning and shape of hidden states."""
    return {
        "format": "activation_source_v1",
        **{field: meta.get(field) for field in ACTIVATION_SOURCE_FIELDS},
    }


def validate_activation_source(expected, meta, context):
    """Reject a checkpoint or dataset built from incompatible hidden states."""
    if not expected:
        raise ValueError(
            f"{context} has no activation provenance; regenerate or retrain it with current code")
    actual = activation_source(meta)
    mismatches = {
        field: (expected.get(field), actual.get(field))
        for field in ("format", *ACTIVATION_SOURCE_FIELDS)
        if expected.get(field) != actual.get(field)
    }
    if mismatches:
        details = ", ".join(
            f"{field}={old!r} (expected) vs {new!r} (actual)"
            for field, (old, new) in mismatches.items()
        )
        raise ValueError(f"{context} activation provenance mismatch: {details}")
    return actual


class Rollouts:
    def __init__(self, rundir, judgedir=None):
        self.rundir = rundir
        self.rows, self._h = [], {}
        self.group_size = None      # set by _attach_judge; None when unlabelled
        self._load_per_image(rundir)
        self.n_judge_dropped = 0
        if judgedir:
            self._attach_judge(judgedir)

    def _attach_judge(self, judgedir):
        """Attach rollout-level and five-token labels written by judge_labels.py.

        A rollout with no judge label is DROPPED, not defaulted to zero: the judge run may
        still be in flight, and a missing label silently read as "no hallucinations" is the
        one failure mode that would corrupt the labels invisibly. Row ORDER is preserved and
        acts()/qt() are unaffected, since offsets live on the row, not in its position.
        """
        lab, sizes = {}, set()
        for jf in sorted(glob.glob(os.path.join(judgedir, "*.json"))):
            if os.path.basename(jf) in ("meta.json", "judge_labels.json"):
                continue
            doc = json.load(open(jf))
            sizes.add(doc.get("group_size", 5))   # default 5: labels written before --group-size
            for r in doc["rollouts"]:
                if "rollout_fingerprint" not in r:
                    raise SystemExit(
                        f"{jf} has legacy labels without rollout provenance; "
                        "re-run judge_labels.py")
                lab[(doc["image_id"], r["rollout"])] = r
        if len(sizes) > 1:
            raise SystemExit(f"{judgedir} mixes group sizes {sorted(sizes)}; re-run judge_labels.py")
        self.group_size = sizes.pop() if sizes else 5
        kept = []
        for r in self.rows:
            j = lab.get((r["image_id"], r["rollout"]))
            if j is None:
                continue
            if j["rollout_fingerprint"] != rollout_fingerprint(r):
                raise SystemExit(
                    f"label/rollout mismatch for image {r['image_id']} rollout {r['rollout']}: "
                    f"labels in {judgedir} were generated from different text or token ids")
            r["judge_count"] = j["judge_count"]
            r["judge_spans"] = [tuple(s) for s in j["judge_spans"]]
            r["five_token_groups"] = j["five_token_groups"]
            r["judge_findings"] = j["findings"]
            kept.append(r)
        self.n_judge_dropped = len(self.rows) - len(kept)
        self.rows = kept
        if not self.rows:
            raise SystemExit(f"no rollout in {self.rundir} has a label in {judgedir}")
        print(f"judge labels from {judgedir}: {len(self.rows)} rollouts labelled, "
              f"{self.n_judge_dropped} dropped (unparsed or not yet judged), "
              f"group_size={self.group_size}", flush=True)

    def _load_per_image(self, rundir):
        meta = json.load(open(os.path.join(rundir, "meta.json")))
        self.layers = meta["layers"]
        self.meta = meta
        for jf in sorted(glob.glob(os.path.join(rundir, "*.json"))):
            if os.path.basename(jf) == "meta.json":
                continue
            doc = json.load(open(jf))
            stem = jf[:-len(".json")]
            for r in doc["rollouts"]:
                r["image_id"] = doc["image_id"]
                r["stem"] = stem
                self.rows.append(r)
        self.has_acts = bool(self.rows) and os.path.exists(self.rows[0]["stem"] + ".safetensors")

    def _file(self, stem):
        """safe_open reads the header only; the tensors stay on disk until sliced."""
        if not self.has_acts:
            raise RuntimeError(f"{self.rundir} was written with --no-acts: text only")
        if stem not in self._h:
            self._h[stem] = safe_open(stem + ".safetensors", framework="pt")
        return self._h[stem]

    def __len__(self):
        return len(self.rows)

    def acts(self, i):
        """[n_tokens, n_layers, hidden] for rollout i -- read straight from disk."""
        r = self.rows[i]
        return self._file(r["stem"]).get_slice("h")[r["offset"]:r["offset"] + r["n_tokens"]]

    def five_token_acts(self, i):
        """Represent each complete group with its LAST token's activation.

        Group size is whatever judge_labels.py used; see self.group_size. The indices are
        read from the label file rather than recomputed, so this adapts for free.
        """
        indices = [g["representation_token"] for g in self.rows[i]["five_token_groups"]]
        return self.acts(i)[indices]

    def qt(self, i):
        """[n_layers, hidden] last prompt-token state (shared by an image's rollouts)."""
        r = self.rows[i]
        return self._file(r["stem"]).get_slice("qt")[:]

    def by_image(self):
        """image_id -> [row indices]. Split by THIS key, never by rollout."""
        g = {}
        for i, r in enumerate(self.rows):
            g.setdefault(r["image_id"], []).append(i)
        return g
