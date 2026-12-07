"""Path and provenance helpers for the named-run artifact store.

Every generated artifact belongs below ``runs/<run-name>``. Input manifests and images
remain source data, but rollout caches, judge replies, labels, probes, GRPO checkpoints and
evaluation outputs can all be recovered from the run name alone.
"""
import fcntl
import glob
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import tempfile

from safetensors import safe_open, SafetensorError


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = os.environ.get("PROBE_STORE", os.path.join(ROOT, "store"))  # set PROBE_STORE to put runs elsewhere
RUNS = os.path.join(STORE, "runs")

# Written by rollout_acts.py. These fields define the generated text/activations.
META_FIELDS = ["model", "adapter", "manifest", "manifest_sha256", "prompt",
               "n_rollouts_per_image", "decoding", "temperature", "top_p",
               "max_new_tokens", "max_pixels", "acts"]
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:12]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run_name(name):
    """Keep a run name a name, never an absolute path or traversal."""
    if not RUN_NAME_RE.fullmatch(name) or name in (".", ".."):
        raise ValueError(
            "run name must start with a letter or digit and contain only letters, "
            "digits, '.', '_' or '-'"
        )
    return name


def run_dir(name):
    return os.path.join(RUNS, validate_run_name(name))


def rollout_dir(run, split):
    return os.path.join(run_dir(run), "rollouts", split)


def judge_tag(judge):
    """Name one judge configuration by model, detail and system-prompt content."""
    sys_file = judge["sys_file"]
    path = sys_file if os.path.isabs(sys_file) else os.path.join(ROOT, sys_file)
    body = open(path).read()
    h = fingerprint({"model": judge["model"], "detail": judge["detail"], "sys": body})
    return f"{judge['model']}-{judge['detail']}-{h}"


def judged_dir(run, split, judge):
    return os.path.join(run_dir(run), "judged", split, judge_tag(judge))


def manifest_path(manifest):
    return manifest if os.path.isabs(manifest) else os.path.join(ROOT, manifest)


def manifest_ids(manifest):
    return [m["image_id"] for m in json.load(open(manifest_path(manifest)))]


def manifest_sha256(manifest):
    return file_sha256(manifest_path(manifest))


def image_jsons(directory):
    """Per-image outputs only: every stage may also drop summary JSON beside them."""
    summaries = ("meta.json", "judge_labels.json", "results.json", "report.json")
    return sorted(f for f in glob.glob(os.path.join(directory, "*.json"))
                  if os.path.basename(f) not in summaries)


def missing(directory, ids, extensions=(".json",)):
    """IDs without every required, readable artifact file."""
    absent = []
    for image_id in ids:
        paths = [os.path.join(directory, f"{image_id}{ext}") for ext in extensions]
        if any(not os.path.isfile(path) for path in paths):
            absent.append(image_id)
            continue
        try:
            with open(paths[0]) as handle:
                doc = json.load(handle)
            if doc.get("image_id") != image_id:
                raise ValueError("wrong image id")
            if not isinstance(doc.get("rollouts"), list):
                raise ValueError("no rollout list")
            for path in paths[1:]:
                if path.endswith(".safetensors"):
                    with safe_open(path, framework="pt") as tensors:
                        if not {"h", "qt"}.issubset(tensors.keys()):
                            raise ValueError("incomplete activation file")
        except (OSError, ValueError, AttributeError, SafetensorError):
            absent.append(image_id)
    return absent


_PARSEABLE = None


def judge_parseable():
    """Borrow judge_openai.py's own reply test rather than restating it.

    call() returns its error text as the raw reply once retries run out, so a rollout lost to
    a 429 reads as a string but is not a judgement. Testing only isinstance would mark the
    stage done here while judge_openai.py would redo it -- and judge_labels.py drops those
    replies, so the loss would surface as a quietly smaller label set rather than an error.
    That module is stdlib-only at import (0.02 s), unlike rollout_acts.py which pulls in
    torch, so borrowing costs nothing and removes the chance of drift.
    """
    global _PARSEABLE
    if _PARSEABLE is None:
        spec = importlib.util.spec_from_file_location(
            "judge_openai_predicate", os.path.join(ROOT, "src", "extract", "judge_openai.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PARSEABLE = module.parseable
    return _PARSEABLE


def missing_judgements(source_dir, judged_dir, ids):
    """IDs whose judge file does not cover the current source rollouts."""
    parseable = judge_parseable()
    absent = []
    for image_id in ids:
        try:
            source = json.load(open(os.path.join(source_dir, f"{image_id}.json")))
            judged = json.load(open(os.path.join(judged_dir, f"{image_id}.json")))
            expected = {row["rollout"] for row in source["rollouts"]}
            actual = {row["rollout"] for row in judged["rollouts"]
                      if isinstance(row.get("raw"), str) and parseable(row["raw"])}
            if judged.get("image_id") != image_id or actual != expected:
                absent.append(image_id)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            absent.append(image_id)
    return absent

def meta_mismatches(directory, want):
    """Missing, unreadable, or incompatible rollout metadata."""
    path = os.path.join(directory, "meta.json")
    if not os.path.exists(path):
        return ["meta.json is missing"]
    try:
        have = json.load(open(path))
    except (OSError, ValueError, TypeError):
        return ["meta.json is unreadable"]
    return [f"{field}: dump has {have.get(field)!r}, config asks {want[field]!r}"
            for field in META_FIELDS if field in want and have.get(field) != want[field]]


def git_commit():
    out = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def ledger_path(run):
    return os.path.join(run_dir(run), "run.json")


def load_ledger(run):
    path = ledger_path(run)
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def record_stage(run, ledger, name=None, entry=None):
    """Write one stage's entry into the ledger on disk, keeping entries other processes wrote.

    Two seeds' GRPO stages run as separate run.py processes on one run. Each loaded the ledger
    when it started, so saving its own copy whole would drop whatever the other finished in
    the meantime. Under a lock this re-reads the file and changes only this stage's entry;
    with no name it just creates the ledger if it does not exist yet.
    """
    os.makedirs(run_dir(run), exist_ok=True)
    with open(ledger_path(run) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        disk = load_ledger(run) or ledger
        if name is not None:
            disk["stages"][name] = entry
        save_ledger(run, disk)
    if name is not None:
        ledger["stages"][name] = entry


def record_config(run, ledger, key, value):
    """Set one top-level config key in the ledger on disk, under the same lock as record_stage.

    Only run.py's transfer block changes after creation (entries are added, never edited)."""
    os.makedirs(run_dir(run), exist_ok=True)
    with open(ledger_path(run) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        disk = load_ledger(run) or ledger
        disk["config"][key] = value
        save_ledger(run, disk)
    ledger["config"][key] = value


def save_ledger(run, doc):
    """Atomically replace the ledger so interruption cannot leave invalid JSON."""
    directory = run_dir(run)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".run.", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(doc, handle, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, ledger_path(run))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
