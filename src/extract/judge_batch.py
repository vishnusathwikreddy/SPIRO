"""Judge rollouts through the OpenAI Batch API: judge_openai.py's requests at half the price.

Writes what judge_openai.py writes -- one <image_id>.json per image, rollouts
[{rollout, raw, n_gen_tokens, attempts}] -- into the run's judged/<split>/<judge tag>/, so run.py
counts the judge stages done and judge_labels.py reads them unchanged. Every request is
judge_openai.py's: the run's frozen judge model, system prompt and detail, the caption in
JUDGE_USER, JSON mode, max_completion_tokens 4000, default temperature.

A campaign lives in $PROBE_STORE/judge_batches/<name>/ and moves through four commands, each
safe to rerun:

    python src/extract/judge_batch.py prepare --runs <run> [<run> ...]
    python src/extract/judge_batch.py submit  --campaign <name>
    python src/extract/judge_batch.py status  --campaign <name>
    python src/extract/judge_batch.py collect --campaign <name>
    python src/extract/judge_batch.py watch   --campaign <name>   # collect + resubmit until done

prepare spends nothing and needs no key: it writes the request files and prints an estimate.
It takes only rollouts without a readable judgement, so a prepare after collect picks up
exactly what failed or expired. Smoke-test with --limit-images before a full campaign.

Images: --image-source base64 (the default) embeds the file as judge_openai.py does, ~200 KB a
request, so a 200 MB batch file holds ~900 requests (68k requests ~ 76 files). url sends
http://images.cocodataset.org/<split>/<file> -- byte-identical to new_data's copies, checked by
sha256 -- and fits 50,000 requests per file, but COCO serves no HTTPS, so confirm with a smoke
campaign that the API fetches it before using it for everything.
"""
import argparse
import base64
import collections
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "extract")]

import runlib as R  # noqa: E402
import run as RUN  # noqa: E402
from judge_openai import JUDGE_USER, PRICE, load_key, parseable  # noqa: E402

ENDPOINT = "/v1/chat/completions"
MAX_NEW_TOKENS = 4000           # judge_openai.py's --max-new-tokens default
BATCH_PRICE = 0.5               # Batch API price relative to synchronous calls
# Estimates only, for the number prepare prints: a 640x480 COCO image at detail high is ~765
# tokens in OpenAI's tile accounting, and v3 replies are a short JSON list.
IMAGE_TOKENS = {"high": 765, "low": 85}
EST_OUTPUT_TOKENS = 250
SKIP = {"meta.json", "judge_free.json", "judge_labels.json"}
TERMINAL = {"completed", "expired", "cancelled", "failed"}


def campaign_dir(name):
    return os.path.join(R.STORE, "judge_batches", name)


def load_state(name):
    path = os.path.join(campaign_dir(name), "state.json")
    if not os.path.exists(path):
        raise SystemExit(f"no campaign {name!r} at {campaign_dir(name)}")
    return json.load(open(path))


def save_state(state):
    path = os.path.join(campaign_dir(state["name"]), "state.json")
    with open(path + ".tmp", "w") as handle:
        json.dump(state, handle, indent=1)
    os.replace(path + ".tmp", path)


def write_json(path, doc):
    with open(path + ".tmp", "w") as handle:
        json.dump(doc, handle)
    os.replace(path + ".tmp", path)


def run_config(run):
    ledger = R.load_ledger(run)
    if ledger is None:
        raise SystemExit(f"run {run!r} has no run.json under {R.RUNS}")
    return RUN.merge(RUN.DEFAULTS, ledger["config"])


def custom_id(run, split, image_id, rollout):
    return f"{run}|{split}|{image_id}|{rollout}"


def parse_custom_id(cid):
    run, split, image_id, rollout = cid.split("|")
    return run, split, int(image_id), int(rollout)


def coco_url(path):
    name = os.path.basename(path)              # COCO_val2014_000000001993.jpg
    return f"http://images.cocodataset.org/{name.split('_')[1]}/{name}"


def request_body(judge, system, caption, url):
    """judge_openai.call()'s request, as a Batch API body."""
    return {"model": judge["model"],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": [
                             {"type": "text", "text": JUDGE_USER.format(caption=caption)},
                             {"type": "image_url",
                              "image_url": {"url": url, "detail": judge["detail"]}}]}],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": MAX_NEW_TOKENS}


def source_docs(source_dir):
    for path in sorted(glob.glob(os.path.join(source_dir, "*.json"))):
        if os.path.basename(path) not in SKIP:
            yield json.load(open(path))


def judged_rows(judged_dir, image_id):
    """rollout -> row of the image's existing judgement file, if any."""
    try:
        doc = json.load(open(os.path.join(judged_dir, f"{image_id}.json")))
        return {row["rollout"]: row for row in doc["rollouts"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def targets(runs, splits, sys_file=None):
    """(run, split) -> where its captions are and where its judgements go.

    A split is a dataset name, or "eval" / "eval:s<seed>" for the post-GRPO greedy captions,
    which take the directories of run.py's eval:judge / eval:judge:s<seed> stage, or
    "trunc" / "trunc:s<seed>" for the BASE captions cut to those captions' lengths, which
    truncation_null.py --emit-rollouts writes to base_trunc_token/ in that eval chain's dir,
    or "<dataset>_clip<N>" for a dataset's captions cut by src/eval/clip_rollouts.py.

    ``sys_file`` judges with another system prompt than the run's. The judge tag hashes the
    prompt, so those judgements go to their own <tag> directories beside the run's own.
    """
    out = {}
    for run in runs:
        cfg = run_config(run)
        judge = dict(cfg["judge"], **({"sys_file": sys_file} if sys_file else {}))
        system = open(R.manifest_path(judge["sys_file"])).read()
        stages = {s["name"]: s for s in RUN.plan(cfg, run)}
        for split in splits or list(cfg["datasets"]):
            base, _, clip = split.rpartition("_clip")
            if split in cfg["datasets"] or (base in cfg["datasets"] and clip.isdigit()):
                # <dataset>_clip<N>: that dataset's captions cut by src/eval/clip_rollouts.py
                source, judged = R.rollout_dir(run, split), R.judged_dir(run, split, judge)
            elif split.startswith("eval") and "eval:judge" + split[4:] in stages:
                stage = stages["eval:judge" + split[4:]]
                # the stage dir ends in the run's judge tag; swap in this judge's
                source = stage["judge_source"]
                judged = os.path.join(os.path.dirname(stage["dir"]), R.judge_tag(judge))
            elif split.startswith("trunc") and "eval:compare" + split[5:] in stages:
                chain = stages["eval:compare" + split[5:]]["dir"]
                source = os.path.join(chain, "base_trunc_token")
                judged = os.path.join(chain, "base_trunc_token_judged", R.judge_tag(judge))
            else:
                raise SystemExit(f"{run} has no dataset or eval stage {split!r}")
            out[f"{run}|{split}"] = {
                "run": run, "split": split, "judge": dict(judge), "system": system,
                "source_dir": source, "judged_dir": judged}
    return out


def prepare(args):
    name = args.name or time.strftime("judge-%Y%m%d-%H%M%S")
    work = campaign_dir(name)
    if os.path.exists(work) and not args.dry_run:
        raise SystemExit(f"campaign {name!r} already exists: {work}")
    # Request files can be large (base64: ~2.4 GB per model) and are only read by submit, so
    # they may live elsewhere, e.g. scratch; state.json and results stay in the campaign dir.
    requests_dir = os.path.abspath(args.requests_dir or os.path.join(work, "requests"))
    if not args.dry_run:
        os.makedirs(work)
        os.makedirs(requests_dir, exist_ok=True)
    tg = targets(args.runs, args.splits, getattr(args, "sys_file", None))
    images = {}                     # path -> url, so an image is encoded once, not per caption
    chunks, handle, count, size = [], None, 0, 0
    per_target = collections.Counter()
    est_in = 0

    def image_url(path):
        if path not in images:
            if args.image_source == "url":
                images[path] = coco_url(path)
            else:
                data = open(R.manifest_path(path), "rb").read()
                images[path] = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        return images[path]

    for key, t in tg.items():
        for k, doc in enumerate(source_docs(t["source_dir"])):
            if args.limit_images and k >= args.limit_images:
                break
            have = judged_rows(t["judged_dir"], doc["image_id"])
            for row in doc["rollouts"]:
                old = have.get(row["rollout"])
                if old and isinstance(old.get("raw"), str) and parseable(old["raw"]):
                    continue
                body = request_body(t["judge"], t["system"], row["text"], image_url(doc["path"]))
                line = json.dumps({"custom_id": custom_id(t["run"], t["split"], doc["image_id"],
                                                          row["rollout"]),
                                   "method": "POST", "url": ENDPOINT, "body": body}) + "\n"
                if handle is None or count >= args.max_requests or \
                        size + len(line) > args.max_mb * 1e6:
                    if handle:
                        handle.close()
                    chunks.append({"file": os.path.join(requests_dir, f"{name}-{len(chunks):03d}.jsonl"),
                                   "targets": [], "n_requests": 0, "bytes": 0})
                    handle = open(os.devnull if args.dry_run else chunks[-1]["file"], "w")
                    count, size = 0, 0
                handle.write(line)
                count += 1
                size += len(line)
                chunks[-1]["n_requests"] += 1
                chunks[-1]["bytes"] += len(line)
                if key not in chunks[-1]["targets"]:
                    chunks[-1]["targets"].append(key)
                per_target[key] += 1
                est_in += (len(t["system"]) + len(row["text"]) + len(JUDGE_USER)) / 4 \
                    + IMAGE_TOKENS[t["judge"]["detail"]]
    if handle:
        handle.close()

    for t in tg.values():
        t.pop("system")             # recorded in the judged meta.json at collect; not needed here
    state = {"name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "image_source": args.image_source, "endpoint": ENDPOINT,
             "targets": tg, "chunks": chunks}
    if not args.dry_run:
        save_state(state)

    n = sum(per_target.values())
    model = next(iter(tg.values()))["judge"]["model"] if tg else "?"
    pi, po = PRICE.get(model, (1.25, 10.0))
    cost = BATCH_PRICE * (est_in / 1e6 * pi + n * EST_OUTPUT_TOKENS / 1e6 * po)
    print(f"campaign {name}: {n} requests in {len(chunks)} file(s), "
          f"{sum(c['bytes'] for c in chunks) / 1e6:.0f} MB, image source {args.image_source}")
    for key, k in per_target.items():
        print(f"  {key:40} {k:6} requests -> {tg[key]['judged_dir']}")
    print(f"estimate: ~{est_in / 1e6:.2f}M input tokens, ~${cost:.2f} at batch price for {model} "
          f"(assumes {EST_OUTPUT_TOKENS} output tokens a reply; only the bill is exact)")
    if args.dry_run:
        print("dry run: nothing written")
    else:
        print(f"requests in {requests_dir}")
        print(f"next: python src/extract/judge_batch.py submit --campaign {name}")


def client():
    from openai import OpenAI
    return OpenAI(api_key=load_key(), timeout=600, max_retries=3)


def split(args):
    """Cut every not-yet-submitted request file into files of at most --max-requests, so each
    upload is short: over a slow uplink a 40 MB upload runs ~10 minutes, and a dropped
    connection restarts it from zero. Submitted files are left alone."""
    state = load_state(args.campaign)
    out = []
    for chunk in state["chunks"]:
        if chunk.get("batch_id"):
            out.append(chunk)
            continue
        lines = open(chunk["file"]).readlines()
        stem = chunk["file"][:-len(".jsonl")]
        for k in range(0, len(lines), args.max_requests):
            part = lines[k:k + args.max_requests]
            path = f"{stem}-{k // args.max_requests:02d}.jsonl"
            with open(path, "w") as fh:
                fh.writelines(part)
            keys = []
            for line in part:
                run, split_name, _, _ = parse_custom_id(json.loads(line)["custom_id"])
                if f"{run}|{split_name}" not in keys:
                    keys.append(f"{run}|{split_name}")
            out.append({"file": path, "targets": keys, "n_requests": len(part),
                        "bytes": sum(len(x) for x in part)})
        os.remove(chunk["file"])
    before = sum(c["n_requests"] for c in state["chunks"])
    if sum(c["n_requests"] for c in out) != before:
        raise SystemExit("request count changed while splitting; state left as it was")
    state["chunks"] = out
    save_state(state)
    print(f"{len(out)} files ({sum(not c.get('batch_id') for c in out)} not yet submitted), "
          f"{before} requests")


def queue_limited(chunk):
    """A batch rejected because the org's batch queue was full: free, and fine to resubmit."""
    return chunk.get("status") == "failed" and any(
        "limit" in e.lower() and ("token" in e.lower() or "queue" in e.lower())
        for e in chunk.get("errors") or [])


def submit(args, only_queue_limited=False):
    state = load_state(args.campaign)
    api = client()
    submitted = 0
    for chunk in state["chunks"]:
        if chunk.get("batch_id"):
            retry = queue_limited(chunk) if only_queue_limited else (
                args.retry_failed and chunk.get("status") in {"failed", "expired", "cancelled"})
            if not retry:
                continue
        if args.max_batches and submitted >= args.max_batches:
            break
        try:
            if chunk.get("input_file_id"):       # a retry: the file is already uploaded
                upload_id = chunk["input_file_id"]
            else:
                if not os.path.exists(chunk["file"]):
                    raise SystemExit(f"{chunk['file']} is gone (scratch on another node?); "
                                     f"prepare a new campaign -- it skips everything judged")
                # An hour, not the client's 10 minutes: a 40 MB file over a ~70 KB/s uplink
                # takes about 10, and a timeout restarts the upload from zero.
                with open(chunk["file"], "rb") as fh:
                    upload_id = api.files.create(file=fh, purpose="batch", timeout=3600).id
            batch = api.batches.create(input_file_id=upload_id, endpoint=ENDPOINT,
                                       completion_window="24h",
                                       metadata={"campaign": state["name"],
                                                 "chunk": chunk["file"]})
        except Exception as e:      # keep what was submitted; rerun submit to continue
            print(f"{chunk['file']}: submit failed: {type(e).__name__}: {str(e)[:300]}")
            save_state(state)
            raise SystemExit(1)
        chunk.update(input_file_id=upload_id, batch_id=batch.id, status=batch.status,
                     submitted=time.strftime("%Y-%m-%dT%H:%M:%S"), collected=False,
                     errors=None)
        save_state(state)
        submitted += 1
        print(f"{chunk['file']}: {chunk['n_requests']} requests -> batch {batch.id}")
    left = sum(not c.get("batch_id") for c in state["chunks"])
    print(f"submitted {submitted}; {left} file(s) not yet submitted")


def refresh(state, api):
    for chunk in state["chunks"]:
        if not chunk.get("batch_id") or chunk.get("status") in TERMINAL and chunk.get("collected"):
            continue
        b = api.batches.retrieve(chunk["batch_id"])
        counts = b.request_counts
        chunk.update(status=b.status, output_file_id=b.output_file_id,
                     error_file_id=b.error_file_id,
                     counts={"completed": counts.completed, "failed": counts.failed,
                             "total": counts.total} if counts else None,
                     errors=[e.message for e in (b.errors.data or [])] if b.errors else None)
    save_state(state)


def status(args):
    state = load_state(args.campaign)
    refresh(state, client())
    for chunk in state["chunks"]:
        c = chunk.get("counts") or {}
        print(f"{os.path.basename(chunk['file'])}  {chunk.get('batch_id', '-'):34} "
              f"{chunk.get('status', 'not submitted'):12}"
              f" {c.get('completed', 0)}/{c.get('total', chunk['n_requests'])} done,"
              f" {c.get('failed', 0)} failed  {'collected' if chunk.get('collected') else ''}"
              f"{'  ' + '; '.join(chunk['errors']) if chunk.get('errors') else ''}")


def reply(line):
    """(raw, prompt_tokens, completion_tokens) of one batch output line. A failed request
    becomes an unparseable raw string, as judge_openai.py records a call that ran out of
    retries, so it counts as unjudged and the next prepare includes it."""
    response = line.get("response") or {}
    body = response.get("body") or {}
    if line.get("error") or response.get("status_code") != 200:
        error = line.get("error") or body.get("error") or {}
        return (f"__error__ {error.get('code', response.get('status_code'))}: "
                f"{str(error.get('message', ''))[:120]}", 0, 0)
    choice = (body.get("choices") or [{}])[0]
    usage = body.get("usage") or {}
    return ((choice.get("message") or {}).get("content") or "",
            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def merge(state, lines, batch_id):
    """Fold batch output lines into the judged dirs; return (parseable, unreadable, in, out)."""
    by_image = collections.defaultdict(dict)
    good = bad = tok_in = tok_out = 0
    for line in lines:
        run, split, image_id, rollout = parse_custom_id(line["custom_id"])
        raw, p, c = reply(line)
        tok_in += p
        tok_out += c
        good += parseable(raw)
        bad += not parseable(raw)
        by_image[(f"{run}|{split}", image_id)][rollout] = (raw, c)

    for (key, image_id), replies in by_image.items():
        t = state["targets"][key]
        source = json.load(open(os.path.join(t["source_dir"], f"{image_id}.json")))
        rows = judged_rows(t["judged_dir"], image_id)
        for rollout, (raw, c) in replies.items():
            old = rows.get(rollout)
            if old and isinstance(old.get("raw"), str) and parseable(old["raw"]):
                continue            # a caption is judged once; a later campaign never replaces it
            rows[rollout] = {"rollout": rollout, "raw": raw, "n_gen_tokens": c,
                             "attempts": (old or {}).get("attempts", 0) + 1, "batch": batch_id}
        ordered = [rows[r["rollout"]] for r in source["rollouts"] if r["rollout"] in rows]
        os.makedirs(t["judged_dir"], exist_ok=True)
        write_json(os.path.join(t["judged_dir"], f"{image_id}.json"),
                   {"image_id": image_id, "path": source["path"], "n_rollouts": len(ordered),
                    "rollouts": ordered})
    for key in {key for key, _ in by_image}:
        write_meta(state, state["targets"][key])
    return good, bad, tok_in, tok_out


def write_meta(state, t):
    """judge_openai.py's meta.json, plus how the judgements were obtained."""
    path = os.path.join(t["judged_dir"], "meta.json")
    try:
        campaigns = json.load(open(path)).get("campaigns", [])
    except (OSError, ValueError):
        campaigns = []
    if state["name"] not in campaigns:
        campaigns.append(state["name"])
    judge = t["judge"]
    write_json(path, {"judge_model": judge["model"], "base_url": None,
                      "rundir": t["source_dir"], "detail": judge["detail"],
                      "sys_file": judge["sys_file"],
                      "system_prompt": open(R.manifest_path(judge["sys_file"])).read(),
                      "user_prompt": JUDGE_USER, "response_format": "json_object",
                      "max_new_tokens": MAX_NEW_TOKENS, "transport": "openai-batch",
                      "endpoint": state["endpoint"], "image_source": state["image_source"],
                      "campaigns": campaigns})


def collect(args):
    state = load_state(args.campaign)
    api = client()
    refresh(state, api)
    work = campaign_dir(state["name"])
    os.makedirs(os.path.join(work, "results"), exist_ok=True)
    totals = [0, 0, 0, 0]
    for chunk in state["chunks"]:
        if chunk.get("status") not in TERMINAL or chunk.get("collected"):
            continue
        lines = []
        for kind in ("output_file_id", "error_file_id"):
            if chunk.get(kind):
                text = api.files.content(chunk[kind]).text
                with open(os.path.join(work, "results",
                                       f"{chunk['batch_id']}.{kind.split('_')[0]}.jsonl"), "w") as fh:
                    fh.write(text)
                lines += [json.loads(x) for x in text.splitlines() if x.strip()]
        result = merge(state, lines, chunk["batch_id"])
        totals = [a + b for a, b in zip(totals, result)]
        chunk["collected"] = True
        save_state(state)
        print(f"{chunk['file']} ({chunk['status']}): {result[0]} judged, {result[1]} unreadable")

    model = next(iter(state["targets"].values()))["judge"]["model"]
    pi, po = PRICE.get(model, (1.25, 10.0))
    cost = BATCH_PRICE * (totals[2] / 1e6 * pi + totals[3] / 1e6 * po)
    print(f"collected {totals[0]} judgements, {totals[1]} unreadable; "
          f"{totals[2]} in / {totals[3]} out tokens, ~${cost:.2f}")
    for key, t in state["targets"].items():
        ids = [doc["image_id"] for doc in source_docs(t["source_dir"])]
        gap = R.missing_judgements(t["source_dir"], t["judged_dir"], ids)
        print(f"  {key:40} {len(ids) - len(gap)}/{len(ids)} images fully judged")
    running = sum(bool(c.get("batch_id")) and not c.get("collected") for c in state["chunks"])
    unsent = sum(not c.get("batch_id") for c in state["chunks"])
    if running:
        print(f"{running} batch(es) still running; collect again later")
    if unsent:
        print(f"{unsent} file(s) never submitted; submit (or watch) sends them")


def watch(args):
    """Collect batches as they finish and submit what the batch queue had no room for, until
    every file is in. A batch over the org's queue limit fails at validation, unbilled, so
    resubmitting it each round is how a campaign bigger than the queue drains in rounds."""
    resubmit = argparse.Namespace(campaign=args.campaign, max_batches=0, retry_failed=False)
    while True:
        for step in (lambda: collect(args), lambda: submit(resubmit, only_queue_limited=True)):
            try:
                step()
            except (Exception, SystemExit) as e:    # a network blip must not end the watch
                print(f"{time.strftime('%H:%M:%S')}: {type(e).__name__}: {str(e)[:200]}",
                      flush=True)
        state = load_state(args.campaign)
        left = [c for c in state["chunks"] if not c.get("batch_id") or queue_limited(c)
                or c.get("status") not in TERMINAL or not c.get("collected")]
        if not left:
            print("every batch finished and collected; images not fully judged above (e.g. "
                  "after an expiry) are picked up by a new prepare")
            return
        print(f"{time.strftime('%H:%M:%S')}: {len(left)} file(s) queued or running; "
              f"next check in {args.interval}s", flush=True)
        time.sleep(args.interval)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    pp = sub.add_parser("prepare", help="write request files; spends nothing")
    pp.add_argument("--runs", nargs="+", required=True)
    pp.add_argument("--splits", nargs="+", help="default: every dataset of each run")
    pp.add_argument("--name", help="campaign name (default: judge-<timestamp>)")
    pp.add_argument("--image-source", choices=["base64", "url"], default="base64")
    pp.add_argument("--sys-file", help="judge with this system prompt instead of the run's "
                                      "(e.g. src/extract/judge_v3_nohedge.txt)")
    pp.add_argument("--limit-images", type=int, default=0,
                    help="only the first N images of each run and split; for a smoke campaign")
    pp.add_argument("--max-requests", type=int, default=50000, help="Batch API cap per file")
    pp.add_argument("--max-mb", type=float, default=190, help="Batch API cap is 200 MB per file")
    pp.add_argument("--requests-dir",
                    help="where the request files go (default: the campaign dir); base64 "
                         "files run to ~2.4 GB per model, so scratch is the place for them")
    pp.add_argument("--dry-run", action="store_true",
                    help="count requests, sizes and cost; write nothing")
    for command in ("submit", "status", "collect", "watch", "split"):
        sp = sub.add_parser(command)
        sp.add_argument("--campaign", required=True)
        if command == "split":
            sp.add_argument("--max-requests", type=int, required=True,
                            help="requests per file after splitting the unsubmitted ones")
        if command == "submit":
            sp.add_argument("--max-batches", type=int, default=0,
                            help="submit at most this many files now (0 = all)")
            sp.add_argument("--retry-failed", action="store_true",
                            help="resubmit files whose batch failed, expired or was cancelled")
        if command == "watch":
            sp.add_argument("--interval", type=int, default=600, help="seconds between checks")
    args = p.parse_args()
    {"prepare": prepare, "submit": submit, "status": status, "collect": collect,
     "watch": watch, "split": split}[args.command](args)


if __name__ == "__main__":
    main()
