"""Turn raw judge replies into rollout and five-token labels.

src/extract/judge_openai.py stores the judge's reply text, and rollout_acts.py stores no
labels at all. This is where a rollout acquires a normalized label.

Two things come out of it, per rollout:

  judge_spans   char spans the judge quoted, located in the caption by exact string match.
                These are the POSITIVES: token labels, and the count that becomes the reward.
  five_token_groups
                non-overlapping groups of --group-size generated tokens (default 5). Each
                group uses its LAST token's hidden state as its representation. Its label is
                1 when any of its token spans overlaps a judge span, otherwise 0. A final
                partial group is omitted because it has no representation token.
                group_size is written to every output file: the probe and the RL reward
                MUST use the same value or they will read the wrong hidden states.

Everything that could quietly poison the labels is MEASURED and printed rather than assumed:

  parse rate    replies that were not JSON we can read. Those rollouts are DROPPED, never
                labelled clean -- "the judge said nothing parseable" is not evidence of no
                hallucination, and treating it as such injects exactly the false-negative
                noise this stage exists to remove.
  alignment     findings whose quote appears verbatim in the caption. An unlocatable quote
                cannot carry a token label, so it is counted but not spanned.
Output (--outdir): <image_id>.json per image + judge_labels.txt + judge_labels.json.

    python src/train/judge_labels.py --rundir <store>/runs/<run>/rollouts/probe_train \\
        --judgedir <store>/runs/<run>/judged/probe_train/<judge tag> \\
        --outdir <store>/runs/<run>/labels/probe_train
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np

from rollout_data import Rollouts, rollout_fingerprint

TYPES = ["object", "attribute", "count", "relation"]
CONF = ["high", "medium", "low"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rundir", required=True)
    p.add_argument("--judgedir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--types", default="object,attribute,count,relation",
                   help="finding types that count as a hallucination")
    p.add_argument("--min-confidence", default="low", choices=CONF,
                   help="drop findings below this confidence")
    p.add_argument("--group-size", type=int, default=5,
                   help="generated tokens per labelled unit; the LAST token of each group "
                        "is its representation. Must match the probe and the RL reward.")
    return p.parse_args()


def parse(raw):
    """Raw reply -> list of findings, or None if it is not readable JSON."""
    i, j = raw.find("{"), raw.rfind("}")
    if i < 0 or j < i:
        return None
    try:
        d = json.loads(raw[i:j + 1])
    except json.JSONDecodeError:
        return None
    h = d.get("hallucinations") if isinstance(d, dict) else None
    return h if isinstance(h, list) else None


def locate(text, quote):
    """Char span of an exact quote, or (-1, -1) if the judge did not copy it verbatim."""
    i = text.find(quote)
    return (i, i + len(quote)) if i >= 0 else (-1, -1)


def overlaps(a, b, spans):
    return any(a < e and s < b for s, e in spans)


def make_token_groups(token_char_spans, hallucination_spans, group_size):
    """Label each complete group of `group_size` tokens using its LAST representation.

    Indices are zero-based and token_end is exclusive. With group_size=5 the first group
    covers tokens 0, 1, 2, 3, 4 and uses activation 4. A trailing partial group is omitted
    because it has no representation token.
    """
    groups = []
    for token_start in range(0, len(token_char_spans) - (group_size - 1), group_size):
        token_end = token_start + group_size
        group_spans = token_char_spans[token_start:token_end]
        hallucinated = any(overlaps(a, b, hallucination_spans) for a, b in group_spans)
        groups.append({"token_start": token_start,
                       "token_end": token_end,
                       "representation_token": token_end - 1,
                       "label": int(hallucinated)})
    return groups


def main():
    args = parse_args()
    if args.group_size < 1:
        raise SystemExit("--group-size must be >= 1")
    if not os.path.isdir(args.rundir):
        raise SystemExit(f"rollout directory does not exist: {args.rundir}")
    if not os.path.isdir(args.judgedir):
        raise SystemExit(f"judge directory does not exist: {args.judgedir}")
    judge_files = sorted(glob.glob(os.path.join(args.judgedir, "*.json")))
    judge_files = [jf for jf in judge_files if os.path.basename(jf) != "meta.json"]
    if not judge_files:
        raise SystemExit(f"judge directory contains no per-image JSON files: {args.judgedir}")
    os.makedirs(args.outdir, exist_ok=True)
    keep_types = set(args.types.split(","))
    min_conf = CONF.index(args.min_confidence)

    R = Rollouts(args.rundir)
    rows = {(r["image_id"], r["rollout"]): r for r in R.rows}

    raws, tries = {}, {}
    for jf in judge_files:
        doc = json.load(open(jf))
        for r in doc["rollouts"]:
            raws[(doc["image_id"], r["rollout"])] = r["raw"]
            # default 1: judge runs written before retries existed have no `attempts`
            tries[(doc["image_id"], r["rollout"])] = r.get("attempts", 1)
    n_retried = sum(t > 1 for t in tries.values())

    n_bad = n_find = n_kept = n_align = 0
    n_groups = n_groups_pos = 0
    types, confs = Counter(), Counter()
    per_image, missing = {}, 0
    counts = []

    for key, raw in sorted(raws.items()):
        row = rows.get(key)
        if row is None:                       # judged a rollout that is not in the run
            missing += 1
            continue
        found = parse(raw)
        if found is None:
            n_bad += 1
            continue

        text = row["text"]
        spans, findings = [], []
        for h in found:
            if not isinstance(h, dict):
                continue
            n_find += 1
            t = h.get("type", "object")
            c = h.get("confidence", "high")
            types[t] += 1
            confs[c] += 1
            if t not in keep_types or (c in CONF and CONF.index(c) > min_conf):
                continue
            s, e = locate(text, str(h.get("quote", "")))
            n_kept += 1
            n_align += s >= 0
            findings.append({"quote": h.get("quote"), "type": t, "confidence": c,
                             "reason": h.get("reason"), "start": s, "end": e})
            if s >= 0:
                spans.append([s, e])

        groups = make_token_groups(row["token_char_spans"], spans, args.group_size)
        n_groups += len(groups)
        n_groups_pos += sum(group["label"] for group in groups)
        per_image.setdefault(key[0], []).append(
            {"rollout": key[1], "judge_count": len(findings), "judge_spans": spans,
             "five_token_groups": groups, "findings": findings,
             "rollout_fingerprint": rollout_fingerprint(row)})
        counts.append(len(findings))

    if not counts:
        raise SystemExit(
            "no rollout labels were produced: judge replies were unparseable or did not "
            "match the rollout run")

    for image_id, rr in per_image.items():
        json.dump({"format": "judge_labels_v2", "image_id": image_id,
                   "n_rollouts": len(rr),
                   "group_size": args.group_size,
                   "rollouts": sorted(rr, key=lambda r: r["rollout"])},
                  open(os.path.join(args.outdir, f"{image_id}.json"), "w"))

    grp = {im: [r["judge_count"] for r in rr] for im, rr in per_image.items()}
    fr = np.array([np.mean([c == 0 for c in v]) for v in grp.values()])
    a = np.array(counts)

    lines = [f"judge labels  ({args.judgedir} -> {args.outdir})",
             f"  rollout run   {args.rundir}",
             f"  filter        types={sorted(keep_types)}  min_confidence={args.min_confidence}",
             "",
             "  PARSING",
             f"    replies read          {len(raws)}",
             f"    needed a judge retry  {n_retried:>6}  {n_retried / max(1, len(raws)):>6.1%}"
             "   <- unreadable first time, re-judged on GPU",
             f"    unparseable (dropped) {n_bad:>6}  {n_bad / max(1, len(raws)):>6.1%}"
             "   <- still unreadable after every retry",
             f"    labelled rollouts     {len(a):>6}  over {len(per_image)} images",
             (f"    judged but not in run {missing}" if missing else
              "    every judged rollout matched a rollout in the run"),
             "",
             "  FINDINGS",
             f"    raw findings          {n_find}",
             f"    kept after filter     {n_kept}",
             f"    quote located exactly {n_align:>6}  {n_align / max(1, n_kept):>6.1%}"
             "   <- unlocatable = no token label at all",
             "    types       " + "  ".join(f"{t}:{types[t]}" for t in TYPES),
             "    other types " + (", ".join(f"{t}:{n}" for t, n in types.items()
                                             if t not in TYPES) or "none"),
             "    confidence  " + "  ".join(f"{c}:{confs[c]}" for c in CONF),
             "",
             f"  TOKEN UNITS (group_size={args.group_size})",
             f"    representation       every {args.group_size}th generated token "
             f"(indices {', '.join(str(i) for i in range(args.group_size - 1, 4 * args.group_size, args.group_size))}, ...)",
             f"    complete groups       {n_groups}   {n_groups / max(1, len(a)):.1f} per rollout",
             f"    hallucinated groups   {n_groups_pos}  {n_groups_pos / max(1, n_groups):>6.1%}",
             "",
             "  PER-ROLLOUT",
             f"    findings  mean {a.mean():.3f}   clean {100 * (a == 0).mean():.1f}%",
             "    " + "  ".join(f"{k}:{v}" for k, v in sorted(Counter(a.tolist()).items())[:8]),
             "",
             "  GRPO SIGNAL (share of prompts whose rollouts are not all alike)",
             f"    MIXED    {((fr > 0) & (fr < 1)).mean():>6.1%}   <- the only ones that train",
             f"    all-ok   {(fr == 1).mean():>6.1%}   zero gradient",
             f"    all-bad  {(fr == 0).mean():>6.1%}   zero gradient",
             f"    VERDICT: {'OK (>=30% mixed)' if ((fr > 0) & (fr < 1)).mean() >= 0.30 else 'LOW (<30%) -> loosen or tighten the filter'}"]

    report = "\n".join(lines)
    print(report)
    open(os.path.join(args.outdir, "judge_labels.txt"), "w").write(report + "\n")
    json.dump({"group_size": args.group_size,
               "n_replies": len(raws), "n_retried": n_retried,
               "n_unparseable": n_bad, "n_labelled": int(len(a)),
               "n_findings_raw": n_find, "n_findings_kept": n_kept, "n_aligned": n_align,
               "n_five_token_groups": n_groups,
               "n_five_token_positive": n_groups_pos, "types": dict(types),
               "confidence": dict(confs), "mean_findings": float(a.mean()),
               "mixed": float(((fr > 0) & (fr < 1)).mean())},
              open(os.path.join(args.outdir, "judge_labels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
