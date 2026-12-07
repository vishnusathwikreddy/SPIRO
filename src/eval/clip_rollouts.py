"""Cut every caption of a rollouts dir to its first N tokens, for judging at the GRPO budget.

GRPO only ever sees the first max_completion_length tokens, but probe splits are sampled to
512, so labels on full captions describe text the policy never writes. This writes
<run>/rollouts/<split>_clip<N>/ with each caption cut at a token boundary (token_ids, spans
and text kept consistent), which judge_batch.py judges as split "<split>_clip<N>".

--reuse-judged copies the existing judgement of every caption the cut leaves unchanged (at
most N tokens already), so only the cut ones are sent to the judge again.

    python src/eval/clip_rollouts.py --src store/runs/r/rollouts/probe_test \\
        --out store/runs/r/rollouts/probe_test_clip200 --max-tokens 200 \\
        --reuse-judged store/runs/r/judged/probe_test/<tag> \\
        --judged-out store/runs/r/judged/probe_test_clip200/<tag>
"""
import argparse
import glob
import json
import os


def clip_rollout(r, max_tokens):
    n = min(r["n_tokens"], max_tokens)
    if n == r["n_tokens"]:
        return dict(r), False
    end = r["token_char_spans"][n - 1][1] if n else 0
    return dict(r, n_tokens=n, finished=False, token_ids=r["token_ids"][:n],
                token_char_spans=r["token_char_spans"][:n], text=r["text"][:end],
                clipped_from=r["n_tokens"]), True


def write_json(path, doc):
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f)
    os.replace(path + ".tmp", path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--reuse-judged", help="judged dir of --src")
    p.add_argument("--judged-out", help="judged dir of --out; gets the reused judgements")
    a = p.parse_args()
    if bool(a.reuse_judged) != bool(a.judged_out):
        p.error("--reuse-judged and --judged-out go together")
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.src, "meta.json")))
    write_json(os.path.join(a.out, "meta.json"),
               dict(meta, clip_tokens=a.max_tokens, clipped_from_dir=os.path.abspath(a.src)))
    if a.judged_out:
        os.makedirs(a.judged_out, exist_ok=True)
    n_caps = n_cut = n_reused = 0
    for path in sorted(glob.glob(os.path.join(a.src, "*.json"))):
        name = os.path.basename(path)
        if name == "meta.json":
            continue
        doc = json.load(open(path))
        rows, unchanged = [], []
        for r in doc["rollouts"]:
            clipped, cut = clip_rollout(r, a.max_tokens)
            rows.append(clipped)
            n_caps += 1
            n_cut += cut
            if not cut:
                unchanged.append(r["rollout"])
        write_json(os.path.join(a.out, name),
                   dict(doc, rollouts=rows, n_tokens=sum(r["n_tokens"] for r in rows)))
        if a.judged_out and unchanged:
            try:
                judged = json.load(open(os.path.join(a.reuse_judged, name)))
            except (OSError, ValueError):
                continue
            keep = [r for r in judged["rollouts"] if r["rollout"] in unchanged]
            if keep:
                write_json(os.path.join(a.judged_out, name), dict(judged, rollouts=keep))
                n_reused += len(keep)
    print(f"{n_caps} captions, {n_cut} cut to {a.max_tokens} tokens -> {a.out}"
          + (f"; {n_reused} unchanged judgements reused -> {a.judged_out}" if a.judged_out else ""))


if __name__ == "__main__":
    main()
