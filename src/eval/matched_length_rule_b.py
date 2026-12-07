"""Matched-length change in judged errors of a method against the base model (tab:main, Rule B).

On each test image, the longer of the two greedy captions (method's, base model's) is cut to the
token count of the shorter, so both are scored on the same number of tokens. Errors come from the
single judgement of each FULL caption (no new judge calls): a finding counts if its quote starts in
the kept text (the "start rule"; within 1-2 pp of re-judging the cut caption). A quote that cannot
be found in the caption is kept. Errors are summed over the images that have a parsed judgement for
both captions, and the change is reported as 100 * (method / base - 1) for
    All (every finding), Object (type == "object"), Attr.+rel.+count (every other type).

Store layout (captions in <method>/post_greedy/, judgements in <method>/judged/<tag>/):
    python src/eval/matched_length_rule_b.py --run <run> --method eval/s42

Explicit directories (one JSON per image, named <image_id>.json, in the repo's rollout/judge format):
    python src/eval/matched_length_rule_b.py --base-caps B/ --base-judged BJ/ --method-caps M/ --method-judged MJ/

Caption files need "token_char_spans" (written by the repo's rollout code). For captions generated
elsewhere that only have "text", pass --tokenizer <the model's HF id> to compute the spans.
"""
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORE = os.environ.get("PROBE_STORE", os.path.join(ROOT, "store"))
JUDGE_TAG = "gpt-5.1-high-f44096cee394"   # standard prompt (src/extract/judge_v3.txt), used for tab:main


def load_caps(d, tokenizer=None):
    out = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        if f.endswith("meta.json"):
            continue
        r = json.load(open(f))["rollouts"][0]
        if "token_char_spans" not in r:
            if tokenizer is None:
                raise SystemExit(f"{f} has no token_char_spans; pass --tokenizer <model id>")
            enc = tokenizer(r["text"], return_offsets_mapping=True, add_special_tokens=False)
            r["token_char_spans"] = [list(s) for s in enc["offset_mapping"]]
            r["n_tokens"] = len(r["token_char_spans"])
        out[int(os.path.basename(f)[:-5])] = r
    return out


def load_judged(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*.json")):
        try:
            out[int(os.path.basename(f)[:-5])] = json.loads(json.load(open(f))["rollouts"][0]["raw"])["hallucinations"]
        except Exception:
            pass                                   # unreadable reply: image is left out for this pair
    return out


def cut_chars(r, n):
    """Character end of the caption's first n tokens."""
    sp = r["token_char_spans"]
    return len(r["text"]) if n >= len(sp) else sp[n - 1][1]


def counts(findings, text, keep_chars):
    """(object, other) findings whose quote starts before keep_chars."""
    obj = other = 0
    low = text.lower()
    for h in findings:
        q = h.get("quote", "").lower().strip()
        k = low.find(q) if q else -1
        if k < 0 and q:
            k = low.find(q[:30])
        if k >= keep_chars:
            continue
        if h.get("type") == "object":
            obj += 1
        else:
            other += 1
    return obj, other


def matched_change(base, base_j, meth, meth_j):
    ids = sorted(i for i in meth if i in meth_j and i in base and i in base_j)
    mo = ma = bo = ba = 0
    tok_m = tok_b = tok_cut = 0
    for i in ids:
        n = min(meth[i]["n_tokens"], base[i]["n_tokens"])
        o, a = counts(meth_j[i], meth[i]["text"], cut_chars(meth[i], n)); mo += o; ma += a
        o, a = counts(base_j[i], base[i]["text"], cut_chars(base[i], n)); bo += o; ba += a
        tok_m += meth[i]["n_tokens"]; tok_b += base[i]["n_tokens"]; tok_cut += n
    rel = lambda m, b: 100 * (m / b - 1) if b else float("nan")
    return {"n_images": len(ids),
            "method_images": len(meth), "base_images": len(base),
            "mean_tokens_method": tok_m / max(len(ids), 1), "mean_tokens_base": tok_b / max(len(ids), 1),
            "mean_tokens_matched": tok_cut / max(len(ids), 1),
            "errors_per_cap_matched": {"method": (mo + ma) / max(len(ids), 1), "base": (bo + ba) / max(len(ids), 1)},
            "change_pct": {"all": rel(mo + ma, bo + ba), "object": rel(mo, bo), "attr_rel_count": rel(ma, ba)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run name under $PROBE_STORE/runs")
    ap.add_argument("--method", help="method dir relative to the run, e.g. eval/s42")
    ap.add_argument("--judge-tag", default=JUDGE_TAG)
    ap.add_argument("--base-caps"); ap.add_argument("--base-judged")
    ap.add_argument("--method-caps"); ap.add_argument("--method-judged")
    ap.add_argument("--tokenizer", help="HF model id, only for caption files without token_char_spans")
    ap.add_argument("--json", help="also write the result here")
    a = ap.parse_args()

    if a.run:
        rd = os.path.join(STORE, "runs", a.run)
        a.base_caps = a.base_caps or os.path.join(rd, "rollouts", "rl_test_base")
        a.base_judged = a.base_judged or os.path.join(rd, "judged", "rl_test_base", a.judge_tag)
        if a.method:
            a.method_caps = a.method_caps or os.path.join(rd, a.method, "post_greedy")
            a.method_judged = a.method_judged or os.path.join(rd, a.method, "judged", a.judge_tag)
    for k in ("base_caps", "base_judged", "method_caps", "method_judged"):
        p = getattr(a, k)
        if not p or not os.path.isdir(p):
            raise SystemExit(f"--{k.replace('_', '-')} missing or not a directory: {p}")

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    res = matched_change(load_caps(a.base_caps, tok), load_judged(a.base_judged),
                         load_caps(a.method_caps, tok), load_judged(a.method_judged))
    c = res["change_pct"]
    print(f"images: {res['n_images']} paired (method captions {res['method_images']}, base captions {res['base_images']})")
    print(f"mean tokens: method {res['mean_tokens_method']:.1f}, base {res['mean_tokens_base']:.1f}, "
          f"matched {res['mean_tokens_matched']:.1f}")
    print(f"judged errors/caption at matched length: method {res['errors_per_cap_matched']['method']:.3f}, "
          f"base {res['errors_per_cap_matched']['base']:.3f}")
    print(f"matched-length change (%): All {c['all']:+.0f}   Object {c['object']:+.0f}   "
          f"Attr.+rel.+count {c['attr_rel_count']:+.0f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
