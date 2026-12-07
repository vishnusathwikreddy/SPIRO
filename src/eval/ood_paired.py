"""Paired base-vs-RL analysis of the OOD suite (CountBench / SAT / MTVQA), exact McNemar.

Items paired by qid, exact two-sided McNemar on discordant pairs, SAT lenient + strict,
per-qtype and per-language slices, and the abstention markers (CountBench no_number_rate, SAT no_match_rate).

  python src/eval/ood_paired.py --dir <store>/ood/<run> --base base --rl spiro_s42 \
      --json <store>/ood/<run>/ood_paired.json
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

# CPU only: hide the GPUs before run_probe_ood (and torch) is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ood"))


def mcnemar(base, rl):
    b = int(sum(x and not y for x, y in zip(base, rl)))      # base right, RL wrong
    c = int(sum(y and not x for x, y in zip(base, rl)))      # RL right, base wrong
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b, c, p


def paired(base_rows, rl_rows, key):
    base = [bool(r[key]) for r in base_rows]
    rl = [bool(r[key]) for r in rl_rows]
    n = len(base)
    b, c, p = mcnemar(base, rl)
    ba, ra = sum(base) / n, sum(rl) / n
    return {"n": n, "base": ba, "rl": ra, "delta": ra - ba,
            "b_base_only": b, "c_rl_only": c, "mcnemar_p": p}


def load(path):
    rows = [json.loads(line) for line in open(path)]
    by = {}
    for r in rows:
        if r["qid"] in by:
            raise SystemExit(f"duplicate qid {r['qid']} in {path}")
        by[r["qid"]] = r
    return by


def align(d, base_tag, rl_tag, bench, check_fields):
    b = load(d / f"{base_tag}_{bench}.jsonl")
    r = load(d / f"{rl_tag}_{bench}.jsonl")
    if set(b) != set(r):
        raise SystemExit(f"{bench}: item sets differ: {len(set(b) - set(r))} base-only, "
                         f"{len(set(r) - set(b))} rl-only")
    for q in b:
        for f in check_fields:
            if b[q][f] != r[q][f]:
                raise SystemExit(f"{bench}: field {f} differs for qid {q}")
    qids = sorted(b)
    return [b[q] for q in qids], [r[q] for q in qids]


def words(rows):
    return sum(len(str(r["answer"]).split()) for r in rows) / len(rows)


def close(a, b, what):
    if abs(a - b) > 1e-12:
        raise SystemExit(f"recomputed {what} {a} != summary {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", default="base")
    ap.add_argument("--rl", required=True, help="the RL arm's --tag-prefix in run_probe_ood.py")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    summ = lambda tag, bench: json.load(open(d / f"{tag}_{bench}.summary.json"))
    out = {"dir": str(d), "base_tag": a.base, "rl_tag": a.rl,
           "test": "exact two-sided McNemar (binomial on discordant pairs)",
           "b": "base right, RL wrong", "c": "RL right, base wrong"}

    # ---------------------------------------------------------------- CountBench
    B, R = align(d, a.base, a.rl, "countbench", ("gold", "question"))
    cb = {"items_identical": True, "exact": paired(B, R, "correct"),
          "lenient": paired(B, R, "lenient")}
    nn = lambda rows: sum(r["pred"] is None for r in rows) / len(rows)
    cb["no_number_rate"] = {"base": nn(B), "rl": nn(R),
                            "definition": "share of answers from which no count could be parsed "
                                          "(pred is None), eval_countbench._agg"}
    cb["no_number_both"] = {"base_count": sum(r["pred"] is None for r in B),
                            "rl_count": sum(r["pred"] is None for r in R)}
    cb["mean_answer_words"] = {"base": words(B), "rl": words(R)}
    for tag, rows, arm in ((a.base, B, "base"), (a.rl, R, "rl")):
        s = summ(tag, "countbench")["overall"]
        close(cb["exact"][arm], s["accuracy"], f"countbench {arm} accuracy")
        close(cb["no_number_rate"][arm], s["no_number_rate"], f"countbench {arm} no_number_rate")
    out["countbench"] = cb

    # ---------------------------------------------------------------- SAT
    B, R = align(d, a.base, a.rl, "sat", ("gold", "problem", "qtype", "options"))
    import eval_sat as sat
    from run_probe_ood import _strict_pick

    def strict(rows):
        for r in rows:
            if not r["options"]:
                r["strict_correct"], r["ambiguous"] = r["correct"], False
                continue
            sel, amb = _strict_pick(r["answer"], r["options"], sat)
            r["strict_correct"] = sel is not None and sat._canon(sel) == sat._canon(r["gold"])
            r["ambiguous"] = amb
    strict(B), strict(R)
    nm = lambda rows: sum(r["selected"] is None for r in rows) / len(rows)
    mh = lambda rows: sum(r["ambiguous"] for r in rows) / len(rows)
    st = {"items_identical": True, "lenient": paired(B, R, "correct"),
          "strict": paired(B, R, "strict_correct"),
          "no_match_rate": {"base": nm(B), "rl": nm(R),
                            "definition": "share of answers matching none of the stated options "
                                          "(selected is None), eval_sat._acc"},
          "multi_hit_rate": {"base": mh(B), "rl": mh(R)},
          "mean_answer_words": {"base": words(B), "rl": words(R)},
          "by_qtype": {}}
    qt = defaultdict(list)
    for i, r in enumerate(B):
        qt[r["qtype"]].append(i)
    for k in sorted(qt):
        bb, rr = [B[i] for i in qt[k]], [R[i] for i in qt[k]]
        st["by_qtype"][k] = {"lenient": paired(bb, rr, "correct"),
                             "strict": paired(bb, rr, "strict_correct"),
                             "no_match_rate": {"base": nm(bb), "rl": nm(rr)}}
    # how the losing arm lost each discordant item: another option, or no option at all
    for name, win, lose in (("b_base_only", B, R), ("c_rl_only", R, B)):
        L = [l for w, l in zip(win, lose) if w["correct"] and not l["correct"]]
        st.setdefault("discordant_loser", {})[name] = {
            "n": len(L), "picked_other_option": sum(x["selected"] is not None for x in L),
            "no_match": sum(x["selected"] is None for x in L),
            "strict_ambiguous": sum(x["ambiguous"] for x in L)}
    st["no_match_transitions"] = {
        "both": sum(b["selected"] is None and r["selected"] is None for b, r in zip(B, R)),
        "base_only": sum(b["selected"] is None and r["selected"] is not None for b, r in zip(B, R)),
        "rl_only": sum(r["selected"] is None and b["selected"] is not None for b, r in zip(B, R))}
    for tag, arm in ((a.base, "base"), (a.rl, "rl")):
        s = summ(tag, "sat")
        close(st["lenient"][arm], s["overall"]["accuracy"], f"sat {arm} accuracy")
        close(st["no_match_rate"][arm], s["overall"]["no_match_rate"], f"sat {arm} no_match_rate")
        close(st["strict"][arm], s["strict"]["overall"]["strict_accuracy"], f"sat {arm} strict")
        close(st["multi_hit_rate"][arm], s["strict"]["overall"]["multi_hit_rate"], f"sat {arm} multi-hit")
    out["sat"] = st

    # ---------------------------------------------------------------- MTVQA
    B, R = align(d, a.base, a.rl, "mtvqa", ("gold", "question", "lang"))
    mt = {"items_identical": True, "micro": paired(B, R, "correct"),
          "mean_answer_words": {"base": words(B), "rl": words(R)}, "by_lang": {}}
    lg = defaultdict(list)
    for i, r in enumerate(B):
        lg[r["lang"]].append(i)
    for k in sorted(lg):
        mt["by_lang"][k] = paired([B[i] for i in lg[k]], [R[i] for i in lg[k]], "correct")
    L = mt["by_lang"].values()
    mt["macro"] = {"base": sum(x["base"] for x in L) / len(L), "rl": sum(x["rl"] for x in L) / len(L),
                   "n_langs": len(L)}
    mt["macro"]["delta"] = mt["macro"]["rl"] - mt["macro"]["base"]
    big = max(mt["by_lang"].items(), key=lambda kv: abs(kv[1]["delta"]))
    mt["largest_move"] = {"lang": big[0], **big[1]}
    mt["langs_p_ge_0_5"] = sum(x["mcnemar_p"] >= 0.5 for x in L)
    mt["langs_p_eq_1"] = sum(x["mcnemar_p"] == 1.0 for x in L)
    mt["langs_p_lt_0_05"] = sorted(k for k, x in mt["by_lang"].items() if x["mcnemar_p"] < 0.05)
    for tag, arm in ((a.base, "base"), (a.rl, "rl")):
        s = summ(tag, "mtvqa")["overall"]
        close(mt["micro"][arm], s["accuracy"], f"mtvqa {arm} accuracy")
        close(mt["macro"][arm], s["macro_lang_acc"], f"mtvqa {arm} macro")
    out["mtvqa"] = mt

    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=2)

    # ---------------------------------------------------------------- print
    row = lambda name, x: print(f"| {name} | {x['n']} | {x['base']:.4f} | {x['rl']:.4f} | "
                                f"{x['delta']:+.4f} | {x['b_base_only']} | {x['c_rl_only']} | "
                                f"{x['mcnemar_p']:.3f} |")
    print("| benchmark | n | BASE | RL | delta | b>c | c>b | McNemar p |")
    row("CountBench", cb["exact"]); row("SAT (lenient)", st["lenient"])
    row("SAT (strict)", st["strict"]); row("MTVQA", mt["micro"])
    print("\nCountBench lenient:", {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in cb["lenient"].items()})
    print("SAT by qtype:")
    for k, v in st["by_qtype"].items():
        for m in ("lenient", "strict"):
            x = v[m]
            print(f"  {k:10s} {m:7s} {x['base']:.4f}->{x['rl']:.4f} ({x['delta']:+.4f}) "
                  f"{x['b_base_only']} vs {x['c_rl_only']} p={x['mcnemar_p']:.3f}")
        print(f"  {k:10s} no_match {v['no_match_rate']['base']:.4f}->{v['no_match_rate']['rl']:.4f}")
    print("MTVQA by lang:")
    for k, x in mt["by_lang"].items():
        print(f"  {k} n={x['n']} {x['base']:.4f}->{x['rl']:.4f} ({x['delta']:+.4f}) "
              f"{x['b_base_only']} vs {x['c_rl_only']} p={x['mcnemar_p']:.3f}")
    print(f"MTVQA macro {mt['macro']['base']:.4f}->{mt['macro']['rl']:.4f}; "
          f"p>=0.5 in {mt['langs_p_ge_0_5']}/{mt['macro']['n_langs']}, p=1 in {mt['langs_p_eq_1']}; "
          f"largest {mt['largest_move']['lang']} {mt['largest_move']['delta']:+.4f} "
          f"(p={mt['largest_move']['mcnemar_p']:.3f}); p<0.05: {mt['langs_p_lt_0_05']}")
    print(f"no_number_rate {cb['no_number_rate']['base']:.4f} -> {cb['no_number_rate']['rl']:.4f}   "
          f"no_match_rate {st['no_match_rate']['base']:.4f} -> {st['no_match_rate']['rl']:.4f}   "
          f"multi-hit {st['multi_hit_rate']['base']:.4f} -> {st['multi_hit_rate']['rl']:.4f}")
    print("SAT discordant losers:", st["discordant_loser"], "no-match transitions:",
          st["no_match_transitions"])
    print("answer words cb/sat/mtvqa:",
          *(f"{x['mean_answer_words']['base']:.1f}->{x['mean_answer_words']['rl']:.1f}" for x in (cb, st, mt)))


if __name__ == "__main__":
    main()
