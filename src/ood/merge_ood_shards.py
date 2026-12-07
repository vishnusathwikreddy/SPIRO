"""Join the per-shard jsonl files of a sharded run_probe_ood.py run into one file per
benchmark, and write the summary the unsharded run would have written.

    python src/ood/merge_ood_shards.py --rows-dir <store>/ood/<run> \\
        --tag-prefix spiro_s42 --num-shards 4 --benchmarks sat,mtvqa

SAT rows also get the strict per-row score (strict_correct, ambiguous) that
run_probe_ood.rescore_sat_strict only aggregates into the summary.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True)
    ap.add_argument("--tag-prefix", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--benchmarks", default="sat,mtvqa")
    a = ap.parse_args()
    for bench in a.benchmarks.split(","):
        tag = f"{a.tag_prefix}_{bench}"
        rows = []
        for k in range(a.num_shards):
            path = os.path.join(a.rows_dir, f"{tag}.shard{k}of{a.num_shards}.jsonl")
            rows += [json.loads(line) for line in open(path)]
        if len({r["qid"] for r in rows}) != len(rows):
            raise SystemExit(f"{tag}: duplicate qids across shards")
        # the same summary the unsharded eval_<bench>.run writes, so ood_paired.py's checks apply
        summary = {"tag": tag, "merged_from_shards": a.num_shards}
        if bench == "countbench":
            import eval_countbench as cbm
            by = defaultdict(list)
            for r in rows:
                by[r["gold"]].append(r)
            summary.update(overall=cbm._agg(rows), by_gold_count={str(k): cbm._agg(v) for k, v in sorted(by.items())})
        if bench == "sat":
            import eval_sat as sat
            from run_probe_ood import _strict_pick
            for r in rows:
                if r["options"]:
                    selected, r["ambiguous"] = _strict_pick(r["answer"], r["options"], sat)
                    r["strict_correct"] = selected is not None and sat._canon(selected) == sat._canon(r["gold"])
                else:
                    r["strict_correct"], r["ambiguous"] = r["correct"], False
            by = defaultdict(list)
            for r in rows:
                by[r["qtype"]].append(r)
            agg = lambda rs: {"n": len(rs), "strict_accuracy": sum(r["strict_correct"] for r in rs) / len(rs),
                              "multi_hit_rate": sum(r["ambiguous"] for r in rs) / len(rs)}
            summary.update(overall=sat._acc(rows), by_qtype={k: sat._acc(v) for k, v in sorted(by.items())},
                           strict={"overall": agg(rows), "by_qtype": {k: agg(v) for k, v in sorted(by.items())}})
        if bench == "mtvqa":
            import eval_mtvqa as mtm
            by = defaultdict(list)
            for r in rows:
                by[r["lang"]].append(r)
            by_lang = {k: mtm._acc(v) for k, v in sorted(by.items())}
            macro = sum(x["accuracy"] for x in by_lang.values()) / len(by_lang)
            summary.update(overall={**mtm._acc(rows), "macro_lang_acc": macro, "n_langs": len(by_lang)},
                           by_lang=by_lang)
        with open(os.path.join(a.rows_dir, f"{tag}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(summary, open(os.path.join(a.rows_dir, f"{tag}.summary.json"), "w"), indent=2)
        print(f"{tag}: {len(rows)} rows from {a.num_shards} shards; overall " + json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
