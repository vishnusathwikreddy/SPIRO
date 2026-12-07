"""src/extract/judge_batch.py for captions of out-of-COCO images (DOCCI): same judge, prompt and request
bodies as the COCO evaluation; only the caption and judgement directories differ. Every judge_batch.py
subcommand works unchanged on the campaign.

Split specs (<sub> is a directory under <store>/runs/<run>/docci/, e.g. base or s44):
    dc:<run>:<sub>       <sub>/post_greedy       -> <sub>/judged/<tag>
    dctrunc:<run>:<sub>  <sub>/base_trunc_token  -> <sub>/base_trunc_token_judged/<tag>
    dcs:<run>:<sub>      <sub>/samples           -> <sub>/samples_judged/<tag>
    ev:<run>:<sub>       eval/<sub>/post_greedy        -> eval/<sub>/judged/<tag>
    evtrunc:<run>:<sub>  eval/<sub>/base_trunc_token   -> eval/<sub>/base_trunc_token_judged/<tag>
    oi:<run>:<sub>       openimages/<sub>/post_greedy       -> openimages/<sub>/judged/<tag>
    oitrunc:<run>:<sub>  openimages/<sub>/base_trunc_token  -> openimages/<sub>/base_trunc_token_judged/<tag>
    ois:<run>:<sub>      openimages/<sub>/samples           -> openimages/<sub>/samples_judged/<tag>
(oi/oitrunc/ois: Open Images test300 captions and the offline reward check's samples, under <store>/runs/<run>/openimages/;
ev/evtrunc: COCO RL-test captions of a model trained outside run.py, e.g. eval/<name>/s44, laid out as run.py's eval
chains; base_trunc_token: the base captions cut to <sub>'s caption lengths by truncation_null.py; samples: several
sampled captions per image, e.g. for the offline reward check, docci_reward_check.py.)

    python src/ood/docci_judge.py prepare --runs <run> \
        --splits dc:<run>:base dc:<run>:s44 dctrunc:<run>:s44 --name <campaign>
--sys-file judges with another prompt (e.g. src/extract/judge_v3_nohedge.txt); the tag then differs.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "extract")]
import judge_batch as JB  # noqa: E402
import runlib as R  # noqa: E402


def targets(runs, splits, sys_file=None):
    out = {}
    for spec in splits:
        kind, run, sub = spec.split(":")
        judge = dict(JB.run_config(run)["judge"], **({"sys_file": sys_file} if sys_file else {}))
        tag = R.judge_tag(judge)
        d = os.path.join(R.STORE, "runs", run, "docci", sub)
        if kind == "dc":
            src, jd = f"{d}/post_greedy", f"{d}/judged/{tag}"
        elif kind == "dctrunc":
            src, jd = f"{d}/base_trunc_token", f"{d}/base_trunc_token_judged/{tag}"
        elif kind in ("ev", "evtrunc"):
            e = os.path.join(R.STORE, "runs", run, "eval", sub)
            src = f"{e}/post_greedy" if kind == "ev" else f"{e}/base_trunc_token"
            jd = f"{e}/judged/{tag}" if kind == "ev" else f"{e}/base_trunc_token_judged/{tag}"
        elif kind == "dcs":
            src, jd = f"{d}/samples", f"{d}/samples_judged/{tag}"
        elif kind in ("oi", "oitrunc", "ois"):
            o = os.path.join(R.STORE, "runs", run, "openimages", sub)
            leaf = {"oi": "post_greedy", "oitrunc": "base_trunc_token", "ois": "samples"}[kind]
            src, jd = f"{o}/{leaf}", f"{o}/{leaf}_judged/{tag}" if kind != "oi" else f"{o}/judged/{tag}"
        else:
            raise SystemExit(f"unknown split kind {kind!r} in {spec!r}")
        out[f"{run}|{kind}:{sub}"] = {"run": run, "split": f"{kind}:{sub}", "judge": judge,
                                      "system": open(R.manifest_path(judge["sys_file"])).read(),
                                      "source_dir": src, "judged_dir": jd}
    return out


JB.targets = targets

if __name__ == "__main__":
    JB.main()
