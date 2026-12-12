# SPIRO: Probe-Guided Reinforcement Learning for Vision-Language Models

**SPIRO** (Self-Probe Internal Reward Optimisation) trains lightweight probes on a frozen VLM's own
hidden states and uses them as span-level rewards for GRPO fine-tuning. No judge, detector or
annotation is queried during RL, so the policy can be trained on unlabelled images.

[Project page](https://vishnusathwikreddy.github.io/SPIRO/) · [Models (Hugging Face)](https://huggingface.co/collections/sathwikreddy0400/spiro-6b1719fd1aeab07e4ac87126)

The method has two stages:

1. **Offline, once per model.** The base model captions 1,300 COCO images; a vision-language judge
   marks the hallucinated spans. Three probe heads are trained on the frozen hidden states of each
   five-token span (layer ⌊3L/4⌋): a *hallucination* head p_h (the judge's labels), a *claim* head
   p_c (a span introduces a new COCO object) and an *object* head p_o (that object is absent from
   the image, from COCO annotations).
2. **RL.** A frozen copy of the base model with the probes scores every rollout:

   R(y) = Σ_s max(0, p_c(s) − τ) · (θ − p_o(s)) − λ · Σ_s max(0, p_h(s) − τ_r)

   Each rollout is compared only with the other rollouts of its image cut to the same length
   (length-matched GRPO).

## Released models

One LoRA adapter per model and its reward probe (`reward_probe.pt`):

| Model | Hugging Face | Base model licence |
|---|---|---|
| Qwen2.5-VL-3B-Instruct | [`sathwikreddy0400/SPIRO-Qwen2.5-VL-3B`](https://huggingface.co/sathwikreddy0400/SPIRO-Qwen2.5-VL-3B) | Qwen Research |
| Qwen2.5-VL-7B-Instruct | [`sathwikreddy0400/SPIRO-Qwen2.5-VL-7B`](https://huggingface.co/sathwikreddy0400/SPIRO-Qwen2.5-VL-7B) | Apache 2.0 |
| LLaVA-1.5-7B | [`sathwikreddy0400/SPIRO-LLaVA-1.5-7B`](https://huggingface.co/sathwikreddy0400/SPIRO-LLaVA-1.5-7B) | Llama 2 |
| LLaVA-1.5-13B | [`sathwikreddy0400/SPIRO-LLaVA-1.5-13B`](https://huggingface.co/sathwikreddy0400/SPIRO-LLaVA-1.5-13B) | Llama 2 |
| Gemma 4 12B | [`sathwikreddy0400/SPIRO-Gemma-4-12B`](https://huggingface.co/sathwikreddy0400/SPIRO-Gemma-4-12B) | Apache 2.0 |

Caption images with an adapter (greedy; the base model is read from the adapter):

```bash
python caption_with_adapter.py --adapter sathwikreddy0400/SPIRO-Qwen2.5-VL-3B image.jpg
python caption_with_adapter.py --model Qwen/Qwen2.5-VL-3B-Instruct --base-only image.jpg   # for comparison
```

## Setup

Python 3.12, CUDA 12.8. The paper's runs used one to three 48 GB GPUs per model (see below).

```bash
git clone https://github.com/vishnusathwikreddy/SPIRO.git && cd SPIRO
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Gemma 4 12B needs `transformers==5.20.2`; the other four models use 5.5.0. Make a second
environment for Gemma with the same requirements and `pip install transformers==5.20.2`.

The judge (used only to label the probe-training captions and to evaluate, never during RL) is
`gpt-5.1` through the OpenAI API. Put the key in `.env` (`OPENAI_API_KEY=...`) or the environment.

## Data

Shipped in `new_data/`: the image manifests of every split, the COCO 2014 object ground truth
they were drawn from, and the Localized Narratives of the 1,000 test images. Images are not shipped.

| Split | Images | Source | Use |
|---|---|---|---|
| `coco_v2/probe_train` | 1,000 | COCO train2014 | probe training |
| `coco_v2/probe_test` | 300 | COCO val2014 ∩ val2017 | probe evaluation |
| `coco_v2/rl_train` | 3,000 | COCO train2014 | GRPO (300 steps see 1,200) |
| `coco_v2/rl_test` | 1,000 | COCO val2014 ∩ val2017 | evaluation |
| `docci/train3000`, `docci/test300` | 3,000 / 300 | DOCCI train / test | transfer GRPO / test |
| `openimages/train3000`, `openimages/test300` | 3,000 / 300 | Open Images V7 train / test | transfer GRPO / test |

**COCO.** Downloads the images of the four COCO splits into `new_data/coco_{train,val}2014/`
(it re-selects the same images from the shipped ground truth, seed 42):

```bash
python src/prepare/prepare_coco.py
```

**DOCCI and Open Images** (only for the transfer runs). Download the sources listed in each
script's docstring into an empty directory, then:

```bash
python -I src/ood/make_docci_subset.py --download-dir <dir> --n 300 --seed 42 --out-dir new_data/docci --name test300
python -I src/ood/make_docci_subset.py --download-dir <dir> --split train --n 3000 --seed 42 \
    --out-dir new_data/docci --name train3000 --img-dir new_data/docci/train3000_images
python -I src/ood/make_openimages_subset.py --download-dir <dir> --coco-ann <COCO annotations dir> \
    --split test --n 300 --seed 42 --out-dir new_data/openimages --name test300
python -I src/ood/make_openimages_subset.py --download-dir <dir> --coco-ann <COCO annotations dir> \
    --split train --n 3000 --seed 42 --out-dir new_data/openimages --name train3000 \
    --img-dir new_data/openimages/train3000_images
```

The Open Images draw excludes every Flickr photo that is also in COCO 2014.

**CHAIR** (`src/eval/ref_chair.py`, `recall_salience.py`, `human_reference.py`) needs OPERA's
[`chair.py`](https://github.com/shikiw/OPERA/blob/main/chair.py), `instances_val2014.json` and
`captions_val2014.json` from [annotations_trainval2014.zip](http://images.cocodataset.org/annotations/annotations_trainval2014.zip),
and `pip install nltk tqdm` with the NLTK `punkt`, `wordnet` and `averaged_perceptron_tagger` data.

## Training

`src/run.py` runs the whole pipeline for one model under a run name. Each model's paper recipe is
a config in `cfg/`:

```bash
python src/run.py --run qwen3b --config cfg/qwen2.5-vl-3b.json             # create the run, print the plan
python src/run.py --run qwen3b --execute                                    # run every pending stage
```

or `./pipeline.sh qwen3b --config cfg/qwen2.5-vl-3b.json`, which also checks the environment,
downloads the COCO images if they are missing, logs the environment and asks before spending GPU
hours and judge calls. A config is frozen when the run is created; stages are fingerprinted, so an
interrupted run resumes where it stopped and a stage whose inputs changed refuses to run
(`--redo-from <stage>` rebuilds it and everything downstream).

Stages, in order:

| Stage | Script | Output under `<store>/runs/<run>/` |
|---|---|---|
| `dataset:<split>` | `src/extract/rollout_acts.py` | `rollouts/<split>/`: captions (+ hidden states for the probe splits) |
| `judge:<split>` | `src/extract/judge_openai.py` | `judged/<split>/<judge tag>/` |
| `labels:<split>` | `src/train/judge_labels.py` | `labels/<split>/`: five-token span labels |
| `probes` | `src/train/train_probes.py` | `probes/`: single-head probes (diagnostic) |
| `dedup:<split>` | `src/train/dedup_claim_labels.py` | `dedup/<split>/`: first-mention claim labels |
| `twohead` | `src/train/train_twohead_probe.py` | `twohead/`: p_h and p_c |
| `reward:object` | `src/train/train_object_head.py` | `object_head/`: p_o |
| `reward` | `src/train/reshape_twohead.py` | `reward/spiro_reward.pt`: the SPIRO reward (τ, θ, λ, τ_r) |
| `grpo:s<seed>` | `src/rl/train_grpo.py` | `grpo/s<seed>/`: the LoRA adapter |
| `eval:rollout\|judge\|compare:s<seed>` | `rollout_acts.py`, `judge_openai.py`, `src/eval/compare_greedy_arms.py` | `eval/s<seed>/`: greedy test captions, judgements, `report.json` |

`<store>` is `./store` unless `PROBE_STORE` is set; a full run needs a few hundred GB (the probe
splits' hidden states). The judge stages can instead go through the cheaper OpenAI Batch API with
`src/extract/judge_batch.py` (same requests; see its docstring).

Per-model settings (all: 300 GRPO steps, lr 2e-5, 8 rollouts per image, 200-token completions,
length-matched, seeds 42, 43, 44):

| Config | Layer | τ | θ | λ | τ_r | GPUs | GRPO time per seed |
|---|---|---|---|---|---|---|---|
| `cfg/qwen2.5-vl-3b.json` | 27 | 0.35 | 0.30 | 0.1 | 0.35 | 1 (reward on the same GPU) | ~2.3 h |
| `cfg/qwen2.5-vl-7b.json` | 21 | 0.35 | 0.30 | 0.1 | 0.35 | 1 (reward on the same GPU) | ~3.3 h |
| `cfg/llava-1.5-7b.json` | 24 | 0.10 | 0.50 | 0.1 | 0.35 | 1 (reward on the same GPU) | ~3.0 h |
| `cfg/llava-1.5-13b.json` | 30 | 0.10 | 0.45 | 0.1 | 0.35 | 3 (two policy ranks + reward) | ~3.3 h |
| `cfg/gemma-4-12b.json` | 36 | 0.20 | 0.40 | 0.1 | 0.25 | 2 (policy + reward) | ~3.6 h |

Times are on 48 GB RTX 6000 Ada GPUs. `PROBE_ROLLOUT_GPUS=0,1,...` spreads the caption stages
over more GPUs.

### Transfer: RL on DOCCI and Open Images

`cfg/transfer/<model>.json` is the model's config plus a `transfer` block: seed-44 GRPO on 3,000
DOCCI or Open Images training images with the same COCO-trained reward and the same command (only
the image list changes), evaluated on the COCO test split (standard judge) and on 300 test images
of the dataset (hedge-strict judge, `src/extract/judge_v3_nohedge.txt`). The COCO-trained adapters
of all three seeds are also evaluated on the DOCCI test images. Transfer entries may be added to an
existing run, so a finished COCO run gains only the new stages:

```bash
python src/run.py --run qwen3b --config cfg/transfer/qwen2.5-vl-3b.json --execute
```

Outputs: `grpo/<dataset>/s44/`, `eval/<dataset>/s44/` (COCO test),
`eval/<dataset>/s44/<dataset>_test/` and `eval/s<seed>/<dataset>_test/` (the dataset's test images),
`rollouts/<dataset>_test_base/` (base model).

## Other tasks (CountBench, SAT, MTVQA)

```bash
CUDA_VISIBLE_DEVICES=0 python src/ood/run_probe_ood.py --backend qwen \
    --adapter <store>/runs/<run>/grpo/s42 --tag-prefix spiro_s42 --out-dir <store>/ood/<run>
CUDA_VISIBLE_DEVICES=1 python src/ood/run_probe_ood.py --backend qwen \
    --base --tag-prefix base --out-dir <store>/ood/<run>
python src/eval/ood_paired.py --dir <store>/ood/<run> --base base --rl spiro_s42
```

`--backend` is `qwen`, `qwen7b`, `llava`, `llava13b` or `gemma4_12b`. The runner checks that the
adapter's base model matches the backend, that the LoRA weights actually loaded (non-zero `lora_B`
against the checkpoint file), and re-scores SAT strictly (an answer that matches several options
earns nothing). `--num-shards`/`--shard` split a benchmark across processes;
`src/ood/merge_ood_shards.py` joins them. `src/ood/judge_ood_gemma.py` grades the answers with a
text-only Gemma 4 12B judge (Gemma environment). The datasets load from the Hugging Face Hub
(`vikhyatk/CountBenchQA`, `hunarbatra/SAT-Spatial-VQA-3k`, `ByteDance/MTVQA`).

## Paper ↔ code

| Paper | Code |
|---|---|
| hallucination probe p_h | the two-head checkpoint's hallucination head (`twohead` stage) |
| claim probe p_c, threshold τ | the two-head checkpoint's claim head, `reward.claim_floor` |
| object probe p_o, θ | `reward:object` stage (`train_object_head.py`), `reward.theta` |
| λ, τ_r | `reward.risk_lambda`, `reward.risk_tau` |
| length-matched GRPO | `grpo.length_control: "prefix"` (`grpo_reward.prefix_matched_rewards`) |
| standard / hedge-strict judge | `src/extract/judge_v3.txt` / `src/extract/judge_v3_nohedge.txt` |

Where each result comes from. Model numbers are means over the three seeds unless the paper says
otherwise; a relative change is the mean of the per-seed changes.

| Result | Source |
|---|---|
| Table 1, full length: judged errors per caption (all, object, attr.+rel.+count), clean captions | `eval/s<seed>/report.json`: `mean_findings_per_caption`, `mean_object_findings_per_caption` (attr.+rel.+count is the difference), `clean_caption_rate` |
| Table 1, matched length (the longer of the two captions cut to the shorter) | `src/eval/matched_length_rule_b.py --run <run> --method eval/s<seed>` |
| Object recall (Table 1), CHAIR table at full length | `src/eval/ref_chair.py` on `rollouts/rl_test_base` and `eval/s<seed>/post_greedy` |
| CHAIR table and appendix, matched length (the base caption cut to the RL caption's length) | `src/eval/truncation_null.py --emit-rollouts eval/s<seed>/base_trunc_token`, then `ref_chair.py` on `base_trunc_token`; wrong objects and precision from `truncation_null.py` |
| Table 2 (RL on DOCCI / Open Images) | `cfg/transfer/*`: `eval/<dataset>/s44/<dataset>_test/report.json` (test) and `eval/<dataset>/s44/report.json`, `ref_chair.py` (COCO) |
| DOCCI figure and appendix tables (COCO-trained on DOCCI) | `eval/s<seed>/docci_test/report.json`; matched length with `matched_length_rule_b.py` on explicit directories |
| Other-task figure | `run_probe_ood.py`, `ood_paired.py` |
| Probe table (AUROC, rank checks) | `twohead/twohead_results.json` (p_h), the `reward:object` stage's printed `test_auroc` (p_o), `src/eval/reward_rank_matched.py` (rank) |
| DOCCI reward check | `src/eval/docci_reward_check.py` |
| Recall by object salience | `src/eval/recall_salience.py` |
| Human descriptions as reference | `src/eval/human_reference.py` (narratives in `new_data/coco_v2/ln_rl_test.jsonl`) |
| Error types | `report.json`: `finding_types` |

`src/eval/show_judge.py` prints a caption with the judge's flagged spans marked.

## Tests

```bash
pytest tests
```

The tests run on CPU in under a minute.

## Citation

```bibtex
@article{reddy2026spiro,
  title   = {Probe-Guided Reinforcement Learning for Vision-Language Models},
  author  = {Reddy, Sathwik and Rastogi, Arihant and K, Hari Aakash and Nguyen, Khai-Nguyen
             and Kumaraguru, Ponnurangam and Agarwal, Chirag},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code is released under the MIT License (`LICENSE`). The adapters on Hugging Face follow their
base models' licences. The datasets keep their own terms: COCO and Localized Narratives (CC BY 4.0),
DOCCI (CC BY 4.0) and Open Images (CC BY 2.0 per image; the author and licence of each image are in
the Open Images manifests).
