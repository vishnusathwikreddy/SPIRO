#!/usr/bin/env bash
# Run the whole probe-as-reward pipeline under one run name.
#
#   ./pipeline.sh myrun                  # plan, confirm, then run every pending stage
#   ./pipeline.sh myrun --plan           # print the plan and stop (costs nothing)
#   ./pipeline.sh myrun -y               # no confirmation prompt (for nohup / batch)
#   ./pipeline.sh myrun --config cfg/qwen2.5-vl-3b.json    # creation only; frozen after
#   ./pipeline.sh myrun --stage twohead  # one stage
#   ./pipeline.sh myrun --redo-from probes               # that stage and everything downstream
#   ./pipeline.sh myrun --captions-only  # rollout text only; activations rebuilt on a later run
#
# src/run.py is the orchestrator and already addresses every artifact by run name. This wrapper
# is the part around it: the interpreter, the store, the judge key, the COCO images, and a log
# and environment snapshot written beside the artifacts so a finished run says how it was made.
#
# Everything lands in $PROBE_STORE/runs/<name>/:
#
#   rollouts/<split>/   captions + hidden states        dedup/<split>/  first-mention labels
#   judged/<split>/     raw judge replies               twohead/        hallucination + claim probes
#   labels/<split>/     five-token group labels         object_head/    object probe
#   probes/             single-head probes              reward/         the SPIRO reward checkpoint
#   grpo/s<seed>/       LoRA adapter per seed           eval/s<seed>/   test captions + report.json
#   run.json            frozen config + stage ledger    logs/           this script's logs
#
# Stages resume: rerunning after an interruption picks up where it stopped. A stage whose
# inputs changed goes STALE and refuses rather than silently rebuilding -- use --redo-from.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------- arguments
RUN=""
CONFIG=""
PLAN_ONLY=0
ASSUME_YES=0
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --plan)       PLAN_ONLY=1; shift ;;
        -y|--yes)     ASSUME_YES=1; shift ;;
        --config)     CONFIG="${2:-}"; shift 2 ;;
        --stage|--redo-from)
                      PASSTHROUGH+=("$1" "${2:-}"); shift 2 ;;
        --captions-only)
                      PASSTHROUGH+=("$1"); shift ;;
        -h|--help)    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)           echo "unknown option: $1" >&2; exit 2 ;;
        *)            if [[ -n "$RUN" ]]; then echo "run name given twice: $RUN and $1" >&2; exit 2; fi
                      RUN="$1"; shift ;;
    esac
done

if [[ -z "$RUN" ]]; then
    echo "usage: ./pipeline.sh RUN_NAME [--config FILE] [--plan] [-y] [--stage NAME]" >&2
    exit 2
fi

# ---------------------------------------------------------------- interpreter
# run.py composes stage commands that call bare `python` and `accelerate`, so the venv has to
# be on PATH -- not merely used to launch this script -- or stages run under the wrong one.
PY="${PROBE_PYTHON:-}"
if [[ -z "$PY" ]]; then
    for candidate in "$ROOT/.venv/bin/python" "$HOME/.venv/bin/python" "$(command -v python3 || true)"; do
        if [[ -x "$candidate" ]]; then PY="$candidate"; break; fi
    done
fi
if [[ -z "$PY" || ! -x "$PY" ]]; then
    echo "no python found; set PROBE_PYTHON=/path/to/venv/bin/python" >&2
    exit 1
fi
export PATH="$(dirname "$PY"):$PATH"

"$PY" - <<'EOF' || { echo "install dependencies first: pip install -r requirements.txt" >&2; exit 1; }
import importlib.util, sys
missing = [m for m in ("torch", "transformers", "trl", "peft", "numpy", "sklearn", "safetensors")
           if importlib.util.find_spec(m) is None]
if missing:
    print("missing packages: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
EOF

# ---------------------------------------------------------------- store
# run.py defaults to <repo>/store, but a full run needs hundreds of GB, so the pipeline asks
# for the location explicitly rather than filling up whatever disk the clone is on.
if [[ -z "${PROBE_STORE:-}" ]]; then
    echo "PROBE_STORE is not set. It is where every artifact goes and it needs hundreds of GB"
    echo "(activation caches dominate). Point it at scratch, not \$HOME:"
    echo "    export PROBE_STORE=/your/scratch/probe_store"
    exit 1
fi
mkdir -p "$PROBE_STORE"
RUNDIR="$PROBE_STORE/runs/$RUN"
mkdir -p "$RUNDIR/logs"

FREE_GB=$(df -BG --output=avail "$PROBE_STORE" | tail -1 | tr -dc '0-9')
if (( FREE_GB < 250 )); then
    echo "WARNING: only ${FREE_GB}G free on $PROBE_STORE."
    echo "  A full probe_train+probe_test activation cache ran to ~190G on the original run."
fi

# ---------------------------------------------------------------- judge key
[[ -f "$ROOT/.env" ]] && set -a && . "$ROOT/.env" && set +a
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "WARNING: OPENAI_API_KEY is unset, so every judge:* stage will fail when it is reached."
    echo "  export it, or put it in .env, before the run gets that far."
fi

# ---------------------------------------------------------------- COCO images
for IMAGE_DIR in "$ROOT/new_data/coco_train2014" "$ROOT/new_data/coco_val2014"; do
    if [[ ! -d "$IMAGE_DIR" ]] || [[ -z "$(ls -A "$IMAGE_DIR" 2>/dev/null)" ]]; then
        echo "COCO images are missing from $IMAGE_DIR; fetching the manifest images."
        "$PY" src/prepare/prepare_coco.py
        break
    fi
done

# ---------------------------------------------------------------- provenance
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$RUNDIR/logs/pipeline-$STAMP.log"
{
    echo "run            $RUN"
    echo "started        $(date -Is)"
    echo "host           $(hostname)"
    echo "git commit     $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git dirty      $(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l) file(s)"
    echo "python         $PY ($("$PY" --version 2>&1))"
    echo "PROBE_STORE    $PROBE_STORE (${FREE_GB}G free)"
    echo "CUDA_VISIBLE_DEVICES  ${CUDA_VISIBLE_DEVICES:-<all>}"
    echo
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>/dev/null || echo "no nvidia-smi"
    echo
    # Best-effort package list. A uv-created venv has no pip module, and under set -e a
    # bare `pip freeze` failure aborts the whole run before the plan is even printed.
    if "$PY" -m pip freeze 2>/dev/null; then :
    elif command -v uv >/dev/null 2>&1 && uv pip freeze --python "$PY" 2>/dev/null; then :
    else echo "(package list unavailable: no pip module in $PY, no uv on PATH)"
    fi
} > "$RUNDIR/logs/env-$STAMP.txt"

# ---------------------------------------------------------------- plan
PLAN_ARGS=(--run "$RUN")
[[ -n "$CONFIG" ]] && PLAN_ARGS+=(--config "$CONFIG")
(( ${#PASSTHROUGH[@]} )) && PLAN_ARGS+=("${PASSTHROUGH[@]}")

echo "=== plan ==="
# A plan that exits non-zero is a conflict or a stale stage; run.py already explained it.
set +e
"$PY" src/run.py "${PLAN_ARGS[@]}" 2>&1 | tee "$LOG"
PLAN_STATUS=${PIPESTATUS[0]}
set -e
if (( PLAN_STATUS != 0 )); then
    echo "planning stopped (exit $PLAN_STATUS); nothing was executed." | tee -a "$LOG"
    exit "$PLAN_STATUS"
fi

if grep -q "nothing to do" "$LOG"; then
    echo
    echo "Everything is already done. Artifacts: $RUNDIR"
    exit 0
fi

if (( PLAN_ONLY )); then
    echo
    echo "--plan given; stopping before execution. Log: $LOG"
    exit 0
fi

# ---------------------------------------------------------------- confirm
# The rollout, judge, GRPO and eval stages cost GPU hours and judge API spend, and a typo in a
# run name is the cheapest way to spend both by accident.
if (( ! ASSUME_YES )); then
    if [[ ! -t 0 ]]; then
        echo "not a terminal and -y was not given; refusing to start a paid run." >&2
        exit 1
    fi
    echo
    read -r -p "Execute the stages above? GPU hours and judge API spend. [y/N] " reply
    [[ "$reply" == [yY] || "$reply" == [yY][eE][sS] ]] || { echo "aborted."; exit 1; }
fi

# ---------------------------------------------------------------- execute
echo "=== execute ===" | tee -a "$LOG"
set +e
"$PY" src/run.py "${PLAN_ARGS[@]}" --execute 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e

echo | tee -a "$LOG"
if (( STATUS == 0 )); then
    echo "done. artifacts: $RUNDIR" | tee -a "$LOG"
    for REPORT in "$RUNDIR"/eval/report.json "$RUNDIR"/eval/*/report.json; do
        [[ -f "$REPORT" ]] && echo "report:    $REPORT" | tee -a "$LOG"
    done
    echo "adapters:  $RUNDIR/grpo" | tee -a "$LOG"
else
    echo "stopped at exit $STATUS. Rerun the same command to resume." | tee -a "$LOG"
fi
echo "log:       $LOG" | tee -a "$LOG"
exit "$STATUS"
