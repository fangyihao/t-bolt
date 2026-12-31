#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# T-BOLT unified experiment pipeline: 20 comparison runs + 73 T-BOLT ablation/sweep runs per seed
# Compute and active-parameter ratios are exact expected targets for the
# differentiable projection, not merely one-sided upper bounds.
#
# Runs every training configuration documented in README.md and,
# after each training run, evaluates the resulting final.pt on:
#   1) held-out validation NLL / perplexity
#   2) LAMBADA, HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, MMLU
#
# Usage:
#   bash run_all_experiments.sh  # all 93; automatic 1% document holdout by default
#   EXPERIMENT_SUITE=tbolt bash run_all_experiments.sh  # 73 T-BOLT ablations/sweeps, including 35 teacher runs
#   EXPERIMENT_SUITE=tbolt EXPERIMENT_FILTER='teacher_*' bash run_all_experiments.sh  # teacher subset
#   EXPERIMENT_SUITE=baselines bash run_all_experiments.sh  # 20 grouped comparison configurations
#
# Common overrides:
#   SEEDS="1234 2345 3456" MAX_STEPS=10000 bash run_all_experiments.sh
#   WANDB_MODE=disabled bash run_all_experiments.sh
#   MODEL=HuggingFaceTB/SmolLM2-360M bash run_all_experiments.sh
#   MODEL=Qwen/Qwen3.5-0.8B bash run_all_experiments.sh
#   MAX_STEPS=10000 BASELINE_MAX_STEPS=20000 bash run_all_experiments.sh
#   MODEL_LAYER_PATH=model.layers TRUST_REMOTE_CODE=1 \
#     bash run_all_experiments.sh
#   AUTO_RESUME=0 bash run_all_experiments.sh        # disable checkpoint resume
#   RUN_TRAIN=0 RUN_EVAL=1 bash run_all_experiments.sh   # evaluation only
#   DRY_RUN=1 bash run_all_experiments.sh                # print commands only
# ============================================================================

# ------------------------------- Paths --------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_ARGS=("$@")
PYTHON="${PYTHON:-python}"
TRAIN_PY="${TRAIN_PY:-${SCRIPT_DIR}/depth_cli.py}"
EXPERIMENT_SUITE="${EXPERIMENT_SUITE:-all}"
case "${EXPERIMENT_SUITE}" in
  all) DEFAULT_OUTPUT_NAME=paper_experiments_all; DEFAULT_MODEL=LiquidAI/LFM2.5-350M-Base ;;
  tbolt) DEFAULT_OUTPUT_NAME=paper_experiments_k8; DEFAULT_MODEL=LiquidAI/LFM2.5-350M-Base ;;
  baselines) DEFAULT_OUTPUT_NAME=paper_experiments_baselines; DEFAULT_MODEL=LiquidAI/LFM2.5-350M-Base ;;
  *) echo "ERROR: EXPERIMENT_SUITE must be all, tbolt, or baselines" >&2; exit 1 ;;
esac
EXPERIMENT_MATRIX="${EXPERIMENT_MATRIX:-${SCRIPT_DIR}/comparison_matrix.json}"
BASELINE_METHODS="${BASELINE_METHODS-tbolt dense mor anira ponderlm3 buddy tloopformer xmod}"
COMPARISON_CATEGORIES="${COMPARISON_CATEGORIES:-all}"
RESOURCE_PROFILE_FILE="${RESOURCE_PROFILE_FILE:-}"
RESOURCE_PROFILE_MAX_LENGTH="${RESOURCE_PROFILE_MAX_LENGTH:-256}"
RESOURCE_PROFILE_SAMPLES="${RESOURCE_PROFILE_SAMPLES:-32}"
EXPERIMENT_FILTER="${EXPERIMENT_FILTER:-*}"  # Bash glob over names without _seedN
INITIALIZATION="${INITIALIZATION:-pretrained}"
INITIALIZATION_RECIPE="${INITIALIZATION_RECIPE:-hf}"
INITIALIZATION_STD="${INITIALIZATION_STD:-}"
TARGET_PROTOCOL="${TARGET_PROTOCOL:-next-token}"
SCORING_MODE="${SCORING_MODE:-parallel}"
SKIP_DOWNSTREAM="${SKIP_DOWNSTREAM:-0}"
MODEL="${MODEL:-${DEFAULT_MODEL}}"
MODEL_OUTPUT_NAME="${MODEL##*/}"
MODEL_OUTPUT_NAME="${MODEL_OUTPUT_NAME:-local_model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/${DEFAULT_OUTPUT_NAME}/${MODEL_OUTPUT_NAME}}"
TRAIN_ROOT="${TRAIN_ROOT:-${OUTPUT_ROOT}/train}"
EVAL_ROOT="${EVAL_ROOT:-${OUTPUT_ROOT}/eval}"
mkdir -p "${TRAIN_ROOT}" "${EVAL_ROOT}"

# --------------------------- Global configuration ----------------------------
MODEL_LAYER_PATH="${MODEL_LAYER_PATH:-}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
DATASETS="${DATASETS:-HuggingFaceTB/smollm-corpus::fineweb-edu-dedup::1.0::train::text}"
TRAINING_PLAN="${TRAINING_PLAN:-}"
TRAINING_PLAN_HASH=""
if [[ -n "${TRAINING_PLAN}" ]]; then
  TRAINING_PLAN_HASH="$("${PYTHON}" - "${SCRIPT_DIR}" "${TRAINING_PLAN}" <<'PY_PLAN'
import sys
sys.path.insert(0, sys.argv[1])
from training_plan import load_training_plan
print(load_training_plan(sys.argv[2])['sha256'])
PY_PLAN
)"
fi
# Named sources keep stable metric labels when selected or reordered.
# Explicitly empty disables validation in evaluate/cache (training cadence must be 0).
VALIDATION_DATASETS="${VALIDATION_DATASETS-wikitext=Salesforce/wikitext::wikitext-2-raw-v1::validation::text;fineweb=HuggingFaceFW/fineweb::sample-10BT::train::text}"
TASKS="${TASKS-lambada_openai,hellaswag,piqa,winogrande,arc_easy,arc_challenge,mmlu}"

SEEDS="${SEEDS:-1234}"
SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1024}"
CONDITIONING_TOKENS="${CONDITIONING_TOKENS:-$(( SEQUENCE_LENGTH / 4 > 0 ? SEQUENCE_LENGTH / 4 : 1 ))}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_DEVICES="${NUM_DEVICES:-1}"
EVAL_NUM_DEVICES="${EVAL_NUM_DEVICES:-${NUM_DEVICES}}"
DISTRIBUTED_TIMEOUT_SECONDS="${DISTRIBUTED_TIMEOUT_SECONDS:-1800}"
ZERO_STAGE="${ZERO_STAGE:-0}"
ZERO_OFFLOAD_OPTIMIZER="${ZERO_OFFLOAD_OPTIMIZER:-none}"
ZERO_OFFLOAD_PARAMETERS="${ZERO_OFFLOAD_PARAMETERS:-none}"
ZERO_PIN_MEMORY="${ZERO_PIN_MEMORY:-0}"
ZERO_BUCKET_SIZE="${ZERO_BUCKET_SIZE:-5000000}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"
DDP_BUCKET_CAP_MB="${DDP_BUCKET_CAP_MB:-25}"
if [[ ! "${ZERO_STAGE}" =~ ^[0-3]$ ]]; then
  echo "ERROR: ZERO_STAGE must be 0, 1, 2 or 3" >&2
  exit 1
fi
if [[ "${ACTIVATION_CHECKPOINTING}" != "0" && "${ACTIVATION_CHECKPOINTING}" != "1" ]]; then
  echo "ERROR: ACTIVATION_CHECKPOINTING must be 0 or 1" >&2
  exit 1
fi
if [[ ! "${NUM_DEVICES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_DEVICES must be a positive integer" >&2
  exit 1
fi
if [[ ! "${EVAL_NUM_DEVICES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: EVAL_NUM_DEVICES must be a positive integer" >&2; exit 1
fi
GRAD_ACCUM="${GRAD_ACCUM:-8}"
GRAD_ACCUM_SCHEDULE="${GRAD_ACCUM_SCHEDULE:-constant}"
GRAD_ACCUM_START="${GRAD_ACCUM_START:-1}"
GRAD_ACCUM_WARMUP_UPDATES="${GRAD_ACCUM_WARMUP_UPDATES:-1000}"
case "${GRAD_ACCUM_SCHEDULE}" in
  constant|linear) ;;
  *) echo "ERROR: GRAD_ACCUM_SCHEDULE must be constant or linear" >&2; exit 1 ;;
esac
for accum_name in GRAD_ACCUM GRAD_ACCUM_START GRAD_ACCUM_WARMUP_UPDATES; do
  if [[ ! "${!accum_name}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: ${accum_name} must be a positive integer" >&2; exit 1
  fi
done
if [[ "${GRAD_ACCUM_SCHEDULE}" == "linear" && "${GRAD_ACCUM_START}" -gt "${GRAD_ACCUM}" ]]; then
  echo "ERROR: GRAD_ACCUM_START must not exceed GRAD_ACCUM (the cap)" >&2; exit 1
fi
MAX_STEPS="${MAX_STEPS:-10000}"
BASELINE_MAX_STEPS="${BASELINE_MAX_STEPS:-${MAX_STEPS}}"  # Dense and all literature ports
SAVE_EVERY="${SAVE_EVERY:-10000}"
LOG_EVERY="${LOG_EVERY:-10}"

OPTIMIZER="${OPTIMIZER:-adamc}"
LR_SCHEDULE="${LR_SCHEDULE:-schedulefree_plus}"
LR_SCHEDULE_OPTIONS="${LR_SCHEDULE_OPTIONS-}"
if [[ -z "${LR_SCHEDULE_OPTIONS}" ]]; then LR_SCHEDULE_OPTIONS='{}'; fi
LR_SCHEDULE_GROUPS="${LR_SCHEDULE_GROUPS-}"
if [[ -z "${LR_SCHEDULE_GROUPS}" ]]; then LR_SCHEDULE_GROUPS='{}'; fi
SCHEDULE_COMPONENT_FLAGS="$("${PYTHON}" - "${LR_SCHEDULE}" "${LR_SCHEDULE_GROUPS}" <<'PY_COMPONENTS'
import json, sys
roles = ('backbone_matrix', 'backbone_other', 'router', 'recursive_residual', 'teacher')
choices = ('constant', 'linear', 'wsd', 'schedulefree_plus')
try:
    overrides = json.loads(sys.argv[2])
    if not isinstance(overrides, dict) or set(overrides) - set(roles) - {'backbone'}:
        raise ValueError('expected component keys backbone, backbone_matrix, backbone_other, router, recursive_residual, teacher')
    kinds = []
    for role in roles:
        fallback = 'constant' if role == 'teacher' else sys.argv[1]
        spec = overrides.get(role, overrides.get('backbone', fallback) if role.startswith('backbone_') else fallback)
        if isinstance(spec, dict):
            if set(spec) - {'schedule', 'options'} or not isinstance(spec.get('options', {}), dict):
                raise ValueError('component objects accept schedule and an options object')
            selected = spec.get('schedule', fallback)
        else:
            selected = spec
        if selected not in choices:
            raise ValueError(f'unknown schedule for {role}: {selected}')
        if role == 'teacher' and selected == 'schedulefree_plus':
            raise ValueError('teacher supports constant, linear and wsd')
        kinds.append(selected)
    print(int(bool(overrides)), int('schedulefree_plus' in kinds))
except (ValueError, TypeError) as exc:
    raise SystemExit('ERROR: LR_SCHEDULE_GROUPS: ' + str(exc))
PY_COMPONENTS
)"
read -r HAS_COMPONENT_SCHEDULES HAS_SCHEDULEFREE_COMPONENTS <<< "${SCHEDULE_COMPONENT_FLAGS}"
SCHEDULEFREE_OPTIONS="${SCHEDULEFREE_OPTIONS-}"
if [[ -z "${SCHEDULEFREE_OPTIONS}" ]]; then SCHEDULEFREE_OPTIONS='{}'; fi
ADAM_BETAS_EXPLICIT=0
if [[ -n "${ADAM_BETAS:-}" ]]; then ADAM_BETAS_EXPLICIT=1; fi
ADAM_BETAS="${ADAM_BETAS-}"
if [[ -z "${ADAM_BETAS}" ]]; then
  if [[ "${LR_SCHEDULE}" == "schedulefree_plus" ]]; then ADAM_BETAS='[0.9,0.95]'; else ADAM_BETAS='[0.9,0.999]'; fi
fi
OPTIMIZER_GROUPS="${OPTIMIZER_GROUPS-}"
if [[ -z "${OPTIMIZER_GROUPS}" ]]; then OPTIMIZER_GROUPS='{}'; fi
ADAMC_WEIGHT_DECAY="${ADAMC_WEIGHT_DECAY-}"
ADAM_EPS="${ADAM_EPS:-1e-8}"
if [[ "${OPTIMIZER}" == "schedulefree_plus" ]]; then
  echo "ERROR: use OPTIMIZER=adamw/adamc/muon_adamw/muon_adamc with LR_SCHEDULE=schedulefree_plus" >&2
  exit 1
fi
case "${OPTIMIZER}" in
  auto|adamw|adamc|muon|muon_adamw|muon_adamc) ;;
  *) echo "ERROR: unknown OPTIMIZER ${OPTIMIZER}" >&2; exit 1 ;;
esac
case "${LR_SCHEDULE}" in
  constant|linear|wsd|schedulefree_plus) ;;
  *) echo "ERROR: LR_SCHEDULE must be constant, linear, wsd or schedulefree_plus" >&2; exit 1 ;;
esac
BACKBONE_LR="${BACKBONE_LR:-1e-5}"
ROUTER_LR="${ROUTER_LR:-1e-4}"
REZERO_LR="${REZERO_LR:-5e-4}"
WEIGHT_DECAY_EXPLICIT=0
if [[ -n "${WEIGHT_DECAY:-}" ]]; then WEIGHT_DECAY_EXPLICIT=1; fi
WEIGHT_DECAY="${WEIGHT_DECAY-}"
if [[ -z "${WEIGHT_DECAY}" ]]; then
  if [[ "${LR_SCHEDULE}" == "schedulefree_plus" ]]; then WEIGHT_DECAY=0; else WEIGHT_DECAY=0.1; fi
fi
WEIGHT_DECAY_ARGS=()
if [[ "${HAS_COMPONENT_SCHEDULES}" == "0" || "${WEIGHT_DECAY_EXPLICIT}" == "1" ]]; then
  WEIGHT_DECAY_ARGS=(--weight-decay "${WEIGHT_DECAY}")
fi
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE="${DEVICE:-}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-}"

# Shared fallbacks; every E-H manifest row explicitly pins both budgets.
# Use a fresh OUTPUT_ROOT when changing experiment budgets/settings.
COMPUTE_BUDGET="${COMPUTE_BUDGET:-0.75}"
PARAMETER_BUDGET="${PARAMETER_BUDGET:-0.50}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MOR_TEMPERATURE="${MOR_TEMPERATURE:-1.0}"  # Router input divisor; reference value is 1.
BUDDY_PRIOR_FILE="${BUDDY_PRIOR_FILE:-}"
BUDDY_PRIOR_MODE="${BUDDY_PRIOR_MODE:-taylor}"  # taylor (training-prefix calibration) or explicit none ablation.
BUDDY_PRIOR_SAMPLES="${BUDDY_PRIOR_SAMPLES:-32}"
BUDDY_PRIOR_MAX_LENGTH="${BUDDY_PRIOR_MAX_LENGTH:-256}"
declare -A BUDDY_CALIBRATED=()
TEACHER_ROUTING_WEIGHT="${TEACHER_ROUTING_WEIGHT:-9.843426883308716}"
REPEAT_IMPORTANCE_REWARD="${REPEAT_IMPORTANCE_REWARD:-20.0}"
REPEAT_PENALTY="${REPEAT_PENALTY:-2.0}"
DMU_ETA="${DMU_ETA:-1.0}"
RECURSIVE_RESIDUAL_SCALING="${RECURSIVE_RESIDUAL_SCALING:-learnable_rezero}"
RECURSIVE_RESIDUAL_LEARNABLE_INIT="${RECURSIVE_RESIDUAL_LEARNABLE_INIT:-0.0}"
AUX_WEIGHT="${AUX_WEIGHT:-1.0}"
SURVIVAL_WEIGHT="${SURVIVAL_WEIGHT:-1.0}"
COMPUTE_BUDGET_WEIGHT="${COMPUTE_BUDGET_WEIGHT:-10.0}"
PARAMETER_BUDGET_WEIGHT="${PARAMETER_BUDGET_WEIGHT:-10.0}"
ENTROPY_WEIGHT="${ENTROPY_WEIGHT:-0.01}"
PROJECTION_SAFETY_MARGIN="${PROJECTION_SAFETY_MARGIN:-1e-4}"
TBOLT_BUDGET_SCOPE="${TBOLT_BUDGET_SCOPE:-global}"
case "${TBOLT_BUDGET_SCOPE}" in
  global|layer) ;;
  *) echo "ERROR: TBOLT_BUDGET_SCOPE must be global or layer" >&2; exit 1 ;;
esac

# Evaluation settings.
VALIDATION_SEQUENCE_LENGTH="${VALIDATION_SEQUENCE_LENGTH:-1024}"
VALIDATION_MAX_TOKENS="${VALIDATION_MAX_TOKENS:-100000}"
# Optional held-out checks within training; final checkpoint evaluation keeps
# its separate, larger token cap above. Cadence counts training microsteps.
VALIDATION_EVERY="${VALIDATION_EVERY:-0}"
TRAIN_VALIDATION_MAX_TOKENS="${TRAIN_VALIDATION_MAX_TOKENS:-4096}"
NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
EVAL_PROGRESS_INTERVAL="${EVAL_PROGRESS_INTERVAL:-30}"  # seconds; 0 disables work reports
EVAL_MAX_LENGTH="${EVAL_MAX_LENGTH:-}"
MAX_GEN_TOKS="${MAX_GEN_TOKS:-256}"
EVAL_LIMIT="${EVAL_LIMIT:-}"       # e.g. 20 for smoke tests; empty = full benchmark
HARD_BUDGET_MODE="${HARD_BUDGET_MODE:-checkpoint}"  # checkpoint|enforce|disable

# Logging / auth.
WANDB_PROJECT="${WANDB_PROJECT:-qwen35-token-mor-paper}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_MODE="${WANDB_MODE:-online}"
HF_TOKEN="${HF_TOKEN:-}"
# The Python CLI reads this environment variable; keep credentials out of CMD logs.
# A blank explicit token can become an invalid "Bearer " HTTP header.
if [[ -n "${HF_TOKEN//[[:space:]]/}" ]]; then
  export HF_TOKEN
else
  unset HF_TOKEN
fi

# Pipeline switches.
CACHE_TRAIN_DATASETS="${CACHE_TRAIN_DATASETS:-0}"
CACHE_EVAL_DATASETS="${CACHE_EVAL_DATASETS:-0}"
CACHE_ONLY="${CACHE_ONLY:-0}"
DATASET_CACHE_DIR="${DATASET_CACHE_DIR:-}"
DATASET_DOWNLOAD_WORKERS="${DATASET_DOWNLOAD_WORKERS:-8}"
DATASET_PREFETCH_SHARDS="${DATASET_PREFETCH_SHARDS:-0}"
if [[ ! "${DATASET_DOWNLOAD_WORKERS}" =~ ^[0-9]+$ || ! "${DATASET_DOWNLOAD_WORKERS}" =~ [1-9] ]]; then
  echo "ERROR: DATASET_DOWNLOAD_WORKERS must be a positive integer" >&2
  exit 1
fi
if [[ ! "${DATASET_PREFETCH_SHARDS}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: DATASET_PREFETCH_SHARDS must be a nonnegative integer" >&2
  exit 1
fi
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
AUTO_RESUME="${AUTO_RESUME:-1}"
RESET_OPTIMIZER_ON_RESUME="${RESET_OPTIMIZER_ON_RESUME:-0}"
AUTO_RESTART_ON_PYGIL_ABORT="${AUTO_RESTART_ON_PYGIL_ABORT:-1}"
case "${AUTO_RESTART_ON_PYGIL_ABORT}" in
  0|1) ;;
  *) echo "ERROR: AUTO_RESTART_ON_PYGIL_ABORT must be 0 or 1" >&2; exit 1 ;;
esac

# ------------------------------ Utilities ------------------------------------
log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

run_cmd() {
  printf 'CMD:'
  printf ' %q' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

# Catch only the reported abort after a completed checkpoint save. The capture
# is unique to this invocation, so an old training.log cannot trigger recovery.
run_training_cmd() {
  local run_name="$1" checkpoint="$2"
  shift 2
  if [[ "${DRY_RUN}" == "1" ]]; then
    run_cmd "$@"
    return 0
  fi
  printf 'CMD:'
  printf ' %q' "$@"
  printf '\n'
  local capture command_status tee_status
  local -a pipeline_status
  capture="$(mktemp "${TMPDIR:-/tmp}/dynamic-depth-train.XXXXXX")"
  # An explicit conditional captures failure without set -e exiting first.
  # Save PIPESTATUS before any other command overwrites it.
  if PYTHONUNBUFFERED=1 "$@" 2>&1 | tee "${capture}"; then
    pipeline_status=("${PIPESTATUS[@]}")
  else
    pipeline_status=("${PIPESTATUS[@]}")
  fi
  command_status="${pipeline_status[0]}"
  tee_status="${pipeline_status[1]}"
  if [[ "${AUTO_RESTART_ON_PYGIL_ABORT}" == "1" \
      && ( "${command_status}" -eq 134 || ( ( "${NUM_DEVICES}" -gt 1 || "${ZERO_STAGE}" -ge 2 ) && "${command_status}" -eq 1 ) ) \
      && "${tee_status}" -eq 0 \
      && -s "${checkpoint}" ]] \
      && grep -Fq 'Fatal Python error: PyGILState_Release:' "${capture}" \
      && grep -Fq 'Python runtime state: finalizing' "${capture}" \
      && grep -Fq "saved final checkpoint: ${checkpoint}" "${capture}"; then
    rm -f -- "${capture}"
    log "RECOVERABLE POST-COMPLETION ABORT: ${run_name}. Restarting with SKIP_EXISTING=1 to preserve completed checkpoints and evaluation results."
    # The saved final.pt makes forward progress: after exec this training run
    # is skipped, and its pending evaluation and subsequent jobs are run.
    export SKIP_EXISTING=1
    exec "${BASH:-bash}" "${SCRIPT_PATH}" "${SCRIPT_ARGS[@]}"
  fi
  rm -f -- "${capture}"
  if [[ "${command_status}" -ne 0 ]]; then
    return "${command_status}"
  fi
  return "${tee_status}"
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: required file not found: $1" >&2
    exit 1
  fi
}

find_latest_checkpoint() {
  # Decimal integer ordering also handles zero-padded names; ignore incomplete
  # temporary saves, directories and empty files. The trainer validates contents.
  "${PYTHON}" - "$1" <<'PY_LATEST'
from pathlib import Path
import re, sys
candidates = []
for path in Path(sys.argv[1]).glob("checkpoint-*.pt"):
    match = re.fullmatch(r"checkpoint-([0-9]+)\.pt", path.name)
    if match and path.is_file() and path.stat().st_size > 0:
        candidates.append((int(match[1]), path.name, path))
if candidates:
    print(max(candidates)[2], end="")
PY_LATEST
}

checkpoint_exists() {
  [[ -f "$1" && -s "$1" ]]
}

training_complete() {
  checkpoint_exists "$1" || return 1
  if [[ -n "${TRAINING_PLAN}" ]]; then
    "${PYTHON}" - "${SCRIPT_DIR}" "$1" "${TRAINING_PLAN_HASH}" <<'PY_PLAN_DONE'
import sys
sys.path.insert(0, sys.argv[1])
from training_plan import plan_matches_receipt
sys.exit(0 if plan_matches_receipt(sys.argv[2], sys.argv[3]) else 1)
PY_PLAN_DONE
  elif [[ -f "$1.plan.json" ]]; then
    return 1
  fi
}

training_pending() {
  [[ "${RUN_TRAIN}" == "1" ]] && {
    [[ "${SKIP_EXISTING}" != "1" ]] || ! training_complete "$1"
  }
}

# Build common optional CLI arguments once.
TEACHER_TUNE_DATASETS="${TEACHER_TUNE_DATASETS:-}"
TEACHER_TUNE_FRACTION="${TEACHER_TUNE_FRACTION:-}"
if [[ -z "${TEACHER_TUNE_FRACTION}" ]]; then
  if [[ -n "${TEACHER_TUNE_DATASETS}" ]]; then TEACHER_TUNE_FRACTION=0; else TEACHER_TUNE_FRACTION=0.01; fi
fi
TEACHER_TUNE_SEED="${TEACHER_TUNE_SEED:-1234}"
TEACHER_META_BATCH_SIZE="${TEACHER_META_BATCH_SIZE:-1}"
# Leave room for four supervised positions after the common conditioning prefix.
# Respect an explicit value; preflight below rejects incompatible pending runs.
if [[ -z "${TEACHER_META_SEQUENCE_LENGTH:-}" ]]; then
  TEACHER_META_SEQUENCE_LENGTH=$(( CONDITIONING_TOKENS + 4 > 32 ? CONDITIONING_TOKENS + 4 : 32 ))
  (( TEACHER_META_SEQUENCE_LENGTH <= SEQUENCE_LENGTH )) || TEACHER_META_SEQUENCE_LENGTH="${SEQUENCE_LENGTH}"
fi
# Apply the same reserved subset to every comparison/control, even when a
# filter selects no learned teacher. The partition seed is independent of SEEDS.
OPTIONAL_TRAIN_ARGS=(--teacher-tune-fraction "${TEACHER_TUNE_FRACTION}"
  --dataset-download-workers "${DATASET_DOWNLOAD_WORKERS}"
  --dataset-prefetch-shards "${DATASET_PREFETCH_SHARDS}"
  --teacher-tune-seed "${TEACHER_TUNE_SEED}"
  --teacher-meta-batch-size "${TEACHER_META_BATCH_SIZE}"
  --teacher-meta-sequence-length "${TEACHER_META_SEQUENCE_LENGTH}")
if [[ -n "${TEACHER_TUNE_DATASETS}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--teacher-tune-datasets "${TEACHER_TUNE_DATASETS}")
fi
if [[ "${ZERO_PIN_MEMORY}" == "1" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--zero-pin-memory)
fi
if [[ "${ACTIVATION_CHECKPOINTING}" == "1" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--activation-checkpointing)
fi
OPTIONAL_EVAL_ARGS=(--dataset-download-workers "${DATASET_DOWNLOAD_WORKERS}"
                    --dataset-prefetch-shards "${DATASET_PREFETCH_SHARDS}")
if [[ "${CACHE_TRAIN_DATASETS}" == "1" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--cache-train-datasets)
fi
if [[ "${CACHE_EVAL_DATASETS}" == "1" ]]; then
  OPTIONAL_EVAL_ARGS+=(--cache-eval-datasets)
fi
if [[ -n "${DATASET_CACHE_DIR}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--dataset-cache-dir "${DATASET_CACHE_DIR}")
  OPTIONAL_EVAL_ARGS+=(--dataset-cache-dir "${DATASET_CACHE_DIR}")
fi
if [[ -n "${DEVICE}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--device "${DEVICE}")
  OPTIONAL_EVAL_ARGS+=(--device "${DEVICE}")
fi
if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
  OPTIONAL_EVAL_ARGS+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
fi
if [[ -n "${MODEL_LAYER_PATH}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--model-layer-path "${MODEL_LAYER_PATH}")
  OPTIONAL_EVAL_ARGS+=(--model-layer-path "${MODEL_LAYER_PATH}")
fi
case "${TRUST_REMOTE_CODE}" in
  1|true|TRUE|yes|YES)
    OPTIONAL_TRAIN_ARGS+=(--trust-remote-code)
    OPTIONAL_EVAL_ARGS+=(--trust-remote-code)
    ;;
  0|false|FALSE|no|NO|'') ;;
  *)
    echo "ERROR: TRUST_REMOTE_CODE must be 0/1, true/false, or yes/no" >&2
    exit 1
    ;;
esac
for switch_name in RUN_TRAIN RUN_EVAL DRY_RUN SKIP_EXISTING AUTO_RESUME; do
  case "${!switch_name}" in
    1|true|TRUE|yes|YES) printf -v "${switch_name}" '%s' 1 ;;
    0|false|FALSE|no|NO|'') printf -v "${switch_name}" '%s' 0 ;;
    *) echo "ERROR: ${switch_name} must be 0/1, true/false, or yes/no" >&2; exit 1 ;;
  esac
done
case "${RESET_OPTIMIZER_ON_RESUME}" in
  1|true|TRUE|yes|YES) RESET_OPTIMIZER_ON_RESUME=1 ;;
  0|false|FALSE|no|NO|'') RESET_OPTIMIZER_ON_RESUME=0 ;;
  *) echo "ERROR: RESET_OPTIMIZER_ON_RESUME must be 0/1, true/false, or yes/no" >&2; exit 1 ;;
esac
if [[ -n "${WANDB_ENTITY}" ]]; then
  OPTIONAL_TRAIN_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
fi

# Experiment execution helpers; validated manifest records are loaded below.
RUN_COUNT=0

# run_one NAME SEED MAX_EXECUTIONS [extra train args ...]
# Resolve budget overrides before building the command so each budget appears once.
# Other extra arguments retain argparse's last-value override behavior.
run_one() {
  local name="$1"
  local seed="$2"
  local k="$3"
  shift 3
  [[ "${name}" == ${EXPERIMENT_FILTER} ]] || return 0
  RUN_COUNT=$((RUN_COUNT + 1))
  local method=tbolt method_options='{}'
  local compute_budget="${COMPUTE_BUDGET}"
  local parameter_budget="${PARAMETER_BUDGET}"
  local extra=()
  while (( $# > 0 )); do
    case "$1" in
      --method|--method-options)
        if (( $# < 2 )) || [[ "$2" == --* ]]; then
          echo "ERROR: $1 requires a value for ${name}" >&2; return 2
        fi
        if [[ "$1" == --method ]]; then method="$2"; else method_options="$2"; fi
        shift 2
        ;;
      --compute-budget-ratio|--parameter-budget-ratio)
        if (( $# < 2 )) || [[ "$2" == --* ]]; then
          echo "ERROR: $1 requires a value for ${name}" >&2
          return 2
        fi
        if [[ "$1" == --compute-budget-ratio ]]; then
          compute_budget="$2"
        else
          parameter_budget="$2"
        fi
        shift 2
        ;;
      --compute-budget-ratio=*) compute_budget="${1#*=}"; shift ;;
      --parameter-budget-ratio=*) parameter_budget="${1#*=}"; shift ;;
      *) extra+=("$1"); shift ;;
    esac
  done

  local max_steps="${MAX_STEPS}"
  [[ "${method}" == "tbolt" ]] || max_steps="${BASELINE_MAX_STEPS}"
  [[ -z "${TRAINING_PLAN}" ]] || max_steps=1
  local run_name="${name}_seed${seed}"
  local out_dir="${TRAIN_ROOT}/${run_name}"
  local checkpoint="${out_dir}/final.pt"
  local eval_json="${EVAL_ROOT}/${run_name}.json"
  local resume_checkpoint=""
  local trained=0

  mkdir -p "${out_dir}"

  if [[ "${RUN_TRAIN}" == "1" ]]; then
    if ! training_pending "${checkpoint}"; then
      log "SKIP TRAIN: ${run_name} (completed checkpoint${TRAINING_PLAN:+ matches training plan})"
    else
      if [[ "${AUTO_RESUME}" == "1" ]] && ! training_complete "${checkpoint}"; then
        resume_checkpoint="$(find_latest_checkpoint "${out_dir}")"
      fi
      local train_args=(
        "${PYTHON}" "${TRAIN_PY}" train
        --model "${MODEL}" \
        --method "${method}" \
        --initialization "${INITIALIZATION}" \
        --initialization-recipe "${INITIALIZATION_RECIPE}" \
        --target-protocol "${TARGET_PROTOCOL}" \
        --conditioning-tokens "${CONDITIONING_TOKENS}" \
        --datasets "${DATASETS}" \
        --sequence-length "${SEQUENCE_LENGTH}" \
        --batch-size "${BATCH_SIZE}" \
        --num-devices "${NUM_DEVICES}" \
        --zero-stage "${ZERO_STAGE}" \
        --zero-offload-optimizer "${ZERO_OFFLOAD_OPTIMIZER}" \
        --zero-offload-parameters "${ZERO_OFFLOAD_PARAMETERS}" \
        --zero-bucket-size "${ZERO_BUCKET_SIZE}" \
        --ddp-bucket-cap-mb "${DDP_BUCKET_CAP_MB}" \
        --distributed-timeout-seconds "${DISTRIBUTED_TIMEOUT_SECONDS}" \
        --gradient-accumulation-steps "${GRAD_ACCUM}" \
        --gradient-accumulation-schedule "${GRAD_ACCUM_SCHEDULE}" \
        --gradient-accumulation-start "${GRAD_ACCUM_START}" \
        --gradient-accumulation-warmup-updates "${GRAD_ACCUM_WARMUP_UPDATES}" \
        --max-steps "${max_steps}" \
        --seed "${seed}" \
        --max-executions "${k}" \
        --optimizer "${OPTIMIZER}" \
        --backbone-lr "${BACKBONE_LR}" \
        --router-lr "${ROUTER_LR}" \
        "${WEIGHT_DECAY_ARGS[@]}" \
        --max-grad-norm "${MAX_GRAD_NORM}" \
        --dtype "${DTYPE}" \
        --output-dir "${out_dir}" \
        --save-every "${SAVE_EVERY}" \
        --log-every "${LOG_EVERY}" \
        --wandb-project "${WANDB_PROJECT}" \
        --wandb-run-name "${run_name}" \
        --wandb-mode "${WANDB_MODE}"
      )
      # Always forward the selected schedule, including explicit constant-rate
      # overrides, independently of the Python CLI default.
      train_args+=(--lr-schedule "${LR_SCHEDULE}" --lr-schedule-options "${LR_SCHEDULE_OPTIONS}")
      if [[ "${VALIDATION_EVERY}" != "0" ]]; then
        train_args+=(--validation-every "${VALIDATION_EVERY}"
          --validation-datasets "${VALIDATION_DATASETS}"
          --validation-sequence-length "${VALIDATION_SEQUENCE_LENGTH}"
          --validation-max-tokens "${TRAIN_VALIDATION_MAX_TOKENS}"
          --validation-scoring-mode "${SCORING_MODE}"
          --validation-progress-interval "${EVAL_PROGRESS_INTERVAL}")
        if [[ "${CACHE_EVAL_DATASETS}" == "1" ]]; then
          train_args+=(--cache-validation-datasets)
        fi
      fi
      if [[ "${HAS_COMPONENT_SCHEDULES}" == "1" ]]; then
        train_args+=(--lr-schedule-groups "${LR_SCHEDULE_GROUPS}")
      fi
      if [[ "${HAS_SCHEDULEFREE_COMPONENTS}" == "1" || "${SCHEDULEFREE_OPTIONS}" != '{}' ]]; then
        train_args+=(--schedulefree-options "${SCHEDULEFREE_OPTIONS}")
      fi
      if [[ "${HAS_COMPONENT_SCHEDULES}" == "1" ]]; then
        if [[ "${ADAM_BETAS_EXPLICIT}" == "1" ]]; then train_args+=(--adam-betas "${ADAM_BETAS}"); fi
        if [[ "${ADAM_EPS}" != '1e-8' ]]; then train_args+=(--adam-eps "${ADAM_EPS}"); fi
      elif [[ "${LR_SCHEDULE}" == "schedulefree_plus" || "${ADAM_BETAS}" != '[0.9,0.999]' || "${ADAM_EPS}" != '1e-8' ]]; then
        train_args+=(--adam-betas "${ADAM_BETAS}" --adam-eps "${ADAM_EPS}")
      fi
      if [[ "${OPTIMIZER_GROUPS}" != '{}' ]]; then
        train_args+=(--optimizer-groups "${OPTIMIZER_GROUPS}")
      fi
      if [[ -n "${ADAMC_WEIGHT_DECAY}" ]]; then
        train_args+=(--adamc-weight-decay "${ADAMC_WEIGHT_DECAY}")
      fi
      if [[ -n "${TRAINING_PLAN}" ]]; then train_args+=(--training-plan "${TRAINING_PLAN}"); fi
      if [[ "${method}" == "tbolt" ]]; then
        train_args+=(
          --compute-budget-ratio "${compute_budget}" \
          --parameter-budget-ratio "${parameter_budget}" \
          --budget-scope "${TBOLT_BUDGET_SCOPE}" \
          --temperature "${TEMPERATURE}" \
          --teacher-routing-weight "${TEACHER_ROUTING_WEIGHT}" \
          --repeat-importance-reward "${REPEAT_IMPORTANCE_REWARD}" \
          --repeat-penalty "${REPEAT_PENALTY}" \
          --marginal-utility-decay-exponent "${DMU_ETA}" \
          --recursive-residual-scaling "${RECURSIVE_RESIDUAL_SCALING}" \
          --recursive-residual-learnable-init "${RECURSIVE_RESIDUAL_LEARNABLE_INIT}" \
          --aux-weight "${AUX_WEIGHT}" \
          --survival-consistency-weight "${SURVIVAL_WEIGHT}" \
          --compute-budget-weight "${COMPUTE_BUDGET_WEIGHT}" \
          --parameter-budget-weight "${PARAMETER_BUDGET_WEIGHT}" \
          --entropy-weight "${ENTROPY_WEIGHT}" \
          --projection-safety-margin "${PROJECTION_SAFETY_MARGIN}" \
          --recursive-residual-lr "${REZERO_LR}"
        )
      fi
      if [[ "${method}" == "mor" ]]; then
        train_args+=(--temperature "${MOR_TEMPERATURE}")
      fi
      if [[ "${method}" == "buddy" && "${BUDDY_PRIOR_MODE}" == "taylor" ]]; then
        local prior_file="${BUDDY_PRIOR_FILE}"
        [[ -z "${prior_file}" ]] || require_file "${prior_file}"
        if [[ -z "${prior_file}" ]]; then
          # Shared training calibration, not a final-checkpoint evaluation result.
          prior_file="${TRAIN_ROOT}/buddy_taylor${TRAINING_PLAN_HASH:+_${TRAINING_PLAN_HASH:0:12}}_seed${seed}.json"
          if [[ -z "${BUDDY_CALIBRATED[${seed}]:-}" ]]; then
            if [[ -s "${prior_file}" && ( "${SKIP_EXISTING}" == "1" || -n "${resume_checkpoint}" ) ]]; then
              log "REUSE BUDDY PRIOR: ${prior_file} (shared training calibration)"
            elif [[ -n "${resume_checkpoint}" ]]; then
              echo "ERROR: BUDDY resume needs its original prior: ${prior_file}. Restore that file or set BUDDY_PRIOR_FILE to the original artifact; automatic recalibration would change checkpoint provenance." >&2
              return 1
            else
              local prior_args=("${PYTHON}" "${TRAIN_PY}" buddy-prior --model "${MODEL}"
                --dataset-download-workers "${DATASET_DOWNLOAD_WORKERS}"
                --dataset-prefetch-shards "${DATASET_PREFETCH_SHARDS}"
                --datasets "${DATASETS}" --kind taylor --scope all --normalization rank_zscore
                --teacher-tune-fraction "${TEACHER_TUNE_FRACTION}" --teacher-tune-seed "${TEACHER_TUNE_SEED}"
                --seed "${seed}" --dtype "${DTYPE}" --initialization "${INITIALIZATION}"
                --initialization-recipe "${INITIALIZATION_RECIPE}"
                --samples "${BUDDY_PRIOR_SAMPLES}" --max-length "${BUDDY_PRIOR_MAX_LENGTH}"
                --output-file "${prior_file}")
              [[ -n "${INITIALIZATION_STD}" ]] && prior_args+=(--initialization-std "${INITIALIZATION_STD}")
              [[ -n "${DEVICE}" ]] && prior_args+=(--device "${DEVICE}")
              [[ -n "${ATTN_IMPLEMENTATION}" ]] && prior_args+=(--attn-implementation "${ATTN_IMPLEMENTATION}")
              [[ -n "${DATASET_CACHE_DIR}" ]] && prior_args+=(--dataset-cache-dir "${DATASET_CACHE_DIR}")
              [[ "${CACHE_TRAIN_DATASETS}" == "1" ]] && prior_args+=(--cache-train-datasets)
              [[ -z "${TRAINING_PLAN}" ]] || prior_args+=(--training-plan "${TRAINING_PLAN}")
              log "CALIBRATE BUDDY PRIOR: ${prior_file} (shared training calibration)"
              run_cmd "${prior_args[@]}"
            fi
            BUDDY_CALIBRATED[${seed}]=1
          fi
        fi
        log "BUDDY PRIOR FOR ${run_name}: ${prior_file}"
        train_args+=(--buddy-prior-file "${prior_file}")
      fi
      if [[ -n "${INITIALIZATION_STD}" ]]; then
        train_args+=(--initialization-std "${INITIALIZATION_STD}")
      fi
      train_args+=(--method-options "${method_options}")
      if [[ -n "${resume_checkpoint}" ]]; then
        log "RESUME TRAIN: ${run_name} from ${resume_checkpoint}"
        train_args+=(--resume-from-checkpoint "${resume_checkpoint}")
        if [[ "${RESET_OPTIMIZER_ON_RESUME}" == "1" ]]; then
          train_args+=(--reset-optimizer-on-resume)
        fi
      else
        log "TRAIN: ${run_name}"
      fi
      train_args+=("${OPTIONAL_TRAIN_ARGS[@]}" "${extra[@]}")
      run_training_cmd "${run_name}" "${checkpoint}" "${train_args[@]}"
      trained=1
    fi
  fi

  if [[ "${RUN_EVAL}" == "1" ]]; then
    if [[ "${DRY_RUN}" != "1" ]] && ! checkpoint_exists "${checkpoint}"; then
      echo "ERROR: checkpoint missing or empty for evaluation: ${checkpoint}" >&2
      exit 1
    fi
    if [[ "${SKIP_EXISTING}" == "1" && "${trained}" == "0" ]] && evaluation_matches "${eval_json}" "${method}" "${checkpoint}"; then
      log "SKIP EVAL: ${run_name} (matching result is current for this checkpoint)"
    else
      log "EVAL: ${run_name} -> ${eval_json}"
      local eval_args=(
        "${PYTHON}" "${TRAIN_PY}" evaluate
        --num-devices "${EVAL_NUM_DEVICES}"
        --distributed-timeout-seconds "${DISTRIBUTED_TIMEOUT_SECONDS}"
        --checkpoint "${checkpoint}"
        --model "${MODEL}"
        --dtype "${DTYPE}"
        --seed "${seed}"
        --scoring-mode "${SCORING_MODE}"
        --validation-datasets "${VALIDATION_DATASETS}"
        --validation-sequence-length "${VALIDATION_SEQUENCE_LENGTH}"
        --validation-max-tokens "${VALIDATION_MAX_TOKENS}"
        --tasks "${TASKS}"
        --num-fewshot "${NUM_FEWSHOT}"
        --eval-batch-size "${EVAL_BATCH_SIZE}"
        --eval-progress-interval "${EVAL_PROGRESS_INTERVAL}"
        --max-gen-toks "${MAX_GEN_TOKS}"
        --output-file "${eval_json}"
      )
      if [[ -n "${RESOURCE_PROFILE_FILE}" ]]; then
        eval_args+=(--resource-profile-file "${RESOURCE_PROFILE_FILE}"
                    --resource-profile-max-length "${RESOURCE_PROFILE_MAX_LENGTH}"
                    --resource-profile-samples "${RESOURCE_PROFILE_SAMPLES}")
      fi
      if [[ -n "${EVAL_MAX_LENGTH}" ]]; then
        eval_args+=(--eval-max-length "${EVAL_MAX_LENGTH}")
      fi
      if [[ -n "${EVAL_LIMIT}" ]]; then
        eval_args+=(--limit "${EVAL_LIMIT}")
      fi
      if [[ "${SKIP_DOWNSTREAM}" == "1" ]]; then eval_args+=(--skip-downstream); fi
      if [[ "${method}" == "tbolt" ]]; then
        case "${HARD_BUDGET_MODE}" in
          enforce) eval_args+=(--enforce-hard-budget) ;;
          disable) eval_args+=(--disable-hard-budget) ;;
        esac
      fi
      eval_args+=("${OPTIONAL_EVAL_ARGS[@]}")
      run_cmd "${eval_args[@]}"
    fi
  fi
}

# A missing scoring-mode field is not certified causal-prefix output.
# Results must describe this checkpoint and be newer than its last save.
# Other changed settings still require a fresh OUTPUT_ROOT or SKIP_EXISTING=0.
evaluation_matches() {
  [[ -s "$1" ]] && checkpoint_exists "$3" || return 1
  "${PYTHON}" - "$1" "$2" "${SCORING_MODE}" "${RESOURCE_PROFILE_FILE}" "${RESOURCE_PROFILE_MAX_LENGTH}" "${RESOURCE_PROFILE_SAMPLES}" "${SCRIPT_DIR}" "$3" "${SKIP_DOWNSTREAM}" "${TASKS}" "${VALIDATION_DATASETS}" "${VALIDATION_SEQUENCE_LENGTH}" "${VALIDATION_MAX_TOKENS}" "${TRAINING_PLAN_HASH}" "${EVAL_BATCH_SIZE}" <<'PY_EVAL'
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[7])
from depth_models.model_config import MODEL_CONFIG_VERSION
from experiment_config import parse_validation_datasets, validation_result_key
try:
    result = json.load(open(sys.argv[1]))
    matches = (result.get("evaluation_parallelism", {}).get("protocol") == "whole-batch-v1"
               and result.get("eval_batch_size") == int(sys.argv[15])
               and result["model_config"]["method"] == sys.argv[2]
               and result["model_config"]["config_schema_version"] == MODEL_CONFIG_VERSION
               and result.get("scoring_mode") == sys.argv[3]
               and Path(result["checkpoint"]).resolve() == Path(sys.argv[8]).resolve()
               and Path(sys.argv[1]).stat().st_mtime_ns >= Path(sys.argv[8]).stat().st_mtime_ns)
    matches = matches and ((result.get('training_plan') or {}).get('sha256', '') == sys.argv[14])
    sources = parse_validation_datasets(sys.argv[11])
    matches = matches and result.get("validation_datasets") == sources
    for name, spec in sources.items():
        validation = result.get(validation_result_key(name))
        matches = (matches and isinstance(validation, dict)
                   and validation.get("dataset_spec") == spec
                   and validation.get("requested_max_tokens") == int(sys.argv[13])
                   and validation.get("requested_sequence_length") == int(sys.argv[12])
                   and isinstance(validation.get("nll"), (int, float))
                   and isinstance(validation.get("perplexity"), (int, float)))
    if sys.argv[9] != "1" and sys.argv[10].strip():
        matches = matches and isinstance(result.get("downstream"), dict)
    if sys.argv[4]:
        profile = result.get("resource_profile", {})
        matches = matches and profile.get("file_sha256") == hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest()
        matches = matches and profile.get("max_length") == int(sys.argv[5]) and profile.get("requested_samples") == int(sys.argv[6])
except (OSError, ValueError, TypeError, AttributeError, KeyError):
    matches = False
sys.exit(0 if matches else 1)
PY_EVAL
}

case "${INITIALIZATION}" in pretrained|random) ;; *) echo "ERROR: INITIALIZATION must be pretrained or random" >&2; exit 1 ;; esac
case "${INITIALIZATION_RECIPE}" in hf|ponderlm2) ;; *) echo "ERROR: INITIALIZATION_RECIPE must be hf or ponderlm2" >&2; exit 1 ;; esac
if [[ "${INITIALIZATION_RECIPE}" == "ponderlm2" && ( "${INITIALIZATION}" != "random" || -n "${INITIALIZATION_STD}" ) ]]; then
  echo "ERROR: ponderlm2 recipe requires INITIALIZATION=random and no INITIALIZATION_STD" >&2
  exit 1
fi
case "${TARGET_PROTOCOL}" in next-token|shifted-labels) ;; *) echo "ERROR: TARGET_PROTOCOL must be next-token or shifted-labels" >&2; exit 1 ;; esac
if [[ -n "${INITIALIZATION_STD}" && "${INITIALIZATION}" != "random" ]]; then
  echo "ERROR: INITIALIZATION_STD requires INITIALIZATION=random" >&2
  exit 1
fi
case "${SCORING_MODE}" in causal-prefix|parallel) ;; *) echo "ERROR: SCORING_MODE must be causal-prefix or parallel" >&2; exit 1 ;; esac
case "${HARD_BUDGET_MODE}" in checkpoint|enforce|disable) ;; *) echo "ERROR: HARD_BUDGET_MODE must be checkpoint, enforce, or disable" >&2; exit 1 ;; esac
case "${SKIP_DOWNSTREAM}" in 0|1) ;; *) echo "ERROR: SKIP_DOWNSTREAM must be 0 or 1" >&2; exit 1 ;; esac

# Cache-only mode runs even when checkpoints/results already exist.
if [[ "${CACHE_ONLY}" == "1" ]]; then
  require_file "${TRAIN_PY}"
  if [[ "${CACHE_TRAIN_DATASETS}" != "1" && "${CACHE_EVAL_DATASETS}" != "1" ]]; then
    echo "ERROR: CACHE_ONLY=1 requires CACHE_TRAIN_DATASETS=1 or CACHE_EVAL_DATASETS=1" >&2
    exit 1
  fi
  cache_args=("${PYTHON}" "${TRAIN_PY}" cache-datasets
              --dataset-download-workers "${DATASET_DOWNLOAD_WORKERS}"
              --dataset-prefetch-shards "${DATASET_PREFETCH_SHARDS}"
              --datasets "${DATASETS}" --validation-datasets "${VALIDATION_DATASETS}"
              --tasks "${TASKS}")
  [[ "${CACHE_TRAIN_DATASETS}" == "1" ]] && cache_args+=(--cache-train-datasets)
  [[ -z "${TRAINING_PLAN}" ]] || cache_args+=(--training-plan "${TRAINING_PLAN}")
  [[ "${CACHE_EVAL_DATASETS}" == "1" ]] && cache_args+=(--cache-eval-datasets)
  [[ -n "${DATASET_CACHE_DIR}" ]] && cache_args+=(--dataset-cache-dir "${DATASET_CACHE_DIR}")
  [[ "${SKIP_DOWNSTREAM}" == "1" ]] && cache_args+=(--tasks "")
  run_cmd "${cache_args[@]}"
  exit 0
fi

# ------------------------------ Preflight ------------------------------------
if [[ "${BUDDY_PRIOR_MODE}" != "taylor" && "${BUDDY_PRIOR_MODE}" != "none" ]]; then
  echo "ERROR: BUDDY_PRIOR_MODE must be taylor or none" >&2; exit 1
fi
if [[ "${BUDDY_PRIOR_MODE}" == "none" && -n "${BUDDY_PRIOR_FILE}" ]]; then
  echo "ERROR: BUDDY_PRIOR_FILE conflicts with BUDDY_PRIOR_MODE=none" >&2; exit 1
fi
if [[ ! "${CONDITIONING_TOKENS}" =~ ^[0-9]+$ ]] || (( CONDITIONING_TOKENS >= SEQUENCE_LENGTH )); then
  echo "ERROR: CONDITIONING_TOKENS must be nonnegative and less than SEQUENCE_LENGTH" >&2; exit 1
fi
require_file "${TRAIN_PY}"
require_file "$(dirname "${TRAIN_PY}")/depth_models/model_registry.py"
# The Python utility validates data and emits counted argv records; Bash owns execution.
require_file "${EXPERIMENT_MATRIX}"
require_file "${SCRIPT_DIR}/experiment_config.py"
EXPERIMENT_RUNS=()
matrix_capture="$(mktemp "${TMPDIR:-/tmp}/tbolt-matrix.XXXXXX")"
if "${PYTHON}" "${SCRIPT_DIR}/experiment_config.py" emit \
    --matrix "${EXPERIMENT_MATRIX}" --suite "${EXPERIMENT_SUITE}" \
    --methods "${BASELINE_METHODS}" --categories "${COMPARISON_CATEGORIES}" > "${matrix_capture}"; then
  mapfile -d '' -t EXPERIMENT_RUNS < "${matrix_capture}"
  rm -f -- "${matrix_capture}"
else
  rm -f -- "${matrix_capture}"
  exit 2
fi
HAS_BASELINE_RUNS=0
HAS_DYNAMIC_BASELINES=0
HAS_PENDING_TRAIN=0
HAS_PENDING_EVAL=0
SELECTED_RUN_COUNT=0
TEACHER_PREFLIGHT_OPTIONS=()
for ((i=0; i<${#EXPERIMENT_RUNS[@]}; )); do
  argc="${EXPERIMENT_RUNS[i+3]}"
  if [[ "${EXPERIMENT_RUNS[i]}" == ${EXPERIMENT_FILTER} ]]; then
    spec_pending_train=0
    for seed in ${SEEDS}; do
      SELECTED_RUN_COUNT=$((SELECTED_RUN_COUNT + 1))
      selected_name="${EXPERIMENT_RUNS[i]}_seed${seed}"
      selected_checkpoint="${TRAIN_ROOT}/${selected_name}/final.pt"
      pending_train=0
      pending_eval=0
      if training_pending "${selected_checkpoint}"; then
        pending_train=1
        spec_pending_train=1
        HAS_PENDING_TRAIN=1
        [[ "${EXPERIMENT_RUNS[i+1]}" == "tbolt" ]] || HAS_BASELINE_RUNS=1
      fi
      if [[ "${RUN_EVAL}" == "1" ]]; then
        if [[ "${pending_train}" == "1" || "${SKIP_EXISTING}" != "1" ]] \
            || ! evaluation_matches "${EVAL_ROOT}/${selected_name}.json" "${EXPERIMENT_RUNS[i+1]}" "${selected_checkpoint}"; then
          pending_eval=1
          HAS_PENDING_EVAL=1
        fi
      fi
      if [[ "${EXPERIMENT_RUNS[i+1]}" != "tbolt" && "${EXPERIMENT_RUNS[i+1]}" != "dense" \
          && ( "${pending_train}" == "1" || "${pending_eval}" == "1" ) ]]; then
        HAS_DYNAMIC_BASELINES=1
      fi
    done
    # Completed runs and evaluation-only invocations need no teacher tuning loader.
    if [[ "${EXPERIMENT_RUNS[i+1]}" == "tbolt" && "${spec_pending_train}" == "1" ]]; then
      preflight_options='{}'
      for ((j=i+4; j<i+4+argc; j+=2)); do
        if [[ "${EXPERIMENT_RUNS[j]}" == "--method-options" ]]; then
          preflight_options="${EXPERIMENT_RUNS[j+1]}"
        fi
      done
      TEACHER_PREFLIGHT_OPTIONS+=("${preflight_options}")
    fi
  fi
  i=$((i + 4 + argc))
done
if [[ "${SELECTED_RUN_COUNT}" == "0" ]]; then
  echo "ERROR: No experiments matched suite/filter/method selection" >&2
  exit 2
fi
if [[ "${HAS_PENDING_EVAL}" == "1" && -n "${RESOURCE_PROFILE_FILE}" ]]; then
  require_file "${RESOURCE_PROFILE_FILE}"
fi
if [[ "${HAS_PENDING_EVAL}" == "1" || ( "${HAS_PENDING_TRAIN}" == "1" && "${VALIDATION_EVERY}" != "0" ) ]]; then
  "${PYTHON}" - "${SCRIPT_DIR}" "${VALIDATION_DATASETS}" "${HAS_PENDING_EVAL}" "${VALIDATION_SEQUENCE_LENGTH}" "${VALIDATION_MAX_TOKENS}" <<'PY_VALIDATION'
import sys
sys.path.insert(0, sys.argv[1])
from experiment_config import parse_validation_datasets
try:
    sources = parse_validation_datasets(sys.argv[2])
    if sources and sys.argv[3] == "1" and (int(sys.argv[4]) < 2 or int(sys.argv[5]) < 1):
        raise ValueError("VALIDATION_SEQUENCE_LENGTH must be >= 2 and VALIDATION_MAX_TOKENS must be positive")
except ValueError as error:
    raise SystemExit("ERROR: " + str(error))
PY_VALIDATION
fi
if [[ "${HAS_PENDING_TRAIN}" == "1" ]]; then
  if [[ ! "${VALIDATION_EVERY}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "ERROR: VALIDATION_EVERY must be a nonnegative integer (0 disables training validation)" >&2; exit 1
  fi
  if [[ "${VALIDATION_EVERY}" != "0" ]]; then
    if [[ "${ZERO_STAGE}" -ge 2 ]]; then
      echo "ERROR: Periodic training validation supports native ZERO_STAGE=0/1; evaluate DeepSpeed checkpoints separately" >&2; exit 1
    fi
    if [[ ! "${TRAIN_VALIDATION_MAX_TOKENS}" =~ ^[1-9][0-9]*$ || ! "${VALIDATION_SEQUENCE_LENGTH}" =~ ^[1-9][0-9]*$ ]] || (( VALIDATION_SEQUENCE_LENGTH < 2 )); then
      echo "ERROR: TRAIN_VALIDATION_MAX_TOKENS must be positive and VALIDATION_SEQUENCE_LENGTH must be >= 2" >&2; exit 1
    fi
    if [[ -z "${VALIDATION_DATASETS//[[:space:]]/}" ]]; then
      echo "ERROR: Periodic training validation needs VALIDATION_DATASETS" >&2; exit 1
    fi
  fi
  if [[ "${HAS_SCHEDULEFREE_COMPONENTS}" == "1" && "${ZERO_STAGE}" -ge 2 ]]; then
    echo "ERROR: ScheduleFree+ requires ZERO_STAGE=0 or 1 (stage 1 requires multiple devices)" >&2; exit 1
  fi
  if [[ "${ZERO_STAGE}" == "1" ]] && { [[ ! "${WORLD_SIZE:-${NUM_DEVICES}}" =~ ^[1-9][0-9]*$ ]] || (( ${WORLD_SIZE:-${NUM_DEVICES}} < 2 )); }; then
    echo "ERROR: ZERO_STAGE=1 requires at least two workers; set NUM_DEVICES>=2 or launch with torchrun WORLD_SIZE>=2" >&2; exit 1
  fi
  if [[ ( "${LR_SCHEDULE}" != "constant" || "${HAS_COMPONENT_SCHEDULES}" == "1" ) && "${ZERO_STAGE}" -ge 2 ]]; then
    echo "ERROR: new LR schedules support native ZERO_STAGE=0/1 only" >&2; exit 1
  fi
  if [[ "${RESET_OPTIMIZER_ON_RESUME}" == "1" && "${ZERO_STAGE}" -ge 2 ]]; then
    echo "ERROR: RESET_OPTIMIZER_ON_RESUME supports native ZERO_STAGE=0/1 only" >&2; exit 1
  fi
fi
read -r HAS_LEARNED_TEACHER_RUNS HAS_BILEVEL_TEACHER_RUNS <<< "$("${PYTHON}" - "${SCRIPT_DIR}" "${TEACHER_PREFLIGHT_OPTIONS[@]}" <<'PY_TEACHER'
import json, sys
sys.path.insert(0, sys.argv[1])
from depth_models.tbolt_config import TBoltConfig
defaults = TBoltConfig()
options = [json.loads(x) for x in sys.argv[2:]]
modes = [o.get("teacher_update", defaults.teacher_update) for o in options]
print(int(any(m != "fixed" for m in modes) or any(o.get("teacher_cost", defaults.teacher_cost) == "measured_gain" for o in options)), int("bilevel" in modes))
PY_TEACHER
)"
if [[ "${HAS_PENDING_TRAIN}" == "1" ]]; then
  "${PYTHON}" - "${TEACHER_TUNE_FRACTION}" "${TEACHER_TUNE_SEED}" "${TEACHER_TUNE_DATASETS}" "${HAS_BILEVEL_TEACHER_RUNS}" <<'PY_PARTITION'
import math, sys
try:
    fraction, seed = float(sys.argv[1]), int(sys.argv[2])
    if not math.isfinite(fraction) or not 0 <= fraction < 1 or seed < 0:
        raise ValueError("TEACHER_TUNE_FRACTION must be finite in [0,1); TEACHER_TUNE_SEED must be nonnegative")
    if sys.argv[3] and fraction:
        raise ValueError("Explicit TEACHER_TUNE_DATASETS requires TEACHER_TUNE_FRACTION=0 (the explicit-source default)")
    if sys.argv[4] == "1" and not sys.argv[3] and fraction == 0:
        raise ValueError("Pending bilevel runs need positive TEACHER_TUNE_FRACTION or explicit TEACHER_TUNE_DATASETS")
except ValueError as exc:
    raise SystemExit("ERROR: " + str(exc))
PY_PARTITION
fi
if [[ "${HAS_LEARNED_TEACHER_RUNS}" == "1" ]]; then
  if [[ "${ZERO_STAGE}" -ge 2 || "${DTYPE}" == "float16" ]]; then
    echo "ERROR: Selected learned-teacher runs require ZERO_STAGE=0/1 and DTYPE=float32/bfloat16." >&2
    exit 1
  fi
fi
if [[ "${HAS_BILEVEL_TEACHER_RUNS}" == "1" ]]; then
  if [[ -n "${ATTN_IMPLEMENTATION}" && "${ATTN_IMPLEMENTATION}" != "eager" ]]; then
    echo "ERROR: Selected bilevel teacher runs require ATTN_IMPLEMENTATION=eager or unset." >&2
    exit 1
  fi
  if [[ ! "${TEACHER_META_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || (( TEACHER_META_BATCH_SIZE > BATCH_SIZE )); then
    echo "ERROR: TEACHER_META_BATCH_SIZE must be positive and no larger than BATCH_SIZE." >&2
    exit 1
  fi
  if [[ ! "${TEACHER_META_SEQUENCE_LENGTH}" =~ ^[1-9][0-9]*$ ]] || (( TEACHER_META_SEQUENCE_LENGTH < 2 || TEACHER_META_SEQUENCE_LENGTH <= CONDITIONING_TOKENS || TEACHER_META_SEQUENCE_LENGTH > SEQUENCE_LENGTH )); then
    echo "ERROR: TEACHER_META_SEQUENCE_LENGTH must be >=2, exceed CONDITIONING_TOKENS and not exceed SEQUENCE_LENGTH." >&2
    exit 1
  fi
fi
if [[ "${HAS_PENDING_TRAIN}" == "1" && "${ZERO_STAGE}" == "3" && "${HAS_BASELINE_RUNS}" == "1" ]]; then
  echo "ERROR: Baseline ports reject ZeRO-3. Use ZERO_STAGE=0/1/2 or EXPERIMENT_SUITE=tbolt." >&2
  exit 1
fi
if [[ "${HAS_PENDING_TRAIN}" == "1" && -n "${TRAINING_PLAN}" && "${ZERO_STAGE}" -ge 2 ]]; then
  echo "ERROR: TRAINING_PLAN supports native ZERO_STAGE=0/1" >&2
  exit 1
fi
if [[ "${HAS_PENDING_TRAIN}" == "1" && -z "${TRAINING_PLAN}" ]]; then
  for value in "${MAX_STEPS}" "${BASELINE_MAX_STEPS}"; do
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: MAX_STEPS and BASELINE_MAX_STEPS must be positive integers" >&2
      exit 2
    fi
  done
fi
if [[ "${HAS_DYNAMIC_BASELINES}" == "1" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY RUN: dynamic baseline model_type must be llama, lfm2 or qwen3_5_text; live preflight checks AutoConfig."
  else
    # Read configuration only, before starting any selected training run.
    "${PYTHON}" - "${MODEL}" "${TRUST_REMOTE_CODE}" <<'PY_MODEL'
import sys
from transformers import AutoConfig
config = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=sys.argv[2].lower() in {"1","true","yes"})
config = config.get_text_config()
if config.model_type not in {"llama", "lfm2", "qwen3_5_text"}:
    raise SystemExit("Dynamic baseline ports support Llama/SmolLM2, LFM2.5 and Qwen3.5 text backbones. "
                     "For other architectures use EXPERIMENT_SUITE=tbolt or BASELINE_METHODS=dense.")
PY_MODEL
  fi
fi
if [[ "${HAS_PENDING_TRAIN}" == "1" ]]; then
  for value in "${ZERO_OFFLOAD_OPTIMIZER}" "${ZERO_OFFLOAD_PARAMETERS}"; do
    if [[ "${value}" != "none" && "${value}" != "cpu" ]]; then
      echo "ERROR: ZERO_OFFLOAD_OPTIMIZER and ZERO_OFFLOAD_PARAMETERS must be none or cpu" >&2
      exit 1
    fi
  done
  if [[ ! "${ZERO_BUCKET_SIZE}" =~ ^[1-9][0-9]*$ || ! "${ZERO_PIN_MEMORY}" =~ ^[01]$ ]]; then
    echo "ERROR: ZERO_BUCKET_SIZE must be positive and ZERO_PIN_MEMORY must be 0 or 1" >&2
    exit 1
  fi
  if [[ "${ZERO_STAGE}" -ge 2 ]]; then
    if [[ "${OPTIMIZER}" != "adamw" || ( -n "${DEVICE}" && "${DEVICE}" != "cuda" ) ]]; then
      echo "ERROR: DeepSpeed stages 2/3 require OPTIMIZER=adamw and DEVICE=cuda (or unset)" >&2
      exit 1
    fi
  elif [[ "${ZERO_OFFLOAD_OPTIMIZER}" != "none" || "${ZERO_OFFLOAD_PARAMETERS}" != "none" ]]; then
    echo "ERROR: CPU offload requires ZERO_STAGE=2 or 3" >&2
    exit 1
  fi
  if [[ "${ZERO_OFFLOAD_PARAMETERS}" == "cpu" && "${ZERO_STAGE}" != "3" ]]; then
    echo "ERROR: Parameter offload requires ZERO_STAGE=3" >&2
    exit 1
  fi
fi
require_file "${TRAIN_PY}"
log "Suite: ${EXPERIMENT_SUITE}; filter: ${EXPERIMENT_FILTER}; initialization: ${INITIALIZATION}; recipe: ${INITIALIZATION_RECIPE}"
log "Experiment matrix: ${EXPERIMENT_MATRIX}; methods: ${BASELINE_METHODS}; categories: ${COMPARISON_CATEGORIES}"
log "Resource targets are uncalibrated until profiled and checked; profile file: ${RESOURCE_PROFILE_FILE:-unset}"
if [[ -z "${TRAINING_PLAN}" && "${BASELINE_MAX_STEPS}" != "${MAX_STEPS}" ]]; then
  log "Different T-BOLT/baseline step allowances: report training tokens separately from inference resource groups."
fi
log "Evaluation scoring: ${SCORING_MODE}; skip downstream: ${SKIP_DOWNSTREAM}"
log "Source: ${TRAIN_PY}"
log "Outputs: ${OUTPUT_ROOT}"
log "Checkpoint lookup: ${TRAIN_ROOT}; SKIP_EXISTING=${SKIP_EXISTING}; AUTO_RESUME=${AUTO_RESUME}"
log "Training command: train; devices: ${NUM_DEVICES}; batch size per device: ${BATCH_SIZE}"
log "Final evaluation workers: ${EVAL_NUM_DEVICES}; existing scoring batches stay intact; periodic validation uses all training ranks"
log "ZeRO stage: ${ZERO_STAGE}; optimizer offload: ${ZERO_OFFLOAD_OPTIMIZER}; parameter offload: ${ZERO_OFFLOAD_PARAMETERS}"
log "Base model: ${MODEL}"
[[ -n "${MODEL_LAYER_PATH}" ]] && log "Decoder-layer path: ${MODEL_LAYER_PATH}"
log "Trust remote code: ${TRUST_REMOTE_CODE}"
log "Automatic checkpoint resume: ${AUTO_RESUME} (exact data/RNG continuation)"
log "Reset optimizer on resumed runs: ${RESET_OPTIMIZER_ON_RESUME}"
log "Seeds: ${SEEDS}"
if [[ -n "${TRAINING_PLAN}" ]]; then
  log "Training plan: ${TRAINING_PLAN} (${TRAINING_PLAN_HASH}); overrides DATASETS, MAX_STEPS and BASELINE_MAX_STEPS; optimizer/schedule inherited"
else
  log "T-BOLT training steps per run: ${MAX_STEPS}; literature baselines: ${BASELINE_MAX_STEPS}"
fi
log "Optimizer/LRs: ${OPTIMIZER}, backbone=${BACKBONE_LR}, router=${ROUTER_LR}, recursive-residual=${REZERO_LR}"
log "LR schedule: ${LR_SCHEDULE}; schedule options=${LR_SCHEDULE_OPTIONS}"
log "Accumulation: ${GRAD_ACCUM_SCHEDULE}; start=${GRAD_ACCUM_START}; cap=${GRAD_ACCUM}; warmup updates=${GRAD_ACCUM_WARMUP_UPDATES}"
if [[ "${HAS_COMPONENT_SCHEDULES}" == "1" ]]; then
  log "Component schedules: ${LR_SCHEDULE_GROUPS}; unspecified Adam betas/decay use each component's schedule defaults"
fi
if [[ "${HAS_SCHEDULEFREE_COMPONENTS}" == "1" ]]; then
  log "ScheduleFree+ options=${SCHEDULEFREE_OPTIONS}; effective LR ceiling defaults to each base LR (max_lr_ratio=1); raw SF gradients; teacher controls retain AdamW"
fi
log "Document holdout: fraction=${TEACHER_TUNE_FRACTION}; partition seed=${TEACHER_TUNE_SEED}; explicit tuning source=${TEACHER_TUNE_DATASETS:-none (uses training corpus)}"
log "T-BOLT teacher defaults: saturating-initialized KAN, bilevel AdamW LR=1e-6, interval=100 optimizer updates, warmup=100; explicit manifest settings take precedence"
log "Teacher source coefficients: repeat-importance-reward=${REPEAT_IMPORTANCE_REWARD}, repeat-penalty=${REPEAT_PENALTY} (power/exponential/quadratic only), dmu-eta=${DMU_ETA}"
log "Recursive residuals: ${RECURSIVE_RESIDUAL_SCALING}, init=${RECURSIVE_RESIDUAL_LEARNABLE_INIT}"
log "Projection safety margin: ${PROJECTION_SAFETY_MARGIN}"
log "T-BOLT budget scope: ${TBOLT_BUDGET_SCOPE}"
log "Validation datasets: ${VALIDATION_DATASETS:-disabled}; ${VALIDATION_MAX_TOKENS} scored tokens max PER dataset"
log "Training validation: every=${VALIDATION_EVERY} microsteps (0=disabled), ${TRAIN_VALIDATION_MAX_TOKENS} scored tokens max PER dataset per check"
log "Downstream tasks: ${TASKS}"

if [[ "${DRY_RUN}" != "1" && ( "${HAS_PENDING_TRAIN}" == "1" || "${HAS_PENDING_EVAL}" == "1" ) ]]; then
  log "Running source self-tests"
  run_cmd "${PYTHON}" "${TRAIN_PY}" self-test
fi

# -------------------------- Full experiment matrix ---------------------------
# Literature baselines run first so all reported comparisons use the
# same model, data, optimizer, seeds, and evaluation adapter; steps can differ explicitly.
for seed in ${SEEDS}; do
  log "==================== SEED ${seed} ===================="

  # Manifest order: literature groups, original ablations/sweeps, then teacher ablations/sweeps.
  for ((i=0; i<${#EXPERIMENT_RUNS[@]}; )); do
    argc="${EXPERIMENT_RUNS[i+3]}"
    run_one "${EXPERIMENT_RUNS[i]}" "${seed}" "${EXPERIMENT_RUNS[i+2]}" \
      "${EXPERIMENT_RUNS[@]:i+4:argc}"
    i=$((i + 4 + argc))
  done
done

if [[ "${RUN_COUNT}" == "0" ]]; then
  echo "ERROR: No experiments matched suite/filter/method selection" >&2
  exit 2
fi
log "Selected configurations across all seeds: ${RUN_COUNT}"

log "All requested training/evaluation jobs completed."
log "Training outputs: ${TRAIN_ROOT}"
log "Evaluation JSON: ${EVAL_ROOT}"
log "E-H run names include compute/active-parameter budget suffixes; native Dense uses baseline_<case>_seed<seed>; research ports use port_<case>_seed<seed>."
