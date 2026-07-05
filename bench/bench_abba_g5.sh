#!/usr/bin/env bash
# G5 pairwise 2-arm ABBA serve bench for gemma4-31b-nvfp4.
#
# Adapted from ~/projects/jetspec-aeon-27b/bench_abba.sh. Arm = a DFlash-family
# DRAFT HEAD on the SAME NVFP4 target / GPU / serve config:
#   A = dsparkG head (DRAFT_A, the NEW thing)   B = zlab head (DRAFT_B, baseline)
# Sign convention (matches 27B): analyze reports diff = A - B, so a POSITIVE diff
# and "A>B" verdict = dsparkG beats zlab.
#
# Why ABBA: serve tok/s drifts run-to-run (cold ~25%; same-config +/-10% via text
# branching). Interleaving A->B->B->A per round makes A's time-centroid ({0,3})
# equal B's ({1,2}), so LINEAR drift cancels in the within-round (A-B). Repeat over
# ROUNDS, pair per round -> bench_abba_analyze.py gives a paired bootstrap CI.
#
# Per serve session: launch serve_gemma4_g5.sh <draft> -> poll /health -> DISCARD 2
# warmups (short + long) -> g5_bench.py per-domain (usage.completion_tokens tok/s +
# /metrics accept) -> record to manifest -> SIGTERM -> confirm free -> SIGKILL ->
# HARD-FAIL if still stuck (never bench a zombie / wrong draft head).
#
# VLLM_CACHE_ROOT is separated PER ARM so arm A and arm B (different draft head
# graphs) never share a torch_compile_cache (shared-cache crash guard).
#
# SAFETY: DEFAULT IS DRY-RUN (prints the plan + manifest lines, touches no GPU).
# Pass --run to actually launch serves; --force also bypasses the (in-sandbox
# untrustworthy) nvidia-smi memory guard. The human passing --run is the real gate.
#
# Usage:
#   ./bench_abba_g5.sh                                  # DEFAULT dry-run (no GPU)
#   ./bench_abba_g5.sh --dry-run                        # same, explicit
#   DRAFT_A=checkpoints/dsparkG NAME_A=dsparkG \
#   DRAFT_B="$MODELS_DIR"/z-lab-gemma-4-31B-it-DFlash NAME_B=zlab \
#   TEMP=1.0 DRAFT_SAMPLE=probabilistic ROUNDS=5 GPU=1 \
#     ./bench_abba_g5.sh --run                          # real run (GPU MUST be free)
set -uo pipefail
cd "$DSPARK_ROOT"

# -------- arms (env-overridable). A = NEW (dsparkG), B = baseline (zlab) so the
# analyze diff = A - B reads positive when dsparkG wins. --------
DRAFT_A="${DRAFT_A:-checkpoints/dsparkG}"
NAME_A="${NAME_A:-dsparkG}"
DRAFT_B="${DRAFT_B:-"$MODELS_DIR"/z-lab-gemma-4-31B-it-DFlash}"
NAME_B="${NAME_B:-zlab}"
# per-arm extra serve env (space-separated KEY=VAL; e.g. ENV_B="DSPARK_MARKOV_TOPN=2048")
ENV_A="${ENV_A:-}"
ENV_B="${ENV_B:-}"
# per-arm draft_sample_method ("" greedy verify, "probabilistic" for T=1 main verdict)
DRAFT_SAMPLE_A="${DRAFT_SAMPLE_A:-${DRAFT_SAMPLE:-}}"
DRAFT_SAMPLE_B="${DRAFT_SAMPLE_B:-${DRAFT_SAMPLE:-}}"

# -------- bench config --------
DOMAINS="${DOMAINS:-math,code,chat,toolcall}"
ROUNDS="${ROUNDS:-5}"
TEMP="${TEMP:-0.0}"                       # 0=greedy, >0=sampling
SEED="${SEED:-0}"
PER_CAT="${PER_CAT:-24}"
MAX_TOKENS="${MAX_TOKENS:-384}"
K="${K:-15}"

# -------- serve config --------
PORT="${PORT:-8010}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-1}}"
TARGET="${TARGET:-"$MODELS_DIR"/Gemma-4-31B-IT-NVFP4}"
MODEL_NAME="${MODEL_NAME:-gemma4-31b-nvfp4}"
SERVE_SCRIPT="${SERVE_SCRIPT:-./serve_gemma4_g5.sh}"
GPU_FREE_MIB="${GPU_FREE_MIB:-4000}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1200}"
CACHE_BASE="${CACHE_BASE:-$HOME/.cache/vllm_g5}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"      # propagated to the serve; 0.45 to coexist with g3-watcher
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"    # lower (e.g. 4096) shrinks KV so a low gpu-util fits
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
# g3-watcher coexistence: its snapshot eval (~62GB, ~50s, ~1.2h) spikes GPU mem.
# A round whose bench window sees GPU peak above this is marked eval_overlap in the
# manifest (contaminated tok/s; A/A can discard it). Our serve alone is ~30GB.
EVAL_MEM_THRESHOLD="${EVAL_MEM_THRESHOLD:-50000}"

TAGROOT="${TAGROOT:-g5abba_$(date +%m%d_%H%M%S)}"
MANIFEST="${MANIFEST:-${TAGROOT}_manifest.jsonl}"

DRY=1
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --run)     DRY=0 ;;
    --dry-run) DRY=1 ;;
    --force)   FORCE=1 ;;
    *) echo "[g5abba] unknown arg: $arg (use --run / --dry-run / --force)" >&2; exit 2 ;;
  esac
done

SLOTS=(A B B A)

arm_fields () {  # $1=slot -> sets NAME CKPT EXTRA_ENV DSAMPLE CACHE
  if [[ "$1" == "A" ]]; then
    NAME="$NAME_A"; CKPT="$DRAFT_A"; EXTRA_ENV="$ENV_A"; DSAMPLE="$DRAFT_SAMPLE_A"
  else
    NAME="$NAME_B"; CKPT="$DRAFT_B"; EXTRA_ENV="$ENV_B"; DSAMPLE="$DRAFT_SAMPLE_B"
  fi
  CACHE="${CACHE_BASE}_${NAME}"
}

plan_line () {  # $1=round $2=posidx $3=slot
  arm_fields "$3"
  local tag="${TAGROOT}_r$1_p$2_$3_${NAME}"
  echo "  round $1 pos $2 slot $3 -> name=$NAME draft=$CKPT sample='${DSAMPLE:-greedy}' tag=$tag"
  echo "      launch : CUDA_VISIBLE_DEVICES=$GPU VLLM_CACHE_ROOT=$CACHE ${EXTRA_ENV:+$EXTRA_ENV }\\"
  echo "               PORT=$PORT K=$K DRAFT_SAMPLE=$DSAMPLE $SERVE_SCRIPT $CKPT"
  echo "      warmup : 2 discard requests (short 'hi'; long ${MAX_TOKENS}-tok)"
  echo "      bench  : g5_bench.py --port $PORT --model $MODEL_NAME --tag $tag \\"
  echo "               --per-cat $PER_CAT --max-tokens $MAX_TOKENS --temp $TEMP --seed $SEED --domains $DOMAINS"
  echo "      stop   : SIGTERM -> confirm :$PORT free -> SIGKILL -> hard-fail if stuck"
}

print_plan () {
  echo "=== bench_abba_g5 PLAN (ABBA, ROUNDS=$ROUNDS, DOMAINS=$DOMAINS, TEMP=$TEMP, K=$K) ==="
  echo "A = $NAME_A ($DRAFT_A)  sample='${DRAFT_SAMPLE_A:-greedy}'  env='${ENV_A}'"
  echo "B = $NAME_B ($DRAFT_B)  sample='${DRAFT_SAMPLE_B:-greedy}'  env='${ENV_B}'"
  echo "target=$TARGET  model=$MODEL_NAME  serve=$SERVE_SCRIPT  port=$PORT  GPU=$GPU"
  echo "per-arm cache: ${CACHE_BASE}_${NAME_A} | ${CACHE_BASE}_${NAME_B}"
  echo "manifest = $MANIFEST"
  local r p
  for ((r=1; r<=ROUNDS; r++)); do
    for ((p=0; p<${#SLOTS[@]}; p++)); do
      plan_line "$r" "$p" "${SLOTS[$p]}"
    done
  done
  echo "=== after all rounds: .venv-vllm/bin/python bench_abba_analyze.py --manifest $MANIFEST --domains $DOMAINS ==="
  echo "    (analyze reuses the 27B round-level paired bootstrap; A=zlab, B=dsparkG)"
}

gpu_used_mib () {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' '
}

wait_health () {
  local t=0
  while (( t < HEALTH_TIMEOUT )); do
    curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1 && return 0
    sleep 3; t=$((t+3))
  done
  return 1
}

wait_port_free () {
  local t=0
  while (( t < 120 )); do
    curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1 || return 0
    sleep 2; t=$((t+2))
  done
  return 1
}

verify_model () {
  # zombie guard: /v1/models id must match MODEL_NAME (LESSONS: wrong-ckpt bench)
  local ids
  ids="$(curl -sf "http://localhost:${PORT}/v1/models" 2>/dev/null || true)"
  if [[ "$ids" != *"\"id\":\"${MODEL_NAME}\""* ]]; then
    echo "[g5abba][FATAL] :$PORT /v1/models does not expose '${MODEL_NAME}' -- refusing to bench." >&2
    return 1
  fi
  return 0
}

warmup_discard () {
  curl -sf "http://localhost:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"temperature\":${TEMP},\"stream\":false}" >/dev/null 2>&1 || true
  curl -sf "http://localhost:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a detailed explanation of binary search with an example.\"}],\"max_tokens\":${MAX_TOKENS},\"temperature\":${TEMP},\"stream\":false}" >/dev/null 2>&1 || true
}

run_one () {  # $1=round $2=posidx $3=slot
  arm_fields "$3"
  local tag="${TAGROOT}_r$1_p$2_$3_${NAME}"
  local slog="serve_${tag}.log"
  echo "[g5abba] round $1 pos $2 slot $3 name=$NAME draft=$CKPT tag=$tag" >&2

  # port guard: a prior serve that failed to release :$PORT would be silently
  # benched as the WRONG draft head. Hard-fail instead.
  if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "[g5abba][FATAL] :$PORT already serving at start of round $1 pos $2 -- refusing." >&2
    exit 5
  fi

  mkdir -p "$CACHE"
  # unquoted $EXTRA_ENV is intentional: space-separated KEY=VAL pairs feed env(1)
  CUDA_VISIBLE_DEVICES="$GPU" VLLM_CACHE_ROOT="$CACHE" PORT="$PORT" K="$K" \
    DRAFT_SAMPLE="$DSAMPLE" TARGET="$TARGET" MODEL_NAME="$MODEL_NAME" GPU_MEM_UTIL="$GPU_MEM_UTIL" \
    MAX_MODEL_LEN="$MAX_MODEL_LEN" MAX_NUM_SEQS="$MAX_NUM_SEQS" \
    env $EXTRA_ENV "$SERVE_SCRIPT" "$CKPT" > "$slog" 2>&1 &
  local spid=$!
  if ! wait_health; then
    echo "[g5abba][ERR] serve not healthy within ${HEALTH_TIMEOUT}s (see $slog)" >&2
    kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null; return 1
  fi
  if ! verify_model; then
    kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null; exit 5
  fi
  warmup_discard

  # poll GPU peak mem during the bench to detect a g3-watcher snapshot-eval overlap
  local peakf; peakf="$(mktemp)"; echo 0 > "$peakf"
  ( pk=0; while :; do
      u="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')"
      [[ "$u" =~ ^[0-9]+$ ]] && (( u > pk )) && { pk="$u"; echo "$pk" > "$peakf"; }
      sleep 3
    done ) &
  local pollpid=$!

  .venv-vllm/bin/python g5_bench.py --port "$PORT" --model "$MODEL_NAME" --tag "$tag" \
      --per-cat "$PER_CAT" --max-tokens "$MAX_TOKENS" --temp "$TEMP" --seed "$SEED" \
      --domains "$DOMAINS" >> "$slog" 2>&1 \
      || echo "[g5abba][WARN] g5_bench nonzero for $tag" >&2

  kill "$pollpid" 2>/dev/null; wait "$pollpid" 2>/dev/null
  local peak; peak="$(cat "$peakf" 2>/dev/null || echo 0)"; rm -f "$peakf"
  local eval_ovl=false; (( peak > EVAL_MEM_THRESHOLD )) && eval_ovl=true
  [[ "$eval_ovl" == true ]] && echo "[g5abba][mark] round $1 pos $2: GPU peak ${peak}MiB > ${EVAL_MEM_THRESHOLD} -> eval_overlap (discard)" >&2

  printf '{"round":%d,"pos":%d,"slot":"%s","name":"%s","ckpt":"%s","tag":"%s","summary":"inc3_summary_%s.json","temp":%s,"seed":%d,"sample":"%s","env":"%s","eval_overlap":%s,"gpu_peak_mib":%s}\n' \
      "$1" "$2" "$3" "$NAME" "$CKPT" "$tag" "$tag" "$TEMP" "$SEED" "$DSAMPLE" "$EXTRA_ENV" "$eval_ovl" "$peak" >> "$MANIFEST"

  kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
  if ! wait_port_free; then
    kill -9 "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
    wait_port_free || { echo "[g5abba][FATAL] :$PORT stuck after SIGKILL; aborting to avoid wrong-draft bench." >&2; exit 5; }
  fi
  sleep 3
}

# ---------------- main ----------------
if (( DRY )); then
  print_plan
  exit 0
fi

USED="$(gpu_used_mib)"
if [[ -z "$USED" ]]; then
  echo "[g5abba][ERR] cannot read GPU $GPU via nvidia-smi; refusing. Use --dry-run." >&2
  exit 2
fi
if (( USED > GPU_FREE_MIB )) && (( ! FORCE )); then
  echo "[g5abba][ERR] GPU $GPU busy (${USED} MiB > ${GPU_FREE_MIB} MiB)." >&2
  echo "              Wait for it to free, or pass --force. Plan preview: --dry-run" >&2
  exit 3
fi
if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
  echo "[g5abba][ERR] something already serving on :$PORT -- refusing to clobber." >&2
  exit 4
fi
echo "[g5abba] nvidia-smi GPU $GPU uses ${USED} MiB (trust with care in-sandbox). --run given; proceeding. manifest=$MANIFEST" >&2
: > "$MANIFEST"
for ((r=1; r<=ROUNDS; r++)); do
  for ((p=0; p<${#SLOTS[@]}; p++)); do
    run_one "$r" "$p" "${SLOTS[$p]}"
  done
done
echo "[g5abba] done. analyze: .venv-vllm/bin/python bench_abba_analyze.py --manifest $MANIFEST --domains $DOMAINS" >&2
