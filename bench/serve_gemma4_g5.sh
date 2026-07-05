#!/usr/bin/env bash
# G5 serve: NVFP4 gemma4-31b target + a DFlash-family draft head ($1), pinned to
# the INC-1 confirmed config (kv bf16 + flash_attn + K15). One draft head per
# launch -> this is the swappable unit the ABBA driver alternates (A=zlab head,
# B=dsparkG head), same target/GPU/config.
#
# Pinned (NOTES.md "serve 環境", do not drift):
#   --kv-cache-dtype bfloat16        (FP8 KV x flash_attn unsupported; bf16 KV = higher precision)
#   attention_backend=flash_attn     (FlashInfer rejects gemma4 hybrid-SWA; dflash needs flash_attn)
#   num_speculative_tokens=15        (K15 baseline)
#   NO --quantization                (modelopt NVFP4 auto-detected; passing it errors)
#
# Env:
#   DRAFT ($1)         draft head path (required)
#   PORT=8010          serve port (NOT 8801 = standing corpus serve)
#   K=15               num_speculative_tokens
#   TARGET             NVFP4 target dir
#   MODEL_NAME         served-model-name
#   CUDA_VISIBLE_DEVICES=1   GPU (G5 = GPU1 per PLAN)
#   DRAFT_SAMPLE=""    "" = greedy verify path; "probabilistic" = lossless temp>0
#                      markov sampling path (set for the T=1 main verdict)
#   GPU_MEM_UTIL=0.85
#   VLLM_CACHE_ROOT    per-arm compile cache dir (ABBA driver sets this to avoid
#                      A/B torch_compile_cache collision)
set -euo pipefail
cd "$DSPARK_ROOT"

DRAFT="${1:?draft head path required (arg 1)}"
PORT="${PORT:-8010}"
K="${K:-15}"
TARGET="${TARGET:-"$MODELS_DIR"/Gemma-4-31B-IT-NVFP4}"
MODEL_NAME="${MODEL_NAME:-gemma4-31b-nvfp4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
DRAFT_SAMPLE="${DRAFT_SAMPLE:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# speculative-config: add draft_sample_method only when requested (greedy omits it,
# matching the 27B serve_prob.sh vs default split)
SAMPLE_FIELD=""
[[ -n "$DRAFT_SAMPLE" ]] && SAMPLE_FIELD=",\"draft_sample_method\":\"$DRAFT_SAMPLE\""
SPEC="{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$K,\"attention_backend\":\"flash_attn\"$SAMPLE_FIELD}"

echo "[serve] target=$TARGET draft=$DRAFT K=$K sample='${DRAFT_SAMPLE:-greedy}' port=$PORT gpu=$CUDA_VISIBLE_DEVICES cache=${VLLM_CACHE_ROOT:-default}" >&2

exec .venv-vllm/bin/vllm serve "$TARGET" \
  --port "$PORT" --served-model-name "$MODEL_NAME" \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --kv-cache-dtype bfloat16 \
  --speculative-config "$SPEC"
