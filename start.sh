#!/usr/bin/env bash
# Serves Mistral 5 Nano Lean from my NVFP4 checkpoint on one DGX Spark.
# Defaults = my production setup: my sparse 4-bit expert kernel (trunk + MTP layer 40) running beside the rest of the layer, NVFP4 trunk, FP8 output head with 2-bit screen, b12x decode MoE,
# FlashInfer autotune, MTP depth 2 for 1-2 users / 1 for 3-4 users with fast 49K-vocab draft sampling + greedy Hybrid GPU Suffix, fused GDP kernels and adaptive top-k experts (5-10, 87% mass), 1M context, 4 users.
set -euo pipefail
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Lean-NVFP4}
STATE_DIR=${STATE_DIR:-$PWD/state}   # holds the generated 2-bit head screen (~250 MB) and the autotune results
IMAGE=${IMAGE:-nemochonk-spark:nvfp4}
NAME=${NAME:-nemochonk-lean}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-nemochonk}
PORT=${PORT:-8000}
HOST=${HOST:-127.0.0.1}
SPARSE_EXPERTS=${SPARSE_EXPERTS:-1} # 1 = my sparse 4-bit expert kernel for decode steps of 1-16 tokens, 0 = FlashInfer's kernels
OVERLAP=${OVERLAP:-1}         # 1 = run the sparse experts beside the rest of the layer when decoding (needs SPARSE_EXPERTS=1), 0 = one after the other
KEEP_ROWS=${KEEP_ROWS:-14}     # layers (0-28) that keep prompt-ready expert weights in memory: faster prompts, ~0.8 GB less chat cache each
TRUNK=${TRUNK:-nvfp4}        # nvfp4 (fastest) | mixed (ten blocks stay FP8) | fp8 (closest to the original)
FP8_HEAD=${FP8_HEAD:-1}      # 1 = 8-bit output head (FP32 logits kept), 0 = BF16 head
Q2_HEAD=${Q2_HEAD:-1}        # 1 = 2-bit screen + exact FP8 rescore of the head when decoding (needs FP8_HEAD=1)
B12X=${B12X:-1}              # 1 = b12x MoE kernel for decode steps of 1-8 tokens
MTP=${MTP:-2}                # draft tokens per step for 1-2 users (drops to 1 at 3-4 users when MTP=2), 0 = off
DRAFTER=${DRAFTER-$MODEL_DIR/drafter/drafter5.safetensors} # retrained Lean MTP drafter (145 MB in the HF repo), "" = stock drafter
MTP_NVFP4=${MTP_NVFP4:-1}    # 1 = quantize MTP layer 40 dense linears to NVFP4 (lossless)
DRAFT_VOCAB=${DRAFT_VOCAB:-1} # 1 = drafter scores the 32K Lean-specific token list in NVFP4 (99.5% coverage, output unchanged)
DRAFT_HEAD_NVFP4=${DRAFT_HEAD_NVFP4:-1} # 1 = NVFP4 reduced draft head (2.75x faster than 49K FP8, lossless)
DRAFT_SAMPLING=${DRAFT_SAMPLING:-probabilistic} # probabilistic = sample the draft token, greedy = always its top token
FAST_DRAFT_SAMPLE=${FAST_DRAFT_SAMPLE:-1} # 1 = run Gumbel sampling on the 49K subset and scatter stochastic logits sparsely
SUFFIX_HYBRID=${SUFFIX_HYBRID:-1} # 1 = GPU Suffix speculator overrides greedy (temp=0) drafts when a strong match is found (num_reqs <= 2)
AUTOTUNE=${AUTOTUNE:-1}      # 1 = time FlashInfer's kernel variants at first start and keep the fastest
GDP_FAST=${GDP_FAST:-1}      # 1 = fused GDP decode/prefill kernels, parser cache, MTP prefill row skip
GDP_CUDA=${GDP_CUDA:-1}      # 1 = sm_121a warp-per-row GDP decode recurrence + 19-reg RMSNormGated (bit-exact, 2x faster GDP)
SPARSE_W2=${SPARSE_W2:-1}    # 1 = sm_121a sparse column-major NVFP4 w2 kernel for M<=6 (2x lower quant error than CUTLASS W4A4)
DENSE_NVFP4=${DENSE_NVFP4:-1} # 1 = sm_121a BF16-in NVFP4 GEMV on non-overlapped layers for M<=6 (2x lower quant error)
TOPK=${TOPK:-adaptive}       # adaptive = 5-10 experts per token (87% of routing weight), full = always 10
TOPK_MIN=${TOPK_MIN:-5}
TOPK_CUM_MASS=${TOPK_CUM_MASS:-0.87}
CONTEXT=${CONTEXT:-1048576}
MEMORY=${MEMORY:-0.75}
PREFILL_CHUNK=${PREFILL_CHUNK:-8192} # prompt tokens per step
SEQS=${SEQS:-4}
CHAT_CACHE=${CHAT_CACHE:-1}  # 1 = keep resume points in long chats, so the next agent step reads only what is new
q2_file="$STATE_DIR/q2-head-g64-v1.pt"
extra=(-e NEMO_B12X_DECODE="$B12X")
if [[ $SPARSE_EXPERTS == 1 ]]; then extra+=(-e NEMO_MOE4=1 -e "NEMO_MOE4_MTP=${NEMO_MOE4_MTP-1}" -e "NEMO_MTP_NVFP4=$MTP_NVFP4" -e NEMO_KEEP_ROWS="$KEEP_ROWS" -e NEMO_MEMORY_CAP="$(awk "BEGIN{print $MEMORY + 0.08}")" -e NEMO_OVERLAP="$OVERLAP" -e NEMO_OVERLAP_PRIORITY=experts); fi
case $TRUNK in   # the list says which trunk linears run in NVFP4; mounted so changing it needs no rebuild
  nvfp4) fp4_list=fp4-modules.json ;;
  mixed) fp4_list=fp4-modules-mixed.json; TRUNK=nvfp4 ;;
  fp8)   fp4_list= ;;
  *) echo "TRUNK must be nvfp4, mixed or fp8" >&2; exit 1 ;;
esac
if [[ -n $fp4_list ]]; then extra+=(-v "$PWD/tuning/$fp4_list:/tuning/fp4-modules.json:ro"); fi
if [[ $Q2_HEAD == 1 && $FP8_HEAD == 1 ]]; then
  if [[ ! -s $q2_file ]]; then
    echo "building the 2-bit head screen in $STATE_DIR (one time, ~1-2 minutes)"
    mkdir -p "$STATE_DIR"
    docker run --rm --gpus all --ipc host -v "$MODEL_DIR:/model:ro" -v "$STATE_DIR:/out" \
      -w /opt/sglang/lib/python3.12/site-packages/nemo_q2_head --entrypoint python "$IMAGE" \
      make_q2_head.py /model /out/q2-head-g64-v1.pt
  fi
  extra+=(-e NEMO_Q2_HEAD=1 -e NEMO_Q2_MARGIN=10 -v "$q2_file:/tuning/q2-head-g64-v1.pt:ro")
fi
if [[ $GDP_FAST == 1 ]]; then
  extra+=(-e VLLM_ML5_FAST_GDP_DECODE=1 -e VLLM_ML5_GDP_DECODE_FUSE_GATES=1 -e VLLM_ML5_GDP_PREFILL_PACK_QK=1
          -e VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT=1 -e VLLM_ML5_GDP_PREFILL_FUSE=1 -e VLLM_ML5_GDP_PREFILL_ZERO_COPY=1
          -e VLLM_ML5_GDP_PREFILL_CONV_PACK=1 -e VLLM_PARSER_DROP_INFO_CACHE=1 -e VLLM_ML5_MTP_SLICE_ROWS=1)
fi
if [[ $GDP_CUDA == 1 ]]; then
  extra+=(-e NEMO_GDP_CUDA=1)
fi
if [[ $SPARSE_W2 == 1 ]]; then
  extra+=(-e NEMO_SPARSE_W2=1 -e "NEMO_SPARSE_W2_CUT=${NEMO_SPARSE_W2_CUT-0.001}" -e "NEMO_SPARSE_W2_MAX_M=${NEMO_SPARSE_W2_MAX_M-6}")
fi
if [[ $DENSE_NVFP4 == 1 ]]; then
  extra+=(-e NEMO_DENSE_NVFP4=1 -e "NEMO_DENSE_NVFP4_MAX_M=${NEMO_DENSE_NVFP4_MAX_M-6}")
fi
if [[ $TOPK == adaptive ]]; then
  extra+=(-e VLLM_ML5_MOE_ADAPTIVE_TOPK=1 -e VLLM_ML5_MOE_TOPK_MIN="$TOPK_MIN" -e VLLM_ML5_MOE_TOPK_CUM_MASS="$TOPK_CUM_MASS"
          -e VLLM_ML5_MOE_ADAPTIVE_EXCLUDE_LAYERS=0,1,27)
fi
tune=()
if [[ $AUTOTUNE == 1 ]]; then   # results are saved, so restarts reuse the same choices
  mkdir -p "$STATE_DIR/autotune"
  extra+=(-v "$STATE_DIR/autotune:/autotune-cache" -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/autotune-cache)
  tune=(--enable-flashinfer-autotune)
fi
case $DRAFT_SAMPLING in
  probabilistic|greedy) ;;
  *) echo "DRAFT_SAMPLING must be probabilistic or greedy" >&2; exit 1 ;;
esac
cache=()
if [[ $CHAT_CACHE == 1 ]]; then cache=(--prefix-cache-retention-interval None --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint); fi
spec=()
if [[ $MTP != 0 ]]; then
  if [[ $MTP == 2 && $SEQS -gt 2 ]]; then
    spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"num_speculative_tokens_per_batch_size\":[[1,2,2],[3,$SEQS,1]],\"draft_sample_method\":\"$DRAFT_SAMPLING\"}")
  else
    spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"draft_sample_method\":\"$DRAFT_SAMPLING\"}")
  fi
  if [[ -n $DRAFTER ]]; then
    if [[ -f $DRAFTER ]]; then
      extra+=(-v "$DRAFTER:/drafter/drafter.safetensors:ro" -e NEMO_DRAFTER=/drafter/drafter.safetensors)
    else
      echo "note: retrained drafter not found at $DRAFTER (using stock drafter)." >&2
      echo "      fetch it (145 MB): hf download sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4 drafter/drafter5.safetensors --local-dir \"$MODEL_DIR\"" >&2
    fi
  fi
  if [[ $DRAFT_VOCAB == 1 ]]; then
    extra+=(-e NEMO_DRAFT_VOCAB=/tuning/draft-vocab-lean32k.json -e NEMO_FAST_DRAFT_SAMPLE="$FAST_DRAFT_SAMPLE" -e NEMO_DRAFT_HEAD_NVFP4="$DRAFT_HEAD_NVFP4" -e NEMO_DRAFT_HEAD_AMAX=32.0)
  fi
  if [[ $SUFFIX_HYBRID == 1 ]]; then
    extra+=(-e NEMO_SUFFIX_HYBRID=1 -e NEMO_SUFFIX_LOCAL_MIN_BUCKET=3 -e NEMO_SUFFIX_CORPUS_MIN_BUCKET=5 -e NEMO_SUFFIX_MAX_REQS=2)
  fi
fi
docker run -d --name "$NAME" --restart unless-stopped --gpus all --ipc host --oom-score-adj 900 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e NEMO_TRUNK="$TRUNK" -e NEMO_FP8_HEAD="$FP8_HEAD" -e NEMO_CALIBRATE=0 "${extra[@]}" \
  -p "$HOST:$PORT:8000" -v "$MODEL_DIR:/model:ro" \
  "$IMAGE" serve /model --host 0.0.0.0 --port 8000 --served-model-name "$SERVED_MODEL_NAME" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend flashinfer_cutlass --dtype bfloat16 --max-num-seqs "$SEQS" --enable-prompt-tokens-details \
  --max-num-batched-tokens "$PREFILL_CHUNK" --max-model-len "$CONTEXT" --gpu-memory-utilization "$MEMORY" \
  --mm-encoder-attn-backend TORCH_SDPA "${tune[@]}" "${cache[@]}" "${spec[@]}" "$@"
echo "started $NAME on $HOST:$PORT; first start takes ~5-10 minutes (load, JIT, CUDA graphs): docker logs -f $NAME"
