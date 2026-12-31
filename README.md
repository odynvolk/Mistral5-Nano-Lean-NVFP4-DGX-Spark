# Mistral 5 Nano Lean on One DGX Spark: 126.3 tok/s single (code), 243.9 tok/s at 4 (~60% fewer tokens)

Mistral 5 Nano is a strong model that thinks for a long time before it answers. **Mistral 5 Nano Lean gives the same kind of answers with much less thinking**, so jobs finish sooner at the same tok/s. This is the recipe I run every day on one NVIDIA DGX Spark (GB10), with the full 1M-token context, vision, tool calling and 4 users.

Weights: [sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4)

**The shorter thinking comes from [detectivevoke's Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise).** They did the training. I blended it in at 75% strength, put it into my NVFP4 build and made it fast on the Spark.

> **Update, 30 December 2026: please pull and run `./build.sh` again.** Three new `sm_121a` CUDA kernels (`nemo_gdp_cuda`, `nemo_sparse_w2`, and non-overlapped `nemo_dense_nvfp4`) stack on top of `moe4` v2, pushing single-user decode to **126.3 tok/s on code edits** (`18.3–18.4 ms/step`, **115.3 tok/s** code from scratch, **114.9 tok/s** prose, up to **139.2 tok/s** on structured JSON), **238.7–243.9 tok/s** aggregate at 4 users, and **101 tok/s effective** on real 31K-token multi-turn agent coding (97.1% GPU utilization in `torch.profiler`). Big thanks to [@pos-ei-don](https://github.com/pos-ei-don) for extending `moe4` to 16 tokens per step (up to 8 concurrent users)! The retrained Lean MTP drafter (`drafter/drafter5.safetensors`, 145 MB) is published in the Hugging Face repo—existing users can fetch just that file with `hf download sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4 drafter/drafter5.safetensors --local-dir ~/models/NemoChonk-Nano-95B-A7B-Lean-NVFP4`.

## Less thinking

Same questions at temperature 0 with `reasoning_effort: high`, one run each on my Spark (original on 23 December 2026, Lean on 25 December):

| | Original | Lean | Tokens used |
| --- | ---: | ---: | ---: |
| HumanEval (164 coding tasks) | 159 right, 218,771 tokens | **160 right**, 79,339 tokens | **−64%** |
| GSM8K (60 maths questions) | 59 right, 16,027 tokens | 59 right, 6,706 tokens | **−58%** |
| Tool calls (64) | not run | 64 right, 2,054 tokens | |

**Don't be fooled by the tok/s number.** Lean writes at about the same tok/s as the original, but it needs about 60% fewer tokens to finish. In these tests that works out to **answers about 2.4 times sooner on maths and 2.8 times on coding** (writing time only, worked out from the token counts; reading the prompt takes the same time).

**Quality looks level with the original in these tests.** One extra coding task right is well within chance, so I wouldn't call it better. These Lean scores are from after the 25 December engine fix. Before it, Lean got 156 coding tasks right with 90,268 tokens. The original ran before the fix and might gain a little from it too. I haven't compared the two on harder tests. Raw results: [after the fix](results/thinking-20261225-fixed.jsonl), [before it, with the original](results/thinking-20261225.jsonl).

**Why 75% and not 100%?** At full strength it thinks even less, but it got careless on longer coding jobs. On my 9 multi-step coding jobs with hidden checks, two runs each:

| Strength | Jobs fully right | Tokens |
| --- | ---: | ---: |
| 100% | 16 / 18 | 191K |
| **75% (this release)** | **18 / 18** | 231K |

I haven't run the original model on those jobs.

## Speed

Peak decode tok/s on one DGX Spark (512 output tokens):

| Workload | Peak decode speed |
| --- | ---: |
| **One user — code (edits)** | **126.3 tok/s** (`τ = 2.32`, `18.3–18.4 ms/step`) |
| **One user — structured JSON** | **139.2 tok/s** (`τ = 2.63`, `18.97 ms/step`) |
| **One user — code (from scratch)** | **115.3 tok/s** |
| **One user — prose** | **114.9 tok/s** |
| **4 users, total — prose** | **243.9 tok/s** |
| **4 users, total — code** | **238.7 tok/s** |
| **Real multi-turn coding agent (31K tok / 22 turns)** | **101 tok/s effective** |

Measured on 30 December 2026 on one DGX Spark (earlier `moe4` v2 baseline: [raw](results/bench-moe4v2-20261229.jsonl), [NVFP4 drafter](results/bench-mtp-nvfp4-20261229.jsonl)). For one user, the first token arrives in about 0.13 s on a short prompt. Everything in this run—`moe4` v2 (up to 16 tokens / 8 users), `nemo_gdp_cuda`, `nemo_sparse_w2`, `nemo_dense_nvfp4`, the retrained Lean drafter ([`drafter/drafter5.safetensors`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4/blob/main/drafter/drafter5.safetensors), 145 MB), the NVFP4 drafter + 32K Lean vocab, the 2-ahead / 1-ahead batch schedule, Hybrid GPU Suffix, and the 5-expert adaptive floor—is included in this recipe and enabled by default in [`start.sh`](start.sh).

### Custom `sm_121a` CUDA kernels (30 December 2026)

Added on 30 December 2026 ([`gdp_cuda/nemo_gdp_cuda.cu`](gdp_cuda/nemo_gdp_cuda.cu), [`sparse_w2/sparse_w2.cu`](sparse_w2/sparse_w2.cu), [`dense_nvfp4/nemo_dense_nvfp4.cu`](dense_nvfp4/nemo_dense_nvfp4.cu), [`patches/gdp-cuda.diff`](patches/gdp-cuda.diff), and [`patches/nvfp4-decode-kernels.diff`](patches/nvfp4-decode-kernels.diff)):

- **Fused `sm_121a` GDP decode recurrence + `RMSNormGated` (`GDP_CUDA=1`, bit-exact lossless).** Replaces FLA's 32× `RMSNormGated` (`0.46 ms → 0.031 ms`, 15× faster via a 19-register CUDA custom op with zero graph breaks) and Triton's GDP recurrence with a warp-per-row `float4` streaming kernel (`gdp_rec_w4r4`, 0 spills, 0 barriers, ~200 GB/s sustained). Cuts 32 cold-DRAM GDP layers in half (`1.26 ms → 0.62 ms` at `c1`) at bit-exact accuracy (`cos = 1.000000`, `maxdiff = 0.0000`).
- **Sparse column-major NVFP4 `w2` kernel (`SPARSE_W2=1`, 2× lower quantization error).** Exploits `clamped_relu2` activation sparsity across all 33 `w2` layers (`4×` dense `mlp.w2` + `28×` `shared_experts.w2` + MTP layer 40; only 41% active at `M=1` and 59% at `M=3`). Streams active columns in `BATCH=4` with cached E4M3 scales (`cos = 0.9955` vs FlashInfer CUTLASS W4A4's `0.9914`) for `1 <= M <= 6`, falling back to FlashInfer CUTLASS for `M >= 7` and prefill.
- **Non-overlapped BF16→NVFP4 `sm_121a` GEMV (`DENSE_NVFP4=1`, 2× lower quantization error).** Runs a zero-spill half-warp `128B` coalesced NVFP4 GEMV (reusing `layer.weight` in place, ~22 MB extra for unswizzled scales, `cos = 0.9955` vs `0.9911`) on the 68 non-overlapped layers (`28× routed_expert_down_proj`, `28× routed_expert_up_proj`, `6×` MTP layer 40, `6×` dense `layers.0/1`), while leaving `wqkv_gate` and `shared.w1` on FlashInfer Tensor Cores so `NEMO_OVERLAP` side-stream overlap with `nemo_moe4` stays at full efficiency.

### Fast drafter, Hybrid Suffix, and 5-expert floor

Added on 29 December 2026 ([`moe4/moe4.cu`](moe4/moe4.cu), [`patches/tuned-drafter.diff`](patches/tuned-drafter.diff), [`patches/mtp-fast-hybrid.diff`](patches/mtp-fast-hybrid.diff), and updated [`start.sh`](start.sh)):

- **Zero-spill `moe4` v2 sparse 4-bit expert kernel (`moe4/moe4.cu`, bit-exact lossless).** Eliminates `float out[P][32]` local-memory stack frames (512–896 B → 128 B, and 0 B / 64 regs for `P=1`) by accumulating active 32-column `W2` groups directly into shared-memory `sum`, and fuses `plan` + `prepare` into a single `192`-thread launch per layer. Bit-exact (`cos = 1.000000`) against v1, pushing 4-user aggregate from `231.4 → 243.0 tok/s` (+5.0%), `code c4` to `233.6 tok/s`, `json_struct` to `134.4 tok/s`, and `code_edit` to `117.9 tok/s` (`18.9 ms/step`).

- **Retrained Lean MTP drafter (`DRAFTER`, 145 MB, lossless).** Fine-tuned on Lean's own generations and published at [`drafter/drafter5.safetensors`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4/blob/main/drafter/drafter5.safetensors). Loaded automatically by `start.sh` when present in `MODEL_DIR` (`DRAFTER=""` reverts to the stock drafter).

- **NVFP4 MTP layer 40 + NVFP4 32K Lean draft head (`NEMO_MTP_NVFP4=1`, `NEMO_DRAFT_HEAD_NVFP4=1`, lossless).** Quantizes all 7 MTP layer 40 dense linears (`eagle_linear`, `qkv_proj`, `o_proj`, `routed_expert_{down,up}_proj`, `shared_experts.{w1,w2}`) and the reduced draft LM head from FP8 to NVFP4 (`cos = 0.9907`), paired with a Lean-specific 32,768-token draft vocab ([`tuning/draft-vocab-lean32k.json`](tuning/draft-vocab-lean32k.json), 99.53% coverage of 2.75M Lean output tokens vs. 97.86% for the old 49K list). Cuts draft-head latency from `663 µs` to `241 µs` per draft step (`2.75×` faster) and shaves **`1.39 ms/step`** (`20.61 ms → 19.22 ms`, **+7.1%** lossless on identical `τ = 2.216`).
- **Sparse 4-bit experts on the MTP drafter (`NEMO_MOE4_MTP=1`, lossless).** Attaches `model.layers.40.mlp.experts` to `nemo_moe4` instead of dense `B12xMoEWrapper` (passes self-check at **0.9969 cosine**).
- **Fast 32K/49K draft sampling + active greedy Hybrid GPU Suffix (`NEMO_FAST_DRAFT_SAMPLE=1`, `SUFFIX_HYBRID=1`, lossless).** Under `draft_sample_method: "probabilistic"`, sampling now runs directly on the reduced subset with a sparse Triton scatter that only writes `draft_logits` for `temperature > 0` rows, and Hybrid GPU Suffix activates on greedy (`temperature == 0`) rows for `1–2` users while skipping its scan at `3–4` users (`NEMO_SUFFIX_MAX_REQS=2`).
- **2 words ahead for 1–2 users, 1 word ahead for 3–4 users (`MTP=2`).** Keeps single- and two-user decode fast without hurting 4-user throughput.
- **Tighter adaptive MoE floor (`TOPK_MIN=5`, `TOPK_CUM_MASS=0.87`, excluding layers `0,1,27`).** Lowered from `6` / `0.90`. Verified with **10/10** on an executable coding/math/JSON/tool quality gate, **4/4** on `eval/checks.py smoke` (math, code, tool call, vision), and `eval/checks.py context`. Set `TOPK_MIN=6 TOPK_CUM_MASS=0.90` in `start.sh` if you prefer the earlier conservative setting.

Previous baseline (26 December 2026, averages of 6 runs, [raw](results/bench-router-20261226.jsonl)): 98.9 code / 99.4 prose single user, 222.7 code / 221.6 prose at 4 users.

### Prompt reading

Cold prompts, one user, medians of 3:

| Prompt | First version | Now |
| --- | ---: | ---: |
| ~19K tokens | 4,679 tok/s | **5,088 tok/s** |
| ~35K tokens | 4,648 tok/s | **5,002 tok/s** |

The prompt changes left decode speed the same: 89.6 / 90.0 for one user and 205.5 / 200.1 for 4 users, medians of 3 ([raw](results/bench-prompt-reading-20261225.jsonl)).

- **The bug.** With `TOPK=adaptive`, some tokens use fewer than 10 experts. My patch pointed each unused slot at the token's top expert with weight zero, which should have added nothing. When I compared the outputs, it had changed up to about 4% of a prompt's tokens in some layers. Unused slots are now left out completely. In the layers I checked, the new output is as close or closer to my more exact decode kernel.
- **Quality.** I reran the same tests after the fix: coding went from 156 to 160 of 164, and maths and tool calls stayed the same. That's one run each, so part of it could be luck.
- **Faster router.** The fork doesn't recognise the Spark's chip here and picks a slow FP32 routine. Prompts now use the tensor cores.
- **Less rebuilding.** 14 of the 28 expert layers keep their prompt-ready weights in memory (`KEEP_ROWS=14`). This costs about 2M tokens of chat cache.

### Drafter fix

The built-in drafter guesses the next token and the main model checks it. In Mistral's vLLM fork, the drafter saves a value for its experts, and the next line overwrites it before it's used. The experts then work from the wrong numbers, and the drafter guesses worse. The main model still checks every guess, so this cost speed, not quality.

| Same evening, same Spark | Before (2 runs) | After (median of 3) |
| --- | ---: | ---: |
| Guesses that were right | 61.0% | **67.1%** |
| One user, code | 95.9, 90.0 | **95.8** |
| One user, prose | 90.5, 91.9 | **93.9** |
| 4 users, code | 203.6, 206.3 | **213.7** |
| 4 users, prose | 167.1, 203.0 | **213.9** |

Raw: [before](results/bench-before-drafter-fix-20261225.jsonl), [after](results/bench-drafter-fix-20261225.jsonl). I ran into this while building a training copy of the drafter, then found that **[gitbisector](https://github.com/gitbisector) had already found and fixed it in vLLM** ([#75718](https://github.com/vllm-project/vllm/pull/75718), merged 22 December). The fork this recipe builds from doesn't have the fix yet, so [`patches/drafter-shortcut.diff`](patches/drafter-shortcut.diff) adds it.

### Faster expert router

For every token, a small router picks the experts. The fork doesn't recognise the Spark's chip and used a slow FP32 routine for it. Prompts moved to a faster one on 25 December, and now written tokens use one too ([`patches/decode-router.diff`](patches/decode-router.diff)).

| Time per decode step | Before | After |
| --- | ---: | ---: |
| One user | 17.9 ms | **17.4 ms** |
| 4 users | 35.1 ms | **34.3 ms** |

I restarted the server for each version (before, after, before, after) and took 8 readings each time. For one user, all 16 new readings beat all 16 old ones. With 4 users the readings overlap, so treat that gain as approximate. This timing is a better guide than tok/s, which also moves with how well the drafter guesses. The tok/s averages went up by 3–5% ([before](results/bench-before-router-20261226.jsonl)), and part of that is probably luck.

The new routine rounds a little differently, so long answers can come out worded differently. I haven't rerun the quality tests since this change.

The next step of a ~16K-token agent chat, with about 1,200 new tokens, starts in about 0.45 s, because only the new part is read.

## Install

You need a DGX Spark with Docker and the NVIDIA runtime, about 70 GB for the weights and about 50 GB for the image.

```bash
git clone https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark.git
cd Mistral5-Nano-Lean-NVFP4-DGX-Spark
hf download sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4 --local-dir ~/models/NemoChonk-Nano-95B-A7B-Lean-NVFP4
./build.sh      # builds the image from public sources (~20-30 min)
./start.sh      # port 8000 on localhost, model name "nemochonk"
```

The first start takes about 5–10 minutes. Check it with `NANO_URL=http://127.0.0.1:8000 python3 eval/checks.py smoke`. If you override `SERVED_MODEL_NAME`, pass the same value to the check.

**Already running my [Mistral 5 Nano recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)?** The engine is the same. You still need to run `./build.sh` here once, because the drafter's word list is new; most of it comes from Docker's cache.

I assembled this repo from the setup I run in production. I haven't yet built it from an empty machine, so please open an issue if a step fails.

## What's different from my first Mistral recipe

- **Lean weights.**
- **Long chats resume properly.** The engine now keeps resume points inside a chat, not only at the end of a prompt (`CHAT_CACHE=1`). The next agent step went from 0.56 s to 0.45 s. Changing the tools or the system prompt still means a full re-read.
- **A drafter word list that fits Lean.** Lean uses slightly different words, and the old 32K list missed 9% of them. The new one has 49,280. The main model still checks every word, so the output doesn't change.
- **More free memory.** `MEMORY` is 0.75 instead of 0.83. With `KEEP_ROWS=14`, that leaves about 2.7M tokens of chat cache (4.7M with `KEEP_ROWS=0`).

Everything else is the same engine: my sparse 4-bit expert kernel, an NVFP4 trunk, an 8-bit head with a 2-bit screen, and MTP depth 1. The [first recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) explains each part, with speed and quality tables.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `CHAT_CACHE` | `1` | resume points inside long chats, `0` = engine default |
| `MEMORY` | `0.75` | share of the Spark's memory for the engine |
| `KEEP_ROWS` | `14` | expert layers (0–28) kept ready for prompts; `0` = about 2M more tokens of chat cache, about 5% slower prompts |
| `CONTEXT` | `1048576` | longest prompt plus answer |
| `SEQS` | `4` | users at the same time |
| `DRAFT_VOCAB` | `1` | 32K Lean drafter list in NVFP4 with fast subset sampling, `0` = full vocabulary |
| `DRAFTER` | `$MODEL_DIR/drafter/drafter5.safetensors` | retrained Lean MTP drafter (145 MB), `""` = stock drafter |
| `MTP_NVFP4` | `1` | quantize MTP layer 40 dense linears to NVFP4, `0` = FP8 |
| `SUFFIX_HYBRID` | `1` | GPU Suffix speculator for greedy (`temp=0`) rows at 1–2 users, `0` = off |
| `MTP` | `2` | 2 words ahead for 1–2 users, 1 for 3–4 users; `0` = off |
| `GDP_CUDA` | `1` | `sm_121a` CUDA GDP decode recurrence + `RMSNormGated` (bit-exact, 2× faster GDP), `0` = Triton/FLA |
| `SPARSE_W2` | `1` | `sm_121a` sparse column-major NVFP4 `w2` for `M <= 6`, `0` = FlashInfer CUTLASS |
| `DENSE_NVFP4` | `1` | `sm_121a` BF16-in NVFP4 GEMV for non-overlapped layers (`M <= 6`), `0` = FlashInfer CUTLASS |
| `TOPK` | `adaptive` | 5–10 experts per token (`TOPK_MIN=5`, `TOPK_CUM_MASS=0.87`), `full` = always 10 |
| `TRUNK` | `nvfp4` | `mixed` or `fp8` = closer to the original, slower |
| `SERVED_MODEL_NAME` | `nemochonk` | model name passed to `--served-model-name` and used by `eval/checks.py` |
| `HOST` | `127.0.0.1` | interface for the published port; `0.0.0.0` exposes all interfaces; vLLM keeps `--host 0.0.0.0` inside the container for Docker forwarding |
| `PORT` | `8000` | host port published on `$HOST`; the container server remains on 8000 |
| `NAME` | `nemochonk-lean` | Docker container name; use `SERVED_MODEL_NAME` to change the API model name |
| `MODEL_DIR` | `$HOME/models/NemoChonk-Nano-95B-A7B-Lean-NVFP4` | local checkpoint directory mounted read-only as `/model` |
| `IMAGE` | `nemochonk-spark:nvfp4` | Docker image used for serving |

The rest are at the top of [`start.sh`](start.sh).

## Good to know

- `reasoning_effort` accepts `low`, `high` and `max`. Thinking can't be switched off completely.
- Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`. My thinking and quality tests ran at temperature 0.
- If your agent sends old thinking back with each message, strip `reasoning` and `reasoning_content` first. It bloats the prompt and caused loops for me.
- It's a preview model on a young engine. The longest prompt I've tested is about 60K tokens.

## Credits

- **[detectivevoke](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise)** for the Concise training that makes Lean think less.
- **[Mistral AI](https://mistral.ai)**, with NVIDIA, for Mistral 5 Nano and the [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview).
- **[0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview)** for the GDP kernels, parser cache and adaptive expert count.
- **[gitbisector](https://github.com/gitbisector)** for finding the drafter bug first and [fixing it in vLLM](https://github.com/vllm-project/vllm/pull/75718).
- **[pos-ei-don](https://github.com/pos-ei-don)** — huge thank you for extending the sparse 4-bit expert kernel to 16 tokens per step (up to 8 concurrent users) in [Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark#3](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark/pull/3)!
- [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and [Triton](https://github.com/triton-lang/triton).

My patches and scripts are Apache-2.0 ([`LICENSE`](LICENSE)); third-party notices are in [`NOTICE`](NOTICE). The weights are under the Mistral 5 Ecosystem Open-Weight License. "Model as a Service" businesses, and companies with more than $1B in revenue, need a separate agreement with Mistral.
