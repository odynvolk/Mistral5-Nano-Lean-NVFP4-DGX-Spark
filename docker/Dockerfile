# Mistral 5 Nano (NemoChonk 95B-A7B) on DGX Spark (GB10, sm_121): Mistral's vLLM fork + my SM121 patches.
ARG BASE_IMAGE=lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf
FROM ${BASE_IMAGE}
ENV VIRTUAL_ENV=/opt/sglang PATH=/opt/sglang/bin:$PATH
# The aarch64 precompiled vLLM wheel pinned by Mistral's model card.
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
COPY engine/requirements /tmp/nemochonk-requirements
RUN uv pip install --python /opt/sglang/bin/python \
      --index https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
      'torch==2.14.0+cu132' 'torchvision==0.29.2' 'torchaudio==2.11.1' \
 && uv pip install --python /opt/sglang/bin/python \
      -r /tmp/nemochonk-requirements/cuda.txt \
      "https://wheels.vllm.ai/${WHEEL_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl"
# Mistral's fork (Python sources) with my patches, laid over the wheel.
COPY engine/vllm /tmp/fork-vllm
RUN cp -a /tmp/fork-vllm/. "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/" \
 && rm -rf /tmp/fork-vllm
# FlashInfer CUTLASS NVFP4 fused MoE for sm_121a, with Mistral's clamped squared-ReLU activation added.
COPY scripts/patch-flashinfer.py /tmp/patch-flashinfer.py
ENV CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.1 FLASHINFER_CUDA_ARCH_LIST=12.1a MAX_JOBS=2
RUN python /tmp/patch-flashinfer.py \
 && python -c 'from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module; gen_cutlass_fused_moe_sm120_module().build(verbose=False)'
# b12x static MoE kernel (decode steps of 1-8 tokens) with the same clamped activation.
COPY scripts/patch-flashinfer-b12x.py /tmp/patch-flashinfer-b12x.py
RUN python /tmp/patch-flashinfer-b12x.py
# 2-bit screen + exact FP8 rescore for the output head (the screening weights are built at first start).
COPY q2head /tmp/q2head
RUN dest="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nemo_q2_head" \
 && mkdir -p "$dest" && cp /tmp/q2head/*.py "$dest/" \
 && "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_121a -shared -Xcompiler -fPIC /tmp/q2head/screen.cu -o "$dest/screen.so" \
 && rm -rf /tmp/q2head
# My sparse 4-bit expert kernel (decode steps of 1-16 tokens).
COPY moe4 /tmp/moe4
RUN dest="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nemo_moe4" \
 && mkdir -p "$dest" && cp /tmp/moe4/__init__.py "$dest/" \
 && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /tmp/moe4/moe4.cu -o "$dest/libnemo_moe4.so" \
 && rm -rf /tmp/moe4
# Custom sm_121a GDP decode recurrence + RMSNormGated, sparse column-major NVFP4 w2, and non-overlapped dense NVFP4 GEMV.
COPY gdp_cuda /tmp/gdp_cuda
COPY sparse_w2 /tmp/sparse_w2
COPY dense_nvfp4 /tmp/dense_nvfp4
RUN purelib="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && mkdir -p "$purelib/nemo_gdp_cuda" "$purelib/nemo_sparse_w2" "$purelib/nemo_dense_nvfp4" \
 && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /tmp/gdp_cuda/nemo_gdp_cuda.cu -o "$purelib/nemo_gdp_cuda/libnemo_gdp_cuda.so" \
 && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /tmp/sparse_w2/sparse_w2.cu -o "$purelib/nemo_sparse_w2/libsparse_w2.so" \
 && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /tmp/dense_nvfp4/nemo_dense_nvfp4.cu -o "$purelib/nemo_dense_nvfp4/libnemo_dense_nvfp4.so" \
 && rm -rf /tmp/gdp_cuda /tmp/sparse_w2 /tmp/dense_nvfp4
COPY tuning/fp4-modules.json tuning/draft-vocab-lean.json tuning/draft-vocab-lean32k.json /tuning/
WORKDIR /engine
ENTRYPOINT ["python", "-m", "vllm.entrypoints.cli.main"]
