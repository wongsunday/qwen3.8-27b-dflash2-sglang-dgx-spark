ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG SGLANG_REF

USER root
WORKDIR /sgl-workspace

# The base is the latest published ARM64/CUDA 13 nightly preceding the
# DFlash 2 merge. Fetch the immutable public commit archive instead of relying
# on whatever Git credentials/remotes happen to be embedded in the base image.
# Refreshing only the editable Python package reuses the image's already-built
# CUDA/PyTorch/FlashInfer stack.
RUN curl --fail --location --retry 5 \
        "https://codeload.github.com/sgl-project/sglang/tar.gz/${SGLANG_REF}" \
        --output /tmp/sglang.tar.gz \
    && tar --extract --gzip --file /tmp/sglang.tar.gz --directory /tmp \
    && test -f "/tmp/sglang-${SGLANG_REF}/python/pyproject.toml" \
    && rm -rf /sgl-workspace/sglang \
    && mv "/tmp/sglang-${SGLANG_REF}" /sgl-workspace/sglang \
    && rm /tmp/sglang.tar.gz \
    && python3 -m pip install --no-deps -e /sgl-workspace/sglang/python \
    && python3 -c 'from sglang.srt.models.dflash import DFlashDraftModel; print(DFlashDraftModel.__name__)'

ENV SGLANG_BUILD_COMMIT=${SGLANG_REF}
LABEL ai.sglang.build.commit=${SGLANG_REF} \
      ai.sglang.recipe="qwen3.8-27b-bf16-dflash2-dgx-spark"

WORKDIR /sgl-workspace/sglang
