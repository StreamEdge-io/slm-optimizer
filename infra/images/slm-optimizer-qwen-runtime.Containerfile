ARG SLM_OPTIMIZER_BASE_IMAGE=vllm/vllm-openai:v0.21.0
FROM ${SLM_OPTIMIZER_BASE_IMAGE}

ARG SLM_OPTIMIZER_EXTRAS=nas,tracking,benchmarks
ARG SLM_OPTIMIZER_IMAGE_CREATED=unknown
ARG SLM_OPTIMIZER_IMAGE_REVISION=unknown

LABEL org.opencontainers.image.title="slm-optimizer-qwen-runtime" \
      org.opencontainers.image.description="Qwen optimizer runtime image for toaster k3s jobs" \
      org.opencontainers.image.created="${SLM_OPTIMIZER_IMAGE_CREATED}" \
      org.opencontainers.image.revision="${SLM_OPTIMIZER_IMAGE_REVISION}"

WORKDIR /workspace/slm-optimizer
COPY . /workspace/slm-optimizer

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir --ignore-installed "blinker>=1.9" \
    && python3 -m pip install --no-cache-dir -e ".[${SLM_OPTIMIZER_EXTRAS}]"

ENV PYTHONPATH=/workspace/slm-optimizer/src
ENTRYPOINT ["sleep"]
CMD ["infinity"]
