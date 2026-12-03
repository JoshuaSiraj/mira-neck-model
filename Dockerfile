# MCP server image for MedDataOS. The default build is CPU-only torch.
#
#   docker build -t mira-neck-mcp:0.1.1 .
#
# CUDA: pass a base that already has Python 3.10–3.13 and torch 2.5.x, and skip
# the CPU wheel so pip keeps the base image's torch.
#
#   docker build -t mira-neck-mcp:0.1.1-cu124 \
#     --build-arg BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
#     --build-arg TORCH_INDEX_URL= \
#     .

ARG BASE_IMAGE=python:3.11-slim-bookworm
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

# The harness runs an arbitrary uid on a read-only root with HOME=/tmp.
# Keep caches and bytecode off the root filesystem.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp \
    TORCH_HOME=/tmp/torch \
    MPLCONFIGDIR=/tmp \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mira-neck

COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY mira_neck ./mira_neck

# CPU torch is installed before the package so `torch>=2.5,<2.6` does not pull
# a CUDA wheel from PyPI. An empty TORCH_INDEX_URL keeps the base image's torch.
RUN if [ -n "${TORCH_INDEX_URL}" ]; then \
      pip install --no-cache-dir "torch>=2.5,<2.6" --index-url "${TORCH_INDEX_URL}"; \
    fi \
    && pip install --no-cache-dir ".[mcp]" \
    && python -c "import mira_neck, pathlib; weights = pathlib.Path(mira_neck.__file__).resolve().parent / 'weights' / 'necklevel.joe'; assert weights.is_file(), weights" \
    && chmod -R a+rX /opt/mira-neck "$(python -c 'import mira_neck, pathlib; print(pathlib.Path(mira_neck.__file__).resolve().parent.parent)')" \
    && chmod a+rx "$(command -v mira-neck-mcp)"

# cwd must be writable when the root filesystem is read-only. The harness
# mounts a tmpfs on /tmp and the session workspaces at their host path.
# The case folder is not mounted.
WORKDIR /tmp

ENTRYPOINT ["mira-neck-mcp"]
