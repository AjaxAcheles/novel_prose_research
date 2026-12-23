#!/usr/bin/env bash
set -euo pipefail
exec systemd-run --user --unit=prose-ollama --collect \
    --setenv=OLLAMA_MAX_LOADED_MODELS=1 --setenv=OLLAMA_NUM_PARALLEL=1 \
    --setenv=OLLAMA_NO_CLOUD=1 --setenv=OLLAMA_NOPRUNE=1 \
    --setenv=OLLAMA_HOST=127.0.0.1:11434 "$(command -v ollama)" serve
