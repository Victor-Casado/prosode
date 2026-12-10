#!/usr/bin/env bash
# Start llama-server for Prosode's llamacpp backend: the 4-bit base model plus every voice
# converted to <adapters-dir>/<voice>/adapter.gguf. Voices load at scale 0; each request picks one.
# Usage: LLAMA_SERVER=/path/to/llama-server engine/llamacpp_serve.sh <base-model.gguf> <adapters-dir>
set -euo pipefail
model=${1:?usage: llamacpp_serve.sh <base-model.gguf> <adapters-dir>}
adapters=${2:?usage: llamacpp_serve.sh <base-model.gguf> <adapters-dir>}

loras=()
for f in "$adapters"/*/adapter.gguf; do
  [ -f "$f" ] && loras+=("$f")
done
lora_args=()
[ ${#loras[@]} -gt 0 ] && lora_args=(--lora "$(IFS=,; echo "${loras[*]}")")

# 6 slots = Prosode's 6 candidates per draft; the context is split across them.
exec "${LLAMA_SERVER:-llama-server}" -m "$model" -ngl 99 -np 6 -c "${CTX:-32768}" \
  --host 127.0.0.1 --port "${PORT:-8080}" --lora-init-without-apply "${lora_args[@]}"
