#!/usr/bin/env bash
# Start MemServe API on the GPU host.
#
# Usage:
#   bash remote/server/start_server.sh              # simulate (no GPU)
#   bash remote/server/start_server.sh --real       # real vLLM
#   MEMSERVE_MODEL=/path/to/model bash remote/server/start_server.sh --real
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEMSERVE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${MEMSERVE_ROOT}"

if [ -f "${MEMSERVE_ROOT}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${MEMSERVE_ROOT}/.env"
  set +a
fi

if command -v conda &>/dev/null; then
  if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    :
  elif conda env list 2>/dev/null | grep -qE '^\s*oragent\s'; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate oragent
  fi
fi

exec python remote/server/start_server.py "$@"
