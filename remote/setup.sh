#!/usr/bin/env bash
# Set up the remote client environment (machine without GPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEMSERVE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${MEMSERVE_ROOT}"

python3 -m venv "${MEMSERVE_ROOT}/.venv-remote"
# shellcheck disable=SC1091
source "${MEMSERVE_ROOT}/.venv-remote/bin/activate"

pip install -U pip
pip install -r remote/requirements.txt
# Install memserve package without vLLM (data + experiments modules only)
pip install -e .

echo ""
echo "Remote client ready. Configure environment:"
echo "  cp remote/config.example.env .env   # edit MEMSERVE_API_URL and MEMSERVE_DATA"
echo ""
echo "Run Exp4:"
echo "  source .venv-remote/bin/activate"
echo "  export MEMSERVE_API_URL=http://<gpu-host>:8000"
echo "  python remote/client/run_exp4.py"
