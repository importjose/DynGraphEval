#!/usr/bin/env bash
# hpc/setup.sh — one-time environment setup on FAU Athene HPC (login node)
#
# Run once after cloning the repo:
#   bash hpc/setup.sh
#
# Creates a uv-managed virtual environment at .venv/ using Python 3.11
# and installs all project dependencies from pyproject.toml.
# torch + torchvision are installed separately with CUDA 12.1 index.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "[setup] Repo root: $REPO_DIR"

# ── 1. Ensure uv is available ─────────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    echo "[setup] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "[setup] uv $(uv --version)"

# ── 2. Create venv with Python 3.11 ──────────────────────────────────────────
if [[ -x .venv/bin/python ]]; then
    echo "[setup] Reusing existing .venv ($(.venv/bin/python --version))..."
else
    echo "[setup] Creating .venv with Python 3.11..."
    uv venv --clear --python 3.11 .venv
fi

# ── 3. Install locked application dependencies ────────────────────────────────
# DynGraphEval is intentionally non-package; uv installs dependencies without
# registering local top-level packages that would shadow TGB_TPNet's `models`.
echo "[setup] Installing locked project dependencies..."
uv sync --extra train --extra dev

# ── 4. Select the HPC CUDA build of PyTorch ───────────────────────────────────
echo "[setup] Installing torch 2.4.0 (CUDA 12.1)..."
uv pip install \
    torch==2.4.0 \
    torchvision==0.19.0 \
    --index-url https://download.pytorch.org/whl/cu121

# ── 5. Smoke-test ─────────────────────────────────────────────────────────────
echo "[setup] Verifying torch + CUDA..."
.venv/bin/python - <<'EOF'
import torch
print(f"  torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
EOF

echo "[setup] Done. Activate with: source .venv/bin/activate"
