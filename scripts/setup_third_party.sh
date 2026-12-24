#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP_DIR="${REPO_ROOT}/third_party"
mkdir -p "${TP_DIR}"

# 1. Clone pinned H2-DETR
H2_DIR="${H2_DETR_DIR:-${TP_DIR}/H2-DETR}"
if [[ ! -d "${H2_DIR}/.git" ]]; then
  git clone https://github.com/Intellindust-AI-Lab/H2-DETR.git "${H2_DIR}"
fi
git -C "${H2_DIR}" checkout decdc73

# Idempotent multiprocessing sharing-strategy patch (avoids DataLoader worker segfaults)
TRAIN_PY="${H2_DIR}/train.py"
if ! grep -q "file_system" "${TRAIN_PY}"; then
  python3 - "${TRAIN_PY}" <<'PY'
import sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text()
needle = "import warnings\n"
patch = (
    "import warnings\n"
    "import torch.multiprocessing as mp\n"
    'mp.set_sharing_strategy("file_system")\n'
)
if needle not in text:
    raise RuntimeError(f"Could not find patch anchor '{needle.strip()}' in {p}")
p.write_text(text.replace(needle, patch, 1))
print(f"[PATCHED] {p}")
PY
else
  echo "[SKIP] ${TRAIN_PY} already sets multiprocessing sharing strategy to file_system."
fi

# 2. Clone pinned bop_toolkit
BOP_TK_DIR="${BOP_TOOLKIT_DIR:-${TP_DIR}/bop_toolkit}"
if [[ ! -d "${BOP_TK_DIR}/.git" ]]; then
  git clone https://github.com/thodan/bop_toolkit.git "${BOP_TK_DIR}"
fi
git -C "${BOP_TK_DIR}" checkout de5451f

# 3. Pretrained H2-DETR-X checkpoint reminder
mkdir -p "${H2_DIR}/weights"
cat <<EOF

[DONE] Third-party repositories ready:
  - H2-DETR     : ${H2_DIR} (commit decdc73)
  - bop_toolkit : ${BOP_TK_DIR} (commit de5451f)

Next step:
  Download the pretrained H2-DETR-X checkpoint (h2detr_x.pth) from the official
  Intellindust-AI-Lab/H2-DETR release and place it at:
    ${H2_DIR}/weights/h2detr_x.pth
EOF
