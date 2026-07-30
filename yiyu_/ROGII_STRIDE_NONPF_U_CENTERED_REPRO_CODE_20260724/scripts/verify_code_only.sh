#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python - "$ROOT" <<'PY'
import ast
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for path in sorted((root / "cv").glob("*.py")):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print("Python syntax audit passed")
PY
python "$ROOT/cv/verify_reproduction.py" \
  --fold-map "$ROOT/OOF/geo_kmeans_5fold.csv"

if find "$ROOT" -type d \( -name __pycache__ -o -name .cache -o -name experiments \) -print -quit | grep -q .; then
  echo "cache/output directory found inside code-only package" >&2
  exit 3
fi

if find "$ROOT" -type f \( \
  -name '*.npy' -o -name '*.npz' -o -name '*.pkl' -o -name '*.joblib' \
  -o -name '*.txt.bin' -o -name '*.ckpt' -o -name '*.pt' -o -name '*.pth' \
  \) -print -quit | grep -q .; then
  echo "model/cache binary found inside code-only package" >&2
  exit 4
fi

echo "code-only package verification passed"
