#!/usr/bin/env bash
# 一键：建环境 -> 单元测试 -> check/bench/train 全跑 -> 结果写到 results/<backend>-<时间>/
#
#   bash run.sh            # 自动判断：有 nvidia-smi 装 CUDA 版 PyTorch，有 rocminfo 装 ROCm 版，否则 CPU 版
#   TORCH_INDEX=https://rocm.nightlies.amd.com/v2/gfx1151/ bash run.sh   # 指定 PyTorch 源（例如 Strix Halo）
#   SKIP_INSTALL=1 bash run.sh   # 已有装好 torch 的 python（RunPod 官方 PyTorch 镜像就是），直接跑
#   SWANLAB_MODE=online bash run.sh   # 先 swanlab login，结果直接上云
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"

PY=${PY:-python3}
SWANLAB_MODE=${SWANLAB_MODE:-local}   # local 不需要账号，swanlab watch 本地看；offline 只能 swanlab sync 上传，watch 看不了

if [[ -z "${SKIP_INSTALL:-}" ]]; then
  if [[ -z "${TORCH_INDEX:-}" ]]; then
    if command -v nvidia-smi >/dev/null; then TORCH_INDEX=https://download.pytorch.org/whl/cu128
    elif command -v rocminfo >/dev/null; then TORCH_INDEX=https://download.pytorch.org/whl/rocm6.4
    else TORCH_INDEX=https://download.pytorch.org/whl/cpu; fi
  fi
  if [[ ! -x .venv/bin/python ]]; then "$PY" -m venv .venv; fi
  PY=.venv/bin/python
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q --index-url "$TORCH_INDEX" torch
  "$PY" -m pip install -q 'swanlab[dashboard,media]' numpy
fi

BACKEND=$("$PY" -c "import torch;print('rocm' if torch.version.hip else ('cuda' if torch.cuda.is_available() else 'cpu'))")
OUT=results/${BACKEND}-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
{ command -v nvidia-smi >/dev/null && nvidia-smi; command -v rocm-smi >/dev/null && rocm-smi --showproductname; } \
  > "$OUT/gpu.txt" 2>&1 || true

"$PY" -m unittest -v test_transformer_ch1.py 2>&1 | tee "$OUT/unittest.log"
"$PY" verify_swanlab.py 2>&1 | grep -E '^(\[swanlab\]|swanlab [0-9])' | tee "$OUT/swanlab_check.log"
"$PY" transformer_ch1.py all --swanlab-mode "$SWANLAB_MODE" --logdir "$OUT/swanlog" \
  --json "$OUT/result.json" ${RUN_TAG:+--tag "$RUN_TAG"} 2>&1 | tee "$OUT/run.log"
for s in 1 2; do
  for pe in "" --no-pe; do
    "$PY" transformer_ch1.py train $pe --seed $s --swanlab-mode "$SWANLAB_MODE" --logdir "$OUT/swanlog" \
      ${RUN_TAG:+--tag "$RUN_TAG"} 2>&1 | grep '^\[train\]' | tee -a "$OUT/seeds.log"
  done
done
echo "结果在 $OUT；本地看曲线：swanlab watch $OUT/swanlog"
