#!/usr/bin/env bash
# 목적: 컨테이너 내부에서 XPU 추론 실행(환경변수 재확인 + venv 활성화)
set -euo pipefail

source /home/dev/.venv/bin/activate

export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH}"
export UR_DEVICE_FILTER="level_zero:gpu"
export SYCL_DEVICE_FILTER="level_zero:gpu"
export ZE_AFFINITY_MASK="0"

python -m src.yolopv2.engine.infer_xpu \
  --config configs/infer/yolopv2_xpu.yaml
