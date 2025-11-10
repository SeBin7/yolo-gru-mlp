#!/usr/bin/env bash
set -euo pipefail
# 목적: 컨테이너 안에서 XPU/WSL 런타임 환경 고정

# 기본 필터 (Level Zero)
export UR_DEVICE_FILTER=${UR_DEVICE_FILTER:-"level_zero:gpu"}
export SYCL_DEVICE_FILTER=${SYCL_DEVICE_FILTER:-"level_zero:gpu"}

# 단일 iGPU 사용 가정 (필요 시 0,1,... 조정)
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-"0"}

# Level Zero 이벤트 스코프
export SYCL_PI_LEVEL_ZERO_DEVICE_SCOPE_EVENTS=${SYCL_PI_LEVEL_ZERO_DEVICE_SCOPE_EVENTS:-"1"}

# oneDNN 로그 (0: off, 1: on)
export ONEDNN_VERBOSE=${ONEDNN_VERBOSE:-"0"}

# [WSL 전용] DirectX(D3D12) 브릿지 라이브러리 경로를 우선 탐색
#  - libd3d12.so, libdxcore.so 등이 위치 (호스트에서 마운트)
if [ -d "/usr/lib/wsl/lib" ]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi

# [선택] 타일/서브디바이스가 보일 때 편의 옵션
# export ZE_FLAT_DEVICE_HIERARCHY=${ZE_FLAT_DEVICE_HIERARCHY:-"COMPOSITE"}

echo "[XPU] UR_DEVICE_FILTER=$UR_DEVICE_FILTER"
echo "[XPU] SYCL_DEVICE_FILTER=$SYCL_DEVICE_FILTER"
echo "[XPU] ZE_AFFINITY_MASK=$ZE_AFFINITY_MASK"
echo "[XPU] ONEDNN_VERBOSE=$ONEDNN_VERBOSE"
echo "[XPU] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
