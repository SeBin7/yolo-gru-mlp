#!/usr/bin/env bash
set -euo pipefail
# 목적: oneAPI 런타임 설치 (Intel 레포 있으면 사용, 없으면 배포판 기본 패키지로 폴백)
# - Ubuntu 24.04에서는 'level-zero' 대신 'libze-loader' 계열 패키지를 사용해야 함.

echo "[oneAPI] Intel APT 저장소 추가 시도..."

KEYRING_DIR="/usr/share/keyrings"
KEYRING_PATH="${KEYRING_DIR}/intel-oneapi-archive-keyring.gpg"
LIST_PATH="/etc/apt/sources.list.d/oneAPI.list"
mkdir -p "${KEYRING_DIR}"

# 여러 URL 순차 시도 (종종 경로가 바뀜)
KEY_URLS=(
  "https://apt.repos.intel.com/intel-gpg-keys/Intel_Software_Development_Products.pub"
  "https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB"
)

key_ok=false
for url in "${KEY_URLS[@]}"; do
  echo "[oneAPI] 키 다운로드 시도: $url"
  if curl -fsSL "$url" | gpg --dearmor -o "${KEYRING_PATH}"; then
    key_ok=true
    echo "[oneAPI] 키 등록 성공: ${KEYRING_PATH}"
    break
  else
    echo "[oneAPI] 키 다운로드 실패: $url"
  fi
done

repo_ok=false
if [ "$key_ok" = true ]; then
  echo "deb [signed-by=${KEYRING_PATH}] https://apt.repos.intel.com/oneapi all main" > "${LIST_PATH}"
  if apt-get update; then
    repo_ok=true
    echo "[oneAPI] Intel APT 레포 추가/갱신 성공"
  else
    echo "[oneAPI] 경고: Intel APT 레포 업데이트 실패. 폴백 경로로 진행"
    rm -f "${LIST_PATH}"
  fi
else
  echo "[oneAPI] 경고: Intel GPG 키 등록 실패. 폴백 경로로 진행"
fi

apt-get update

# ---- 패키지 유틸 ----
have_pkg() { dpkg-query -W -f='${Status}' "$1" 2>/dev/null | grep -q "ok installed"; }
exists_pkg() { apt-cache policy "$1" 2>/dev/null | grep -q 'Candidate:' && ! apt-cache policy "$1" | grep -q '(none)'; }

install_or_skip() {
  local name="$1"
  if exists_pkg "$name"; then
    echo "[apt] installing: $name"
    apt-get install -y --no-install-recommends "$name"
  else
    echo "[apt] skip (not found): $name"
  fi
}

# ---- 설치 로직 ----
if [ "$repo_ok" = true ]; then
  # Intel 레포가 있을 때 권장 패키지
  install_or_skip intel-oneapi-runtime-dpcpp
  install_or_skip intel-oneapi-runtime-mkl
  install_or_skip intel-oneapi-runtime-dnnl
  install_or_skip intel-oneapi-runtime-ccl
  install_or_skip intel-level-zero-gpu
  # 로더/공통
  install_or_skip ocl-icd-libopencl1
  install_or_skip clinfo
  # 혹시 intel 레포 패키지 일부 실패해도, 아래 배포판 일반 로더 패키지 보강
fi

# 배포판 기본의 Level Zero 로더(이름 변형 폴백: libze-loader1 → libze-loader → level-zero)
if exists_pkg libze-loader1; then
  install_or_skip libze-loader1
elif exists_pkg libze-loader; then
  install_or_skip libze-loader
elif exists_pkg level-zero; then
  install_or_skip level-zero
else
  echo "[oneAPI] 경고: Level Zero loader 패키지를 찾을 수 없습니다. (libze-loader* / level-zero 미존재)"
  echo "        WSL의 /usr/lib/wsl/lib 경로를 통해 제공되는 런타임을 사용하게 됩니다."
fi

# OpenCL ICD/도구 (가능한 경우)
install_or_skip ocl-icd-libopencl1
install_or_skip clinfo

# (선택) 그래픽 런타임 보조 패키지 — 필요 시 주석 해제
# install_or_skip libgl1
# install_or_skip libvulkan1
# install_or_skip mesa-vulkan-drivers
# install_or_skip mesa-va-drivers
# install_or_skip vainfo

rm -rf /var/lib/apt/lists/*
echo "[oneAPI] 런타임 설치 루틴 완료."
