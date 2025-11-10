#!/usr/bin/env bash
set -e
# 목적: 컨테이너 시작 시 XPU 환경 셋업 스크립트 자동 적용

# 프로젝트 스크립트(호스트/컨테이너 공용) → 없으면 무시
source /workspace/scripts/setup_xpu_env.sh 2>/dev/null || true
# 도커 전용 런타임 환경
source /workspace/docker/setup_xpu_runtime.sh 2>/dev/null || true

exec "$@"
