#!/usr/bin/env bash
set -euo pipefail
# 목적: 실행 중인 XPU 컨테이너에 셸로 진입
: "${PROJECT_NAME:=yolopv2-xpu}"
docker exec -it ${PROJECT_NAME}-xpu bash
