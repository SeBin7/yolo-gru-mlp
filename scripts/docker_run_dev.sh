#!/usr/bin/env bash
set -euo pipefail
# 목적: XPU 컨테이너 백그라운드 실행 및 로그 팔로우
: "${PROJECT_NAME:=yolopv2-xpu}"
docker compose up -d xpu
docker logs -f ${PROJECT_NAME}-xpu
