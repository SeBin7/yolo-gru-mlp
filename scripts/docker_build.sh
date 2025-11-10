#!/usr/bin/env bash
set -euo pipefail
# 목적: XPU 이미지 빌드
: "${IMAGE_XPU:=yolopv2-xpu:dev}"
docker build -f Dockerfile.xpu -t "$IMAGE_XPU" .