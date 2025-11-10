#!/usr/bin/env bash
# 목적: XPU 기본 환경변수 설정 (호스트와 컨테이너에서 동일하게 사용 가능)
export UR_DEVICE_FILTER="level_zero:gpu"
export SYCL_DEVICE_FILTER="level_zero:gpu"
export ZE_AFFINITY_MASK="0"
export SYCL_PI_LEVEL_ZERO_DEVICE_SCOPE_EVENTS="1"
export ONEDNN_VERBOSE="${ONEDNN_VERBOSE:-0}"
