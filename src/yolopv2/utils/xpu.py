# src/yolopv2/utils/xpu.py
# XPU 장치 선택/캐스팅/오토캐스트/로더 힌트 등 공통 유틸리티

from __future__ import annotations
import os
import contextlib
import torch

def get_device() -> torch.device:
    # XPU가 사용 가능하면 xpu:0, 아니면 CPU 사용
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu:0")
    return torch.device("cpu")

def prefer_bf16() -> bool:
    # WSL + iGPU 환경에서는 FP16이 불안정할 수 있으므로 BF16 기본 선호
    return hasattr(torch, "xpu") and torch.xpu.is_available()

@contextlib.contextmanager
def xpu_autocast(dtype=torch.bfloat16):
    # XPU 또는 CPU에 대해 autocast 컨텍스트를 제공 (BF16 권장)
    if hasattr(torch, "autocast"):
        with torch.autocast(device_type=("xpu" if torch.xpu.is_available() else "cpu"), dtype=dtype):
            yield
    else:
        yield

def move_module_safely(model: torch.nn.Module, device: torch.device, dtype) -> torch.nn.Module:
    # 중요: dtype 변환을 먼저(호스트/CPU), 그 다음 device로 이동 → UR error 회피
    model = model.to(dtype)
    model = model.to(device)
    return model

def move_tensor_safely(x: torch.Tensor, device: torch.device, dtype) -> torch.Tensor:
    # 텐서도 동일하게 dtype→device 순서로 이동
    return x.to(dtype).to(device)

def dataloader_hints_for_xpu():
    # XPU에서 안전한 DataLoader 기본값 (문제 생기면 여기부터 낮추기)
    return dict(
        num_workers=0,            # 워커 0: L0/프로세스 이슈 회피
        pin_memory=False,         # XPU 경로에선 pin_memory 비권장
        prefetch_factor=2,        # 가벼운 프리페치
        persistent_workers=False  # 영속 워커 비활성화
    )

def set_runtime_env():
    # 컨테이너/셸에서 레벨제로 + WSL 브릿지 기본값 설정 (이미 설정돼 있어도 무해)
    os.environ.setdefault("LD_LIBRARY_PATH", "/usr/lib/wsl/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
    os.environ.setdefault("UR_DEVICE_FILTER", "level_zero:gpu")
    os.environ.setdefault("SYCL_DEVICE_FILTER", "level_zero:gpu")
    os.environ.setdefault("ZE_AFFINITY_MASK", "0")
