# src/yolopv2/models/heads/da_head.py
# -----------------------------------------------------------------------------
# Drivable Area Segmentation Head (최소 구현)
# - 입력: P3 (고해상도 feature)
# - 출력: 로짓 맵 [N, out_ch, H, W] (기본 2채널: drivable / background)
# - 필요 시 상위 모듈에서 입력 해상도에 맞춰 upsample
# -----------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DAHead"]

def _cba(in_ch, out_ch, k=3, s=1, p=None):
    if p is None: p = k // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )

class DAHead(nn.Module):
    def __init__(self, in_ch: int = 256, out_ch: int = 2):
        super().__init__()
        mid = max(128, in_ch // 2)
        self.net = nn.Sequential(
            _cba(in_ch, mid, 3, 1),
            _cba(mid, mid, 3, 1),
            nn.Conv2d(mid, out_ch, kernel_size=1, bias=True),
        )

    def forward(self, p3: torch.Tensor, out_size=None) -> torch.Tensor:
        y = self.net(p3)
        if out_size is not None:
            y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return y
