# src/yolopv2/models/neck/pafpn.py
# -----------------------------------------------------------------------------
# Lazy PAFPN: 입력 채널 수를 nn.LazyConv2d로 "처음 들어온 텐서"에서 자동 추론
# - 입력: (C3, C4, C5) feature maps
# - 출력: (P3, P4, P5) with unified channels = fpn_out_ch (기본 256)
# -----------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

__all__ = ["PAFPN"]

def _cba_lazy(out_ch, k=3, s=1, p=None):
    if p is None: p = k // 2
    # in_channels를 Lazy로 두어 첫 입력에서 자동 추론
    return nn.Sequential(
        nn.LazyConv2d(out_ch, kernel_size=k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )

class PAFPN(nn.Module):
    def __init__(self, fpn_out_ch: int = 256):
        super().__init__()
        self.out_ch = int(fpn_out_ch)

        # Top-down 경로: lateral + fuse conv (전부 LazyConv2d 사용)
        self.lat_c5 = nn.LazyConv2d(self.out_ch, kernel_size=1, bias=False)
        self.lat_c4 = nn.LazyConv2d(self.out_ch, kernel_size=1, bias=False)
        self.lat_c3 = nn.LazyConv2d(self.out_ch, kernel_size=1, bias=False)

        self.fuse_p4 = _cba_lazy(self.out_ch, k=3, s=1)
        self.fuse_p3 = _cba_lazy(self.out_ch, k=3, s=1)

        # Bottom-up 경로(선택): 간단히 3x3 다운샘플로 정리
        self.down_p3 = _cba_lazy(self.out_ch, k=3, s=2)  # -> size of P4
        self.out_p4  = _cba_lazy(self.out_ch, k=3, s=1)

        self.down_p4 = _cba_lazy(self.out_ch, k=3, s=2)  # -> size of P5
        self.out_p5  = _cba_lazy(self.out_ch, k=3, s=1)

    def forward(self, xs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        c3, c4, c5 = xs  # high -> low resolution

        # Lateral 1x1
        p5 = self.lat_c5(c5)
        p4 = self.lat_c4(c4)
        p3 = self.lat_c3(c3)

        # Top-down fuse
        p4 = self.fuse_p4(p4 + F.interpolate(p5, size=p4.shape[-2:], mode="nearest"))
        p3 = self.fuse_p3(p3 + F.interpolate(p4, size=p3.shape[-2:], mode="nearest"))

        # Bottom-up refine (간단 버전)
        p4_out = self.out_p4(p4 + self.down_p3(p3))
        p5_out = self.out_p5(p5 + self.down_p4(p4_out))

        # 최종 P3/P4/P5 반환 (모두 out_ch 채널)
        return (p3, p4_out, p5_out)
