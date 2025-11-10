# src/yolopv2/models/backbone/elan.py
# -----------------------------------------------------------------------------
# ELANBackbone (최소 구현 버전)
# - 목적: PAFPN/헤드가 소비할 다단계 피처맵 C3, C4, C5를 간단히 제공
# - 출력 채널: (256, 512, 1024)
# - 구조: Conv-BN-Act 블록을 이용해 stride=2 다운샘플을 5단계로 수행
#         C3=28x28(256ch), C4=14x14(512ch), C5=7x7(1024ch) 가정 (224 입력 기준)
# - 실제 ELAN 논문/구현과 다를 수 있으나, 학습 파이프라인 구동을 위한 최소 골격
# -----------------------------------------------------------------------------

import torch
import torch.nn as nn
from typing import Tuple

__all__ = ["ELANBackbone"]


def _act():
    # 활성함수: SiLU 사용(파이토치 기본)
    return nn.SiLU(inplace=True)


class ConvBNAct(nn.Module):
    """Conv → BN → Act 기본 블록 (간단한 백본용)"""
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = None, groups: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = _act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ELANStage(nn.Module):
    """간단한 스테이지: Downsample(conv stride=2) 후 얕은 conv 스택"""
    def __init__(self, in_ch: int, out_ch: int, n: int = 1):
        super().__init__()
        layers = [ConvBNAct(in_ch, out_ch, k=3, s=2)]  # 다운샘플
        for _ in range(n):
            layers += [
                ConvBNAct(out_ch, out_ch, k=3, s=1),
                ConvBNAct(out_ch, out_ch, k=3, s=1),
            ]
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class ELANBackbone(nn.Module):
    """
    최소 동작 ELAN 백본 (학습/추론 파이프라인 구동용 얇은 버전)
    - 입력: (N, 3, H, W)
    - 출력: (C3, C4, C5)  → 각각 (N, 256, H/8, W/8), (N, 512, H/16, W/16), (N, 1024, H/32, W/32)
    - out_channels 속성 제공: (256, 512, 1024)
    """
    def __init__(
        self,
        in_ch: int = 3,
        c3: int = 256,
        c4: int = 512,
        c5: int = 1024,
        stem_ch: int = 64,
        depth_each: int = 1,
    ) -> None:
        super().__init__()
        # stem: 빠른 다운샘플 (H/4)
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, stem_ch, k=3, s=2),    # H/2
            ConvBNAct(stem_ch, stem_ch * 2, k=3, s=2),  # H/4
        )

        # C3 단계(보통 H/8)
        self.stage3 = ELANStage(stem_ch * 2, c3, n=depth_each)
        # C4 단계(보통 H/16)
        self.stage4 = ELANStage(c3, c4, n=depth_each)
        # C5 단계(보통 H/32)
        self.stage5 = ELANStage(c4, c5, n=depth_each)

        self.out_channels: Tuple[int, int, int] = (c3, c4, c5)

    def get_out_channels(self) -> Tuple[int, int, int]:
        """PAFPN/Head가 참고할 출력 채널 튜플 반환"""
        return self.out_channels

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        반환: (C3, C4, C5)
        """
        x = self.stem(x)     # H/4
        c3 = self.stage3(x)  # H/8
        c4 = self.stage4(c3) # H/16
        c5 = self.stage5(c4) # H/32
        return c3, c4, c5
