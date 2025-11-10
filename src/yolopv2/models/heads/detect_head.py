# src/yolopv2/models/heads/detect_head.py
# -----------------------------------------------------------------------------
# 간단 YOLO-style DetectHead (멀티스케일 3단계)
# - 입력: [P3, P4, P5] (각 텐서 shape: [N, C, H, W])
# - 출력: [pred_s, pred_m, pred_l]
#   각 텐서 shape: [N, A*(5+num_classes), H, W]
#   (A=anchor 수, 여기선 기본 3개, 5 = (tx,ty,tw,th,obj))
# - 목적: 파이프라인을 "일단" 학습/추론까지 동작시키는 최소 구현
# -----------------------------------------------------------------------------

from typing import List, Sequence
import torch
import torch.nn as nn

__all__ = ["DetectHead"]

def _conv_bn_act(in_ch, out_ch, k=3, s=1, p=None):
    if p is None:
        p = k // 2
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )

class _YoloPred(nn.Module):
    """각 스케일별 예측 블록: 가벼운 conv 두 번 + 1x1 예측"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(128, in_ch // 2)
        self.block = nn.Sequential(
            _conv_bn_act(in_ch, mid, k=3, s=1),
            _conv_bn_act(mid, in_ch, k=3, s=1),  # 채널 복원
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class DetectHead(nn.Module):
    def __init__(
        self,
        in_chs: Sequence[int] = (256, 256, 256),  # [P3, P4, P5] 채널
        num_classes: int = 1,
        num_anchors: int = 3,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_anchors = int(num_anchors)
        out_ch = self.num_anchors * (5 + self.num_classes)

        c3, c4, c5 = in_chs
        self.pred_s = _YoloPred(c3, out_ch)  # P3 (small obj)
        self.pred_m = _YoloPred(c4, out_ch)  # P4 (medium)
        self.pred_l = _YoloPred(c5, out_ch)  # P5 (large)

    def forward(self, feats: List[torch.Tensor]):
        # feats: [P3, P4, P5]
        p3, p4, p5 = feats
        ps = self.pred_s(p3)
        pm = self.pred_m(p4)
        pl = self.pred_l(p5)
        return [ps, pm, pl]
