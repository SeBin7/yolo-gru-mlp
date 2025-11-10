# src/yolopv2/models/yolo_pv2.py
from typing import Dict, Any, List
import torch
import torch.nn as nn

from .backbone.elan import ELANBackbone
from .neck.pafpn import PAFPN
from .heads.detect_head import DetectHead
from .heads.da_head import DAHead
from .heads.lane_head import LaneHead

__all__ = ["YOLOPv2", "build_yolopv2"]

class YOLOPv2(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        fpn_out_ch: int = 256,
        num_classes: int = 1,
        num_anchors: int = 3,
    ):
        super().__init__()
        # (한글) ELANBackbone은 실제 구현에 맞춰 인자 최소화
        self.backbone = ELANBackbone(in_ch=in_ch)

        # (한글) Lazy PAFPN: 입력 채널 자동 추론
        self.neck = PAFPN(fpn_out_ch=fpn_out_ch)

        # (한글) 헤드는 fpn_out_ch 기준으로 고정
        in_chs = (fpn_out_ch, fpn_out_ch, fpn_out_ch)
        self.detect_head = DetectHead(in_chs=in_chs, num_classes=num_classes, num_anchors=num_anchors)
        self.da_head     = DAHead(in_ch=fpn_out_ch, out_ch=2)
        self.lane_head   = LaneHead(in_ch=fpn_out_ch, out_ch=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck((c3, c4, c5))

        det_preds: List[torch.Tensor] = self.detect_head([p3, p4, p5])

        out_h, out_w = x.shape[-2:]
        da_logits   = self.da_head(p3, out_size=(out_h, out_w))
        lane_logits = self.lane_head(p3, out_size=(out_h, out_w))

        return {"det": det_preds, "da": da_logits, "lane": lane_logits}

def build_yolopv2(cfg: Dict[str, Any]) -> YOLOPv2:
    mcfg = cfg.get("model", {})
    in_ch       = int(mcfg.get("in_ch", 3))
    fpn_out_ch  = int(mcfg.get("fpn_out_ch", 256))
    num_classes = int(mcfg.get("num_classes", 1))
    num_anchors = int(mcfg.get("num_anchors", 3))
    return YOLOPv2(
        in_ch=in_ch,
        fpn_out_ch=fpn_out_ch,
        num_classes=num_classes,
        num_anchors=num_anchors,
    )
