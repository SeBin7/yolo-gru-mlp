# tools/infer_pt_direct.py
# ——————————————————————————————————————————————————————————————
# 한글 주석: YOLOPv2 .pt 가중치를 "그대로" 불러서(가능하면 JIT) 실행
# - TorchScript(.pt) -> torch.jit.load() 경로
# - 일반 state_dict(.pt/.pth) -> 우리 YOLOPv2 아키텍처에 load_state_dict() 경로
# - 출력: det 텐서 shape 프린트, 도로(da)/차선(lane) 세그멘테이션 마스크 PNG 저장
# - 디바이스: cpu/xpu 선택. xpu + bf16 권장(내장그래픽은 fp32/bf16만 안전)
# ——————————————————————————————————————————————————————————————
import argparse, os, sys
import math
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

# 우리 모듈 경로 추가 (src/가 레포 루트 바로 아래 있다고 가정)
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

# 우리 YOLOPv2 간소화 아키텍처
from yolopv2.models.yolo_pv2 import YOLOPv2

# ——— 유틸: 간단한 이미지 로드/전처리 (letterbox 없이 단순 resize 640x640) ———
def load_image(path, size=640):
    # 한글 주석: PIL로 읽어서 RGB 텐서로 변환 후 [1,3,H,W], float32 [0,1]
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    tensor = torch.from_numpy(arr)[None, ...]  # [1,3,H,W]
    return tensor, img

def save_gray_png(tensor_hw, path):
    # 한글 주석: [H,W] 또는 [1,H,W] 텐서를 0~255 uint8 PNG로 저장
    if tensor_hw.ndim == 3:
        tensor_hw = tensor_hw[0]
    t = tensor_hw.detach().float().cpu()
    t = (t - t.min()) / (t.max() - t.min() + 1e-6)
    img = (t * 255.0).clamp(0, 255).byte().numpy()
    Image.fromarray(img).save(path)

def try_load_jit(weights, device):
    # 한글 주석: TorchScript 로딩 시도
    try:
        m = torch.jit.load(weights, map_location=device)
        m.eval()
        return m
    except Exception:
        return None

def try_load_state_dict(weights, device, dtype):
    # 한글 주석: state_dict 로딩 시도 → 우리 아키텍처에 주입
    ckpt = torch.load(weights, map_location="cpu")
    if isinstance(ckpt, dict):
        # 흔한 키 케이스들 대응
        if "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        sd = ckpt

    model = YOLOPv2()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[state_dict] missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    # dtype 우선 변환 후 디바이스 이동 (XPU에서 UR error 회피)
    if dtype == "bf16":
        model = model.to(torch.bfloat16)
    elif dtype == "fp16":
        model = model.to(torch.float16)
    else:
        model = model.to(torch.float32)
    model = model.to(device)
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLOPv2 .pt 경로 (JIT 또는 state_dict)")
    ap.add_argument("--source", type=str, required=True, help="입력 이미지 경로")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu","xpu"], help="cpu/xpu")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["fp32","bf16","fp16"], help="추론 dtype")
    ap.add_argument("--imgsz", type=int, default=640, help="입력 리사이즈")
    ap.add_argument("--outdir", type=str, default="outputs/infer_pt", help="결과 저장 디렉토리")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cpu" else "cpu")

    # 한글 주석: dtype 설정 (XPU에서는 bf16/fp32 권장, fp16은 대부분 불안정)
    if args.dtype == "bf16":
        input_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        input_dtype = torch.float16
    else:
        input_dtype = torch.float32

    # ——— 이미지 준비 ———
    x, _ = load_image(args.source, size=args.imgsz)
    if args.device == "xpu":
        assert torch.xpu.is_available(), "XPU 사용 불가"
        x = x.to("xpu")
    if input_dtype != torch.float32:
        x = x.to(input_dtype)

    # ——— 모델 로드 (1) JIT 우선 ———
    model = try_load_jit(args.weights, device=str(device))
    jit_loaded = model is not None

    if jit_loaded:
        print("[info] TorchScript 모델 로드 성공")
        # JIT 모듈은 dtype 변환이 제한적일 수 있음 → 입력만 dtype 맞춰서 넣는다
        with torch.inference_mode():
            out = model(x)
    else:
        print("[info] TorchScript 아님 → state_dict 로 시도")
        model = try_load_state_dict(args.weights, device=str(device), dtype=args.dtype)
        with torch.inference_mode():
            out = model(x)

    # ——— 출력 해석(유연 모드): dict / tuple / list 모두 대응 ———
    det_list, da_mask, lane_mask = None, None, None

    if isinstance(out, dict):
        # 우리 모델 포맷: {"det":[...], "da":..., "lane":...}
        det_list = out.get("det", None)
        da_mask  = out.get("da", None)
        lane_mask= out.get("lane", None)
    elif isinstance(out, (list, tuple)):
        # 원본 YOLOPv2 TorchScript는 (det, da, lane) 순서였던 케이스가 흔함
        if len(out) >= 3:
            det_list, da_mask, lane_mask = out[0], out[1], out[2]
        else:
            # 모호하면 첫 1~2개만 찍고 종료
            print(f"[warn] tuple/list 출력 길이={len(out)} → 포맷 불명, 원소 shapes 출력:")
            for i, t in enumerate(out):
                try:
                    print(f"  out[{i}]:", tuple(t.shape))
                except Exception:
                    print(f"  out[{i}]: (no shape)")
    else:
        print(f"[warn] 예기치 않은 출력 타입: {type(out)}")

    # ——— 디텍션 텐서 shape 로깅 ———
    if det_list is not None:
        if isinstance(det_list, (list, tuple)):
            shapes = []
            for t in det_list:
                try:
                    shapes.append(tuple(t.shape))
                except Exception:
                    shapes.append("(no shape)")
            print("[det] shapes:", shapes)
        else:
            try:
                print("[det] shape:", tuple(det_list.shape))
            except Exception:
                print("[det] shape: (unknown)")

    # ——— 세그멘테이션 저장 ———
    # da_mask shape 예: [B,2,H,W] 또는 [B,1,H,W]
    def _to_single_channel(m):
        if m is None: return None
        if m.ndim == 4 and m.shape[1] > 1:
            # 채널 중 하나(보통 '도로' 채널)만 선택 — 여기서는 채널 1을 사용
            # (프로젝트에 맞춰 원하는 채널로 수정)
            m = m[:, 1, ...]
        elif m.ndim == 4 and m.shape[1] == 1:
            m = m[:, 0, ...]
        return m

    da_m = _to_single_channel(da_mask)
    lane_m = _to_single_channel(lane_mask)

    if da_m is not None:
        save_gray_png(da_m[0], outdir / "da_mask.png")
        print("[save] da_mask.png")
    else:
        print("[info] da_mask 없음")

    if lane_m is not None:
        save_gray_png(lane_m[0], outdir / "lane_mask.png")
        print("[save] lane_mask.png")
    else:
        print("[info] lane_mask 없음")

    print("[done] OK")

if __name__ == "__main__":
    main()
