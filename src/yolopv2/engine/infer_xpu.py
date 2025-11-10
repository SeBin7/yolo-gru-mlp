# 파일: tools/infer_pretrained_xpu.py
# 실행: python tools/infer_pretrained_xpu.py --weights ~/third_party/YOLOPv2/weights/yolopv2.pt --img path/to/road.jpg --device xpu --dtype bf16

import argparse, os, cv2, numpy as np, torch
try:
    import intel_extension_for_pytorch as ipex  # 선택: 있으면 최적화에 사용
    HAS_IPEX = True
except Exception:
    HAS_IPEX = False

# ---------------------------
# 유틸: 이미지 로드/전처리 (정사각 640, [0,1] 정규화, CHW)
# ---------------------------
def load_image(path, size=640):
    if path and os.path.exists(path):
        img = cv2.imread(path)
        assert img is not None, f"이미지 로드 실패: {path}"
    else:
        # 이미지가 없으면 랜덤으로 생성 (경로 미지정 시 경로 의존성 제거)
        img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)

    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # letterbox 패딩
    pad_h, pad_w = size - nh, size - nw
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))

    # HWC(BGR) -> CHW(RGB), [0,1]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW
    return torch.from_numpy(img).unsqueeze(0)  # NCHW

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="YOLOPv2 릴리즈 .pt 경로")
    ap.add_argument("--img", type=str, default="", help="테스트 이미지 (없으면 랜덤)")
    ap.add_argument("--device", type=str, default="xpu", choices=["xpu","cpu"], help="xpu 또는 cpu")
    ap.add_argument("--dtype", type=str, default="bf16", choices=["bf16","fp32"], help="연산 dtype")
    args = ap.parse_args()

    # 1) 디바이스 선택
    use_xpu = (args.device == "xpu") and hasattr(torch, "xpu") and torch.xpu.is_available()
    device = "xpu" if use_xpu else "cpu"
    print(f"[device] {device} | has_xpu={hasattr(torch,'xpu')} avail={torch.xpu.is_available() if hasattr(torch,'xpu') else False}")

    # 2) dtype 선택
    if args.dtype == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    # 3) 입력 준비
    x = load_image(args.img, size=640).to(dtype=dtype)
    # XPU로 올리기 전, dtype을 먼저 바꿔두고 이동하면 에러(UR) 확률↓
    if device == "xpu":
        x = x.to("xpu", non_blocking=True)

    # 4) 가중치 로드 (YOLOv5/YOLOPv2 류의 ckpt 포맷 가정)
    print(f"[load] {args.weights}")
    ckpt = torch.load(args.weights, map_location="cpu")
    model = ckpt.get("ema", None) or ckpt.get("model", None)
    assert model is not None, "ckpt에서 model/ema를 찾지 못했습니다."

    model.eval()
    # 모델 파라미터 dtype 먼저 바꾸고 -> 디바이스로 올림
    if dtype != torch.float32:
        try:
            for p in model.parameters():
                p.data = p.data.to(dtype=dtype)
        except Exception as e:
            print(f"[warn] 파라미터 dtype 변환 경고: {e}")

    if device == "xpu":
        model = model.to("xpu", non_blocking=True)

    # (선택) IPEX 최적화 시도 (모델/입력 dtype 기준)
    if HAS_IPEX and device == "xpu":
        try:
            model, x = ipex.optimize(model, dtype=dtype, inplace=True), x
            print("[ipex] optimize 적용 완료")
        except Exception as e:
            print(f"[ipex] optimize 스킵: {e}")

    # 5) 전방추론
    with torch.inference_mode():
        out = model(x)

    # 6) 출력 구조 덤프 (키/텐서 모양만)
    def shape_of(t):
        return list(t.shape) if hasattr(t, "shape") else type(t).__name__

    if isinstance(out, dict):
        print("[out] keys:", list(out.keys()))
        for k, v in out.items():
            if isinstance(v, (list, tuple)):
                print(f"  - {k}:", [shape_of(t) for t in v])
            else:
                print(f"  - {k}:", shape_of(v))
    elif isinstance(out, (list, tuple)):
        print("[out]:", [shape_of(t) for t in out])
    else:
        print("[out]:", shape_of(out))

if __name__ == "__main__":
    main()
