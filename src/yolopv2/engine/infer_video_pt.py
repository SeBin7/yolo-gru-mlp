# /workspace/src/yolopv2/engine/infer_video_pt.py
# -----------------------------------------------------------------------------
# YOLOPv2 TorchScript(.pt) 가중치로 비디오 추론
# - WSL: 저장만(--no_view 1) 권장. (cv2.imshow 깨지거나 느릴 수 있음)
# - Windows 네이티브: 뷰어(창) + 슬라이더(트랙바) 지원
# - XPU(Arc iGPU) 호환: 디바이스 이동 후 dtype 변환, non_blocking=False, CPU 이동도 안전경로
# - bf16에서 UR 에러 시 자동 fp32 폴백
# -----------------------------------------------------------------------------
import argparse, os, time, math
import cv2
import numpy as np
import torch

# --------------------------
# 유틸: 안전한 텐서 변환/이동
# --------------------------
def to_device_dtype(x: torch.Tensor, device: str, dtype: torch.dtype):
    # 1) 먼저 디바이스 이동
    if x.device.type != device:
        x = x.to(device, non_blocking=False)
    # 2) 그다음 dtype 변환
    if x.dtype != dtype:
        x = x.to(dtype, non_blocking=False)
    return x

def to_cpu_numpy(x: torch.Tensor):
    # XPU→CPU 이동은 non_blocking=False, 이후 numpy 변환
    if x.device.type != "cpu":
        x = x.to("cpu", non_blocking=False)
    return x.detach().contiguous().numpy()

# --------------------------
# 전처리/후처리 (YOLOPv2 데모 규격에 맞춘 단순판)
# --------------------------
def letterbox_bgr(img, new_size=640, color=(114,114,114)):
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    pad_h, pad_w = new_size - nh, new_size - nw
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)

def preprocess_bgr(frame_bgr, imgsz, device, dtype):
    # 1) 레터박스
    lb, ratio, pad = letterbox_bgr(frame_bgr, imgsz)
    # 2) BGR→RGB, HWC→CHW, [0,1]
    x = lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    x = np.expand_dims(x, 0)  # NCHW: [1,3,H,W]
    xt = torch.from_numpy(x)
    # 3) 안전 디바이스/ dtype 변환
    xt = to_device_dtype(xt, device, dtype)
    return xt, ratio, pad

def softmax_argmax_mask(logits: torch.Tensor, lane=False):
    # logits: [B, C, H, W], C=2 (도로/배경) 또는 (차선/배경)
    # UR 회피: CPU에서 numpy로
    with torch.no_grad():
        logits_cpu = logits.to("cpu", non_blocking=False)
        prob = torch.softmax(logits_cpu, dim=1)
        cls = prob.argmax(1)[0].float().numpy()  # [H,W]
    return cls  # 0/1 마스크

def simple_nms_boxes(pred, conf_thres=0.3, iou_thres=0.45):
    # pred: Tensor [N, 6] (x1,y1,x2,y2,score,cls) 형식 가정
    if pred is None or pred.numel() == 0:
        return []
    p = pred.to("cpu", non_blocking=False)
    b = p[:, :4]
    s = p[:, 4]
    c = p[:, 5].to(torch.int64)
    keep = s >= conf_thres
    b, s, c = b[keep], s[keep], c[keep]
    if b.numel() == 0:
        return []
    # torchvision.boxes.nms 대체 간단판
    # IoU 계산
    x1, y1, x2, y2 = b[:,0], b[:,1], b[:,2], b[:,3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = s.argsort(descending=True)
    keep_idx = []
    while order.numel() > 0:
        i = order[0].item()
        keep_idx.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.maximum(x1[i], x1[order[1:]])
        yy1 = torch.maximum(y1[i], y1[order[1:]])
        xx2 = torch.minimum(x2[i], x2[order[1:]])
        yy2 = torch.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thres]
    out = [(b[i].numpy(), float(s[i].numpy()), int(c[i].numpy())) for i in keep_idx]
    return out

def overlay_outputs(frame, da_mask, ll_mask, dets, ratio, pad, color_lane=(0,255,0), color_da=(0,0,255)):
    # 마스크(224~640) 크기를 레터박스 이전 원영상 크기에 맞춰 복원
    h, w = frame.shape[:2]
    H = W = max(frame.shape[0], frame.shape[1])  # 안전용
    # 입력은 new_size=imgsz 정사각. 여기선 da_mask/ll_mask가 그 크기 기준이라고 가정
    mask_h, mask_w = da_mask.shape[:2]
    # 레터박스로 들어간 위치만 유효, 다시 제거(pad 제거 후 /ratio로 복원)
    # 1) pad 제거
    l, t = pad
    crop = da_mask[t:mask_h - t, l:mask_w - l]
    crop_lane = ll_mask[t:mask_h - t, l:mask_w - l]
    # 2) 원본크기로 resize
    da_vis = (cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)*120
    ll_vis = (cv2.resize(crop_lane, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)*200

    out = frame.copy()
    # 도로 영역(반투명 빨강)
    da_col = np.zeros_like(out)
    da_col[:, :, 2] = da_vis  # R 채널
    out = cv2.addWeighted(out, 1.0, da_col, 0.4, 0)

    # 차선(연두색) 윤곽
    ll_edges = cv2.Canny((ll_vis*255).astype(np.uint8), 50, 150)
    out[ll_edges > 0] = color_lane

    # 디텍션 박스
    for (x1,y1,x2,y2), sc, cls in dets:
        x1 = int((x1 - l) / ratio);  y1 = int((y1 - t) / ratio)
        x2 = int((x2 - l) / ratio);  y2 = int((y2 - t) / ratio)
        cv2.rectangle(out, (x1,y1), (x2,y2), (255,255,0), 2)
        cv2.putText(out, f"{cls}:{sc:.2f}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1, cv2.LINE_AA)
    return out

# --------------------------
# 메인 루프
# --------------------------
def run(args):
    device = args.device
    imgsz = args.imgsz
    out_path = args.out
    view = not args.no_view

    # TorchScript 로드 (공식 yolopv2.pt)
    # map_location은 CPU 먼저 고정 → XPU 사용 시 입력만 XPU로 올림 (WSL 안전)
    model = torch.jit.load(args.weights, map_location="cpu")
    model.eval()

    # dtype 준비
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    allow_bf16 = (args.dtype == "bf16")

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"비디오를 열 수 없습니다: {args.source}")

    # 출력 설정
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, fourcc, fps_in, (W, H))

    # 뷰어 모드일 때 트랙바/창 준비(Windows 네이티브 권장)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    wnd = "YOLOPv2"
    if view:
        cv2.namedWindow(wnd, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(wnd, min(W, 1280), min(H, 720))
        # 트랙바: 위치 이동
        def on_seek(pos):
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        cv2.createTrackbar("pos", wnd, 0, max(0, total_frames-1), on_seek)

    frame_id = 0
    t0 = time.time()
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1

            # 전처리
            try:
                x, ratio, pad = preprocess_bgr(frame, imgsz, device="cpu", dtype=torch.float32)
                # XPU일 때만 입력을 XPU로 올리고 dtype 변환 시도
                if device == "xpu":
                    try:
                        x = to_device_dtype(x, "xpu", dtype if allow_bf16 else torch.float32)
                        if allow_bf16 and x.dtype != torch.bfloat16:
                            # 강제 bf16 실패 시 fp32로 폴백
                            x = to_device_dtype(x, "xpu", torch.float32)
                    except Exception:
                        # UR 등 실패 시 완전 fp32 경로
                        x = to_device_dtype(x, "xpu", torch.float32)
                # CPU 경로면 그대로 fp32 유지
            except Exception as e:
                print("[전처리 실패]", type(e).__name__, e)
                continue

            # 추론
            with torch.inference_mode():
                try:
                    # 모델은 CPU 로드 상태. 입력이 XPU면 자동 host->device 복사가 필요하므로
                    # TorchScript가 XPU를 직접 지원하지 않으면 CPU로 유지 (안전)
                    # 여기서는 CPU로 실행 후, 필요한 경우 XPU 실행을 시도하는 구조 대신,
                    # 안정성을 위해 **CPU에서 모델 실행**을 권장.
                    x_cpu = x.to("cpu", non_blocking=False)
                    out = model(x_cpu)  # TorchScript 출력 규격에 맞게 반환됨
                except Exception as e:
                    print("[추론 실패]", type(e).__name__, e)
                    continue

            # 출력 파싱 (데모 기준의 간소화: out = (det, da, ll) 형태 가정)
            try:
                if isinstance(out, (list, tuple)) and len(out) >= 3:
                    det, da, ll = out[0], out[1], out[2]
                else:
                    # 다른 포맷이면 키 검사
                    det = out['det'] if isinstance(out, dict) and 'det' in out else None
                    da  = out['da']  if isinstance(out, dict) and 'da'  in out else None
                    ll  = out['ll']  if isinstance(out, dict) and 'll'  in out else None

                # 마스크
                da_mask = softmax_argmax_mask(da) if da is not None else np.zeros((imgsz, imgsz), np.uint8)
                ll_mask = softmax_argmax_mask(ll, lane=True) if ll is not None else np.zeros((imgsz, imgsz), np.uint8)

                # 박스
                dets = simple_nms_boxes(det) if det is not None and torch.is_tensor(det) else []
            except Exception as e:
                print("[후처리 실패]", type(e).__name__, e)
                continue

            # 오버레이
            vis = overlay_outputs(frame, da_mask, ll_mask, dets, ratio, pad)

            # FPS/타임스탬프 오버레이
            t1 = time.time()
            elapsed = t1 - t0
            fps = frame_id / max(1e-6, elapsed)
            mm, ss = divmod(int(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0), 60)
            tot = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, fps_in)
            mmT, ssT = divmod(int(tot), 60)
            cv2.putText(vis, f"{fps:5.1f} FPS | {mm:02d}:{ss:02d}/{mmT:02d}:{ssT:02d}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"{fps:5.1f} FPS | {mm:02d}:{ss:02d}/{mmT:02d}:{ssT:02d}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 1, cv2.LINE_AA)

            writer.write(vis)

            # 뷰어 모드
            if view:
                cv2.imshow(wnd, vis)
                if total_frames > 0:
                    cv2.setTrackbarPos("pos", wnd, min(frame_id, total_frames-1))
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):  # 스페이스: 일시정지/재개
                    paused = not paused
                elif key == ord('j'):  # 뒤로 1초
                    cur = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - int(fps_in))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
                elif key == ord('l'):  # 앞으로 1초
                    cur = min(total_frames-1, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) + int(fps_in))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
        else:
            # 일시정지 상태에서는 키만 처리
            if view:
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    paused = not paused

    cap.release()
    writer.release()
    if view:
        cv2.destroyAllWindows()
    print(f"[DONE] saved → {out_path}")

# --------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="TorchScript yolopv2.pt 경로")
    p.add_argument("--source",  required=True, help="입력 비디오 경로")
    p.add_argument("--device",  default="cpu", choices=["cpu","xpu"])
    p.add_argument("--dtype",   default="fp32", choices=["fp32","bf16"])
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--out",     default="outputs/yolopv2_out.mp4")
    p.add_argument("--no_view", type=int, default=1, help="1=저장만(WSL 권장), 0=뷰어+슬라이더(Windows 권장)")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run(args)
