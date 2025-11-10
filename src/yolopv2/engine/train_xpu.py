# src/yolopv2/engine/train_xpu.py
# (한글 주석) YOLOPv2: det(탐지) 손실은 생략하고, DA/Lane 세그멘테이션만 학습하는 최소 골격
# - XPU + BF16 기본 세팅
# - IPEX 설치 시 optimize(in-place) 적용
# - train/val 루프와 체크포인트 저장

from __future__ import annotations
import argparse, time, yaml, os
import torch

# (한글) IPEX(optional)
try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except Exception:
    _HAS_IPEX = False

from yolopv2.utils.xpu import (
    get_device, prefer_bf16, xpu_autocast, move_module_safely,
    dataloader_hints_for_xpu, set_runtime_env
)

def build_model(cfg):
    """(한글) YOLOPv2 모델 생성."""
    from yolopv2.models.yolo_pv2 import build_yolopv2
    return build_yolopv2(cfg.get("model", {}))

def build_dataloaders(cfg):
    """(한글) DA/Lane 세그 전용 데이터로더를 구성."""
    from yolopv2.data.datasets import build_train_dataset, build_val_dataset
    from torch.utils.data import DataLoader

    hints = dataloader_hints_for_xpu()
    bs = int(cfg["train"].get("batch_size", 4))

    train_ds = build_train_dataset(cfg["data"])
    val_ds   = build_val_dataset(cfg["data"])

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,  **hints)
    val_loader   = DataLoader(val_ds,   batch_size=max(1, bs//2), shuffle=False, **hints)
    return train_loader, val_loader

def _freeze_detection_if_needed(model, enable: bool):
    """(한글) 탐지 헤드 파라미터를 동결(옵션)"""
    if not enable:
        return
    if hasattr(model, "head_det"):
        for p in model.head_det.parameters():
            p.requires_grad_(False)

def _seg_losses(outputs: dict, target: dict) -> torch.Tensor:
    """
    (한글) 세그멘테이션 손실 계산:
      - DA: CrossEntropy(2-class), 입력 [N,2,H,W], 타겟 [N,H,W] int64
      - Lane: BCEWithLogits, 입력 [N,1,H,W], 타겟 [N,1,H,W] float
    """
    da_logits   = outputs["da"]     # [N,2,H,W]
    lane_logits = outputs["lane"]   # [N,1,H,W]

    da_target   = target["da"]      # [N,H,W] (long)
    lane_target = target["lane"]    # [N,H,W] (float)

    ce = torch.nn.CrossEntropyLoss()
    bce = torch.nn.BCEWithLogitsLoss()

    loss_da   = ce(da_logits, da_target)
    loss_lane = bce(lane_logits, lane_target.unsqueeze(1))  # [N,1,H,W]

    # (한글) 가중치는 필요시 조정
    return loss_da + loss_lane

@torch.no_grad()
def evaluate(model, loader, device, use_bf16):
    model.eval()
    loss_meter, n = 0.0, 0
    for img, tgt in loader:
        img = img.to(device, non_blocking=False)
        tgt = {k: v.to(device, non_blocking=False) for k, v in tgt.items()}
        if use_bf16:
            with xpu_autocast(torch.bfloat16):
                out = model(img)
                loss = _seg_losses(out, tgt)
        else:
            out = model(img)
            loss = _seg_losses(out, tgt)
        loss_meter += float(loss.detach().cpu()); n += 1
    return loss_meter / max(1, n)

def train_one_epoch(model, loader, optimizer, device, use_bf16):
    model.train()
    loss_meter, n = 0.0, 0
    for img, tgt in loader:
        img = img.to(device, non_blocking=False)
        tgt = {k: v.to(device, non_blocking=False) for k, v in tgt.items()}

        optimizer.zero_grad(set_to_none=True)
        if use_bf16:
            with xpu_autocast(torch.bfloat16):
                out = model(img)
                loss = _seg_losses(out, tgt)
        else:
            out = model(img)
            loss = _seg_losses(out, tgt)

        loss.backward()
        optimizer.step()

        loss_meter += float(loss.detach().cpu()); n += 1
    return loss_meter / max(1, n)

def save_ckpt(model, opt, epoch, outdir):
    os.makedirs(outdir, exist_ok=True)
    torch.save({"epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict()}, os.path.join(outdir, f"epoch_{epoch:03d}.pt"))

def main():
    set_runtime_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device   = get_device()
    use_bf16 = prefer_bf16()

    epochs = int(cfg["train"].get("epochs", 1))
    lr     = float(cfg["train"].get("lr", 1e-3))
    outdir = cfg["train"].get("output_dir", "outputs/checkpoints")

    model = build_model(cfg)

    # (한글) 탐지 헤드 동결(옵션)
    _freeze_detection_if_needed(model, bool(cfg["train"].get("freeze_det", True)))

    # (한글) BF16 → XPU 로 안전 이행
    model = move_module_safely(model, device, torch.bfloat16 if use_bf16 else torch.float32)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    # (한글) IPEX 최적화: 이미 dtype을 맞췄으니 dtype=None
    if _HAS_IPEX:
        model, optimizer = ipex.optimize(model, optimizer=optimizer, dtype=None, inplace=True)

    train_loader, val_loader = build_dataloaders(cfg)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, optimizer, device, use_bf16)
        va_loss = evaluate(model, val_loader, device, use_bf16)
        dt = time.time() - t0
        print(f"[Epoch {epoch}/{epochs}] train_loss={tr_loss:.4f} val_loss={va_loss:.4f} time={dt:.1f}s")
        save_ckpt(model, optimizer, epoch, outdir)

if __name__ == "__main__":
    main()
