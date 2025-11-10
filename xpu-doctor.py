#!/usr/bin/env python3
import os, ctypes

def ok(msg): print("[OK ]", msg)
def er(msg): print("[ERR]", msg)

print("LD has /usr/lib/wsl/lib:", "/usr/lib/wsl/lib" in os.environ.get("LD_LIBRARY_PATH",""))

for so in ("/usr/lib/wsl/lib/libdxcore.so", "libze_loader.so.1", "libze_intel_gpu.so.1"):
    try:
        ctypes.CDLL(so)
        ok(f"dlopen {so}")
    except OSError as e:
        er(f"dlopen {so} -> {e}")

try:
    import torch
    print("torch:", torch.__version__)
    has = hasattr(torch, "xpu")
    print("has torch.xpu:", has)
    if has:
        print("xpu count:", torch.xpu.device_count())
        print("xpu available:", torch.xpu.is_available())
except Exception as e:
    er(f"torch import failed: {e}")

try:
    import intel_extension_for_pytorch as ipex
    print("ipex:", ipex.__version__, "file:", ipex.__file__)
except Exception as e:
    er(f"ipex import failed: {e}")

try:
    import torch
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        a = torch.randn(64,64, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(64,64, device="xpu", dtype=torch.bfloat16)
        c = a @ b
        ok(f"matmul {c.shape} {c.dtype} on {c.device}")
    else:
        er("XPU not available for matmul")
except Exception as e:
    er(f"XPU matmul failed: {e}")
