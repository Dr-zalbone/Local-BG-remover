"""ONNX inference: image -> alpha mask.

Runs on the GPU through DirectML (any DirectX 12 GPU: AMD, NVIDIA, Intel) when
available, and falls back to the CPU automatically if the GPU fails.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .models import ModelInfo, model_path

DEVICES = ("auto", "gpu", "cpu")
_GPU_PROVIDERS = ("DmlExecutionProvider", "CUDAExecutionProvider")


def available_gpu_provider() -> Optional[str]:
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return None
    return next((p for p in _GPU_PROVIDERS if p in avail), None)


def gpu_name() -> Optional[str]:
    """Best-effort name of the main GPU (Windows), for display only."""
    if os.name != "nt":
        return None
    try:
        import subprocess
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Sort-Object AdapterRAM -Descending | "
             "Select-Object -First 1 -ExpandProperty Name"],
            capture_output=True, text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        return out.stdout.strip() or None
    except Exception:
        return None


class Remover:
    """Wraps one ONNX model and turns RGB images into alpha masks.

    ``device``: "auto" (GPU if possible, else CPU), "gpu" or "cpu".
    After construction ``self.device`` is "GPU (DirectML)" / "CPU" etc.
    """

    def __init__(self, info: ModelInfo, path: Optional[Path] = None, device: str = "auto"):
        self.info = info
        self.path = Path(path) if path else model_path(info)
        self._mean = np.array(info.mean, dtype=np.float32)
        self._std = np.array(info.std, dtype=np.float32)
        self.fallback_reason: Optional[str] = None
        gpu = available_gpu_provider() if device in ("auto", "gpu") else None
        if device == "gpu" and gpu is None:
            self.fallback_reason = "No GPU runtime available"
        if gpu:
            try:
                self._open(gpu)
                self._warmup()
                return
            except Exception as e:  # driver / unsupported operator -> CPU
                self.fallback_reason = f"GPU failed ({type(e).__name__}: {str(e)[:150]})"
        self._open("CPUExecutionProvider")

    def _open(self, provider: str) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if provider == "DmlExecutionProvider":
            # required by the DirectML provider
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        else:
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.path), opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]
        self.device = {"DmlExecutionProvider": "GPU (DirectML)",
                       "CUDAExecutionProvider": "GPU (CUDA)"}.get(self.provider, "CPU")

    def _warmup(self) -> None:
        s = self.info.input_size
        self.session.run(None, {self.input_name: np.zeros((1, 3, s, s), np.float32)})

    def _prepare(self, img: Image.Image) -> np.ndarray:
        s = self.info.input_size
        im = img.convert("RGB").resize((s, s), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        a = a / max(float(a.max()), 1e-6)
        a = (a - self._mean) / self._std
        return a.transpose(2, 0, 1)[None].astype(np.float32)

    def mask(self, img: Image.Image) -> Image.Image:
        """Return an 8-bit 'L' mask the same size as ``img`` (255 = foreground)."""
        x = self._prepare(img)
        try:
            out = self.session.run(None, {self.input_name: x})[0]
        except Exception as e:
            if self.provider == "CPUExecutionProvider":
                raise
            self.fallback_reason = f"GPU failed ({type(e).__name__}); switched to CPU"
            self._open("CPUExecutionProvider")
            out = self.session.run(None, {self.input_name: x})[0]
        pred = out[0, 0] if out.ndim == 4 else out[0]
        pred = pred.astype(np.float32)
        if self.info.post == "sigmoid":
            pred = 1.0 / (1.0 + np.exp(-pred))
        else:
            lo, hi = float(pred.min()), float(pred.max())
            pred = (pred - lo) / max(hi - lo, 1e-6)
        m = Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8), "L")
        return m.resize(img.size, Image.Resampling.BILINEAR)
