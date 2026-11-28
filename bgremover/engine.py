"""ONNX inference: image -> alpha mask."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .models import ModelInfo, model_path


class Remover:
    """Wraps one ONNX model and turns RGB images into alpha masks."""

    def __init__(self, info: ModelInfo, path: Optional[Path] = None):
        import onnxruntime as ort

        self.info = info
        path = Path(path) if path else model_path(info)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self._mean = np.array(info.mean, dtype=np.float32)
        self._std = np.array(info.std, dtype=np.float32)

    def _prepare(self, img: Image.Image) -> np.ndarray:
        s = self.info.input_size
        im = img.convert("RGB").resize((s, s), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        a = a / max(float(a.max()), 1e-6)
        a = (a - self._mean) / self._std
        return a.transpose(2, 0, 1)[None].astype(np.float32)

    def mask(self, img: Image.Image) -> Image.Image:
        """Return an 8-bit 'L' mask the same size as ``img`` (255 = foreground)."""
        out = self.session.run(None, {self.input_name: self._prepare(img)})[0]
        pred = out[0, 0] if out.ndim == 4 else out[0]
        pred = pred.astype(np.float32)
        if self.info.post == "sigmoid":
            pred = 1.0 / (1.0 + np.exp(-pred))
        else:
            lo, hi = float(pred.min()), float(pred.max())
            pred = (pred - lo) / max(hi - lo, 1e-6)
        m = Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8), "L")
        return m.resize(img.size, Image.Resampling.BILINEAR)
