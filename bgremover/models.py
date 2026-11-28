"""Model registry and on-demand downloader.

Models are ONNX exports published in the rembg project's model release.
They are downloaded the first time they are needed and cached in the
``models`` folder next to the app (or in %LOCALAPPDATA% if that folder is
not writable). Set ``BGR_MODELS_DIR`` to override the location.
"""

from __future__ import annotations

import os
import sys
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import __version__

BASE_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelInfo:
    key: str
    label: str
    filename: str
    size: int  # exact size in bytes, used to verify the download
    input_size: int
    mean: tuple
    std: tuple
    post: str  # "minmax" or "sigmoid"
    description: str

    @property
    def url(self) -> str:
        return BASE_URL + self.filename

    @property
    def size_mb(self) -> int:
        return round(self.size / 1_000_000)


MODELS: list[ModelInfo] = [
    ModelInfo("u2netp", "U2-Net Lite (fastest)", "u2netp.onnx", 4_574_861, 320,
              IMAGENET_MEAN, IMAGENET_STD, "minmax",
              "Tiny and very fast. Rougher edges. Good for quick previews and long videos."),
    ModelInfo("silueta", "Silueta (fast)", "silueta.onnx", 44_173_029, 320,
              IMAGENET_MEAN, IMAGENET_STD, "minmax",
              "Compact U2-Net variant. Fast with decent quality."),
    ModelInfo("isnet-general-use", "ISNet General (recommended)", "isnet-general-use.onnx", 178_648_008, 1024,
              (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), "minmax",
              "Good all-round quality for objects, products and people."),
    ModelInfo("u2net", "U2-Net (classic)", "u2net.onnx", 175_997_641, 320,
              IMAGENET_MEAN, IMAGENET_STD, "minmax",
              "The classic general-purpose model."),
    ModelInfo("u2net_human_seg", "U2-Net Human (people)", "u2net_human_seg.onnx", 175_997_641, 320,
              IMAGENET_MEAN, IMAGENET_STD, "minmax",
              "Trained for people / full-body human segmentation."),
    ModelInfo("isnet-anime", "ISNet Anime (illustrations)", "isnet-anime.onnx", 176_069_933, 1024,
              (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), "minmax",
              "For anime and cartoon characters."),
    ModelInfo("birefnet-lite", "BiRefNet Lite (high quality)", "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
              224_005_088, 1024, IMAGENET_MEAN, IMAGENET_STD, "sigmoid",
              "Sharp, detailed edges (hair, fur). Slower."),
    ModelInfo("birefnet-general", "BiRefNet (best, very slow)", "BiRefNet-general-epoch_244.onnx",
              972_666_916, 1024, IMAGENET_MEAN, IMAGENET_STD, "sigmoid",
              "Highest quality. ~1 GB download and slow on CPU - best for single images."),
    ModelInfo("birefnet-portrait", "BiRefNet Portrait (best for people)", "BiRefNet-portrait-epoch_150.onnx",
              972_666_916, 1024, IMAGENET_MEAN, IMAGENET_STD, "sigmoid",
              "Highest quality for portraits. ~1 GB download, slow on CPU."),
]

MODELS_BY_KEY = {m.key: m for m in MODELS}
DEFAULT_MODEL = "isnet-general-use"


def app_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _is_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


_models_dir_cache: Optional[Path] = None


def models_dir() -> Path:
    global _models_dir_cache
    env = os.environ.get("BGR_MODELS_DIR")
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if _models_dir_cache is None:
        local = app_root() / "models"
        if _is_writable(local):
            _models_dir_cache = local
        else:
            base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
            _models_dir_cache = base / "LocalBGRemover" / "models"
            _models_dir_cache.mkdir(parents=True, exist_ok=True)
    return _models_dir_cache


def model_path(info: ModelInfo) -> Path:
    return models_dir() / info.filename


def is_downloaded(info: ModelInfo) -> bool:
    p = model_path(info)
    return p.is_file() and p.stat().st_size == info.size


class DownloadCancelled(Exception):
    pass


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def download(info: ModelInfo,
             progress: Optional[Callable[[int, int], None]] = None,
             cancel: Optional[threading.Event] = None) -> Path:
    """Download a model if it is not already present. Resumes partial downloads.

    ``progress(done_bytes, total_bytes)`` is called periodically.
    """
    with _lock_for(info.key):
        dest = model_path(info)
        if is_downloaded(info):
            return dest
        part = dest.with_suffix(dest.suffix + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > info.size:
            part.unlink()
            have = 0

        headers = {"User-Agent": f"LocalBGRemover/{__version__}"}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(info.url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            if have and resp.status != 206:  # server ignored the range: start over
                have = 0
            mode = "ab" if have else "wb"
            done = have
            with open(part, mode) as f:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise DownloadCancelled()
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, info.size)

        if part.stat().st_size != info.size:
            got = part.stat().st_size
            part.unlink(missing_ok=True)
            raise IOError(f"Download of {info.filename} is incomplete ({got} of {info.size} bytes). "
                          "Please try again.")
        os.replace(part, dest)
        return dest


if __name__ == "__main__":  # python -m bgremover.models [key ...]  -> pre-download models
    keys = sys.argv[1:] or [DEFAULT_MODEL]
    for k in keys:
        m = MODELS_BY_KEY[k]
        print(f"Downloading {m.label} ({m.size_mb} MB) ...")
        download(m, lambda d, t: print(f"\r  {d * 100 // t}%", end="", flush=True))
        print(f"\n  saved to {model_path(m)}")
