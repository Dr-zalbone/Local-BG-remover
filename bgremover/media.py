"""Image and video I/O (Pillow + ffmpeg) and compositing."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif", ".jfif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".gif", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp", ".ts"}

# Video output formats: key -> (label, extension, supports transparency)
VIDEO_FORMATS = {
    "webm": ("WebM VP9 (transparent)", ".webm", True),
    "mov": ("MOV ProRes 4444 (transparent, large)", ".mov", True),
    "mp4": ("MP4 H.264 (no transparency)", ".mp4", False),
}

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class Cancelled(Exception):
    pass


def kind_of(path) -> Optional[str]:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return None


_ffmpeg_cache: Optional[str] = None


def ffmpeg_exe() -> str:
    """Locate ffmpeg: env override, the binary bundled in imageio-ffmpeg, or PATH."""
    global _ffmpeg_cache
    if _ffmpeg_cache:
        return _ffmpeg_cache
    exe = os.environ.get("BGR_FFMPEG")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found. Reinstall the package or install ffmpeg.")
    _ffmpeg_cache = exe
    return exe


# --------------------------------------------------------------------------- background

@dataclass
class Background:
    mode: str = "transparent"  # transparent | color | image | blur
    color: tuple = (255, 255, 255)
    image_path: Optional[str] = None
    blur_radius: int = 20

    @property
    def transparent(self) -> bool:
        return self.mode == "transparent"


class Compositor:
    """Applies a mask to a frame according to a Background. Caches the resized bg image."""

    def __init__(self, bg: Background):
        self.bg = bg
        self._bg_cache: dict = {}

    def _bg_array(self, frame: Image.Image) -> np.ndarray:
        w, h = frame.size
        if self.bg.mode == "color":
            key = ("color", w, h)
            if key not in self._bg_cache:
                self._bg_cache[key] = np.broadcast_to(
                    np.array(self.bg.color[:3], dtype=np.float32), (h, w, 3))
            return self._bg_cache[key]
        if self.bg.mode == "image":
            key = ("image", w, h)
            if key not in self._bg_cache:
                bgimg = ImageOps.exif_transpose(Image.open(self.bg.image_path)).convert("RGB")
                bgimg = ImageOps.fit(bgimg, (w, h), Image.Resampling.LANCZOS)
                self._bg_cache[key] = np.asarray(bgimg, dtype=np.float32)
            return self._bg_cache[key]
        if self.bg.mode == "blur":
            return np.asarray(frame.convert("RGB").filter(ImageFilter.GaussianBlur(self.bg.blur_radius)),
                              dtype=np.float32)
        raise ValueError(f"unknown background mode {self.bg.mode}")

    def apply(self, frame: Image.Image, mask: Image.Image) -> Image.Image:
        """Return RGBA (transparent mode) or RGB image."""
        rgb = frame.convert("RGB")
        if self.bg.transparent:
            out = rgb.copy()
            out.putalpha(mask)
            return out
        fg = np.asarray(rgb, dtype=np.float32)
        a = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
        bg = self._bg_array(rgb)
        comp = fg * a + bg * (1.0 - a)
        return Image.fromarray(np.clip(comp + 0.5, 0, 255).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------- paths

def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    i = 1
    while True:
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
        i += 1


def output_path_for(src: Path, out_dir: Optional[Path], ext: str) -> Path:
    folder = Path(out_dir) if out_dir else src.parent
    folder.mkdir(parents=True, exist_ok=True)
    return unique_path(folder / f"{src.stem}_nobg{ext}")


# --------------------------------------------------------------------------- images

def load_image(path) -> Image.Image:
    """Open an image with Pillow (EXIF-rotated); fall back to ffmpeg for formats Pillow lacks."""
    try:
        img = Image.open(path)
        img.load()
        return ImageOps.exif_transpose(img)
    except Exception:
        cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-frames:v", "1",
               "-f", "image2pipe", "-vcodec", "png", "-"]
        res = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"Cannot read image {Path(path).name}: "
                               f"{res.stderr.decode(errors='replace').strip()[-300:]}")
        return Image.open(io.BytesIO(res.stdout))


def process_image(src, out_dir, remover, bg: Background, mask_only: bool = False):
    """Remove the background of one image. Returns (output_path, original, result)."""
    src = Path(src)
    original = load_image(src)
    rgb = original.convert("RGB")
    mask = remover.mask(rgb)
    if mask_only:
        result = mask
    else:
        result = Compositor(bg).apply(rgb, mask)
    out = output_path_for(src, out_dir, ".png")
    result.save(out, optimize=False)
    return out, rgb, result


# --------------------------------------------------------------------------- video

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: str
    duration: float
    has_audio: bool

    @property
    def est_frames(self) -> int:
        try:
            return max(1, int(round(self.duration * float(self.fps))))
        except ValueError:
            return 1


def probe_video(path) -> VideoInfo:
    ff = ffmpeg_exe()
    res = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True,
                         creationflags=_NO_WINDOW)
    text = res.stderr.decode(errors="replace")
    vline = next((ln for ln in text.splitlines() if re.search(r"Stream #\S+.*: Video:", ln)), None)
    if vline is None:
        raise RuntimeError(f"No video stream found in {Path(path).name}")
    m = re.search(r"([\d.]+) fps", vline) or re.search(r"([\d.]+)k? tbr", vline)
    fps = m.group(1) if m else "25"
    if float(fps) <= 0 or float(fps) > 240:
        fps = "25"
    d = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
    duration = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else 0.0
    has_audio = bool(re.search(r"Stream #\S+.*: Audio:", text))

    # Decode one frame to learn the real (post auto-rotation) frame size.
    first = subprocess.run([ff, "-v", "error", "-i", str(path), "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"],
                           capture_output=True, creationflags=_NO_WINDOW)
    if first.returncode != 0 or not first.stdout:
        raise RuntimeError(f"Cannot decode {Path(path).name}: "
                           f"{first.stderr.decode(errors='replace').strip()[-300:]}")
    w, h = Image.open(io.BytesIO(first.stdout)).size
    return VideoInfo(w, h, fps, duration, has_audio)


def _encoder_args(fmt: str, transparent: bool, has_audio: bool) -> list[str]:
    even = ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
    if fmt == "webm":
        v = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p" if transparent else "yuv420p",
             "-b:v", "0", "-crf", "30", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"] + even
        if transparent:
            v += ["-auto-alt-ref", "0", "-metadata:s:v:0", "alpha_mode=1"]
        a = ["-c:a", "libopus", "-b:a", "128k"]
    elif fmt == "mov":
        v = ["-c:v", "prores_ks", "-profile:v", "4444" if transparent else "3",
             "-pix_fmt", "yuva444p10le" if transparent else "yuv422p10le", "-vendor", "apl0"]
        a = ["-c:a", "aac", "-b:a", "192k"]
    elif fmt == "mp4":
        v = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
             "-movflags", "+faststart"] + even
        a = ["-c:a", "aac", "-b:a", "192k"]
    else:
        raise ValueError(f"unknown video format {fmt}")
    return v + (a if has_audio else [])


def process_video(src, out_dir, remover, bg: Background, fmt: str = "webm",
                  progress: Optional[Callable[[int, int], None]] = None,
                  preview: Optional[Callable[[Image.Image, Image.Image], None]] = None,
                  cancel: Optional[threading.Event] = None,
                  smooth: float = 0.0, mask_only: bool = False) -> Path:
    """Remove the background of every frame and re-encode with ffmpeg (audio is kept).

    ``smooth`` (0..0.9) blends each mask with the previous one to reduce flicker.
    """
    src = Path(src)
    info = probe_video(src)
    _, ext, fmt_alpha = VIDEO_FORMATS[fmt]
    if mask_only:
        bg = Background("color")  # unused; mask frames are written as grey RGB
    elif bg.transparent and not fmt_alpha:
        bg = Background("color", (0, 255, 0))  # MP4 cannot hold alpha: green screen instead
    transparent = bg.transparent and not mask_only
    out = output_path_for(src, out_dir, ext)

    ff = ffmpeg_exe()
    w, h = info.width, info.height
    frame_bytes = w * h * 3
    dec_cmd = [ff, "-v", "error", "-i", str(src), "-map", "0:v:0", "-r", info.fps,
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    enc_cmd = [ff, "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "rgba" if transparent else "rgb24",
               "-s", f"{w}x{h}", "-r", info.fps, "-i", "-"]
    if info.has_audio:
        enc_cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?", "-shortest"]
    enc_cmd += _encoder_args(fmt, transparent, info.has_audio) + [str(out)]

    dec_err = tempfile.TemporaryFile()
    enc_err = tempfile.TemporaryFile()
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=dec_err,
                           creationflags=_NO_WINDOW, bufsize=frame_bytes)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=enc_err,
                           creationflags=_NO_WINDOW)
    comp = Compositor(bg)
    total = info.est_frames
    n = 0
    prev_mask = None
    ok = False
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            buf = dec.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = Image.frombuffer("RGB", (w, h), buf, "raw", "RGB", 0, 1)
            mask = remover.mask(frame)
            if smooth > 0 and prev_mask is not None:
                mask = Image.blend(mask, prev_mask, smooth)
            prev_mask = mask
            result = mask.convert("RGB") if mask_only else comp.apply(frame, mask)
            try:
                enc.stdin.write(result.tobytes())
            except (BrokenPipeError, OSError):
                break
            n += 1
            if progress:
                progress(n, max(total, n))
            if preview and (n == 1 or n % 10 == 0):
                preview(frame, result)
        enc.stdin.close()
        enc.wait()
        dec.wait()
        if enc.returncode != 0 or n == 0:
            enc_err.seek(0)
            dec_err.seek(0)
            msg = (enc_err.read() + dec_err.read()).decode(errors="replace").strip()[-600:]
            raise RuntimeError(f"ffmpeg failed on {src.name} ({n} frames): {msg or 'no frames decoded'}")
        ok = True
        return out
    finally:
        for p in (dec, enc):
            if p.poll() is None:
                p.kill()
                p.wait()
        for stream in (dec.stdout, enc.stdin):
            try:
                stream.close()
            except OSError:
                pass
        dec_err.close()
        enc_err.close()
        if not ok:
            try:
                out.unlink(missing_ok=True)
            except OSError:
                pass
