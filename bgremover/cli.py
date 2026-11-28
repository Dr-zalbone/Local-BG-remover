"""Command-line interface (headless batch use and testing).

    python -m bgremover.cli photo.jpg clip.mp4 --model u2netp --out results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .engine import Remover
from .media import VIDEO_FORMATS, Background, kind_of, process_image, process_video
from .models import DEFAULT_MODEL, MODELS_BY_KEY, download, is_downloaded


def parse_color(s: str) -> tuple:
    s = s.lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError("color must look like #RRGGBB")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bgremover", description="Local AI background remover")
    p.add_argument("inputs", nargs="+", help="image / video files")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS_BY_KEY))
    p.add_argument("--out", help="output folder (default: next to each input)")
    p.add_argument("--bg", default="transparent", choices=["transparent", "color", "image", "blur"])
    p.add_argument("--color", type=parse_color, default=(255, 255, 255), help="#RRGGBB for --bg color")
    p.add_argument("--bg-image", help="background image for --bg image")
    p.add_argument("--video-format", default="webm", choices=sorted(VIDEO_FORMATS))
    p.add_argument("--smooth", type=float, default=0.0, help="video mask smoothing 0..0.9")
    p.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"],
                   help="auto = GPU (DirectML) if available, else CPU")
    p.add_argument("--mask-only", action="store_true", help="write the black/white mask instead")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)

    info = MODELS_BY_KEY[a.model]
    if not is_downloaded(info):
        print(f"Downloading model {info.label} ({info.size_mb} MB)...")
        download(info, lambda d, t: print(f"\r  {d * 100 // t}%", end="", flush=True))
        print()
    remover = Remover(info, device=a.device)
    print(f"Running on: {remover.device}" + (f" ({remover.fallback_reason})" if remover.fallback_reason else ""))
    bg = Background(a.bg, a.color, a.bg_image)
    failures = 0
    for item in a.inputs:
        kind = kind_of(item)
        try:
            if kind == "image":
                out, _, _ = process_image(item, a.out, remover, bg, a.mask_only)
            elif kind == "video":
                out = process_video(item, a.out, remover, bg, a.video_format,
                                    progress=lambda n, t: print(f"\r  frame {n}/{t}", end="", flush=True),
                                    smooth=a.smooth, mask_only=a.mask_only)
                print()
            else:
                print(f"skip (unsupported type): {item}")
                failures += 1
                continue
            print(f"OK  {item} -> {out}")
        except Exception as e:  # keep going with the rest of the batch
            failures += 1
            print(f"ERR {item}: {e}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
