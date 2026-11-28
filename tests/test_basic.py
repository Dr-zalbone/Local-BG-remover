"""Basic end-to-end tests.  Run:  python -m unittest discover -s tests -v

Uses the small ``u2netp`` model (4.6 MB, downloaded on first run) and a
synthetic test video generated with the bundled ffmpeg.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bgremover.engine import Remover, available_gpu_provider  # noqa: E402
from bgremover.media import (Background, Compositor, ffmpeg_exe, kind_of, probe_video,  # noqa: E402
                             process_image, process_video)
from bgremover.models import MODELS, MODELS_BY_KEY, download, is_downloaded  # noqa: E402


def make_test_image(path: Path, size=(320, 240)) -> None:
    """A red disc on a plain white background."""
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    w, h = size
    d.ellipse((w * 0.3, h * 0.2, w * 0.7, h * 0.8), fill=(220, 30, 30))
    img.save(path)


class TestBasics(unittest.TestCase):
    def test_registry(self):
        self.assertTrue(len(MODELS) >= 5)
        for m in MODELS:
            self.assertTrue(m.url.startswith("https://"))
            self.assertIn(m.post, ("minmax", "sigmoid"))
            self.assertGreater(m.size, 1_000_000)

    def test_kind_of(self):
        self.assertEqual(kind_of("a.JPG"), "image")
        self.assertEqual(kind_of("a.mp4"), "video")
        self.assertIsNone(kind_of("a.txt"))

    def test_composite_color(self):
        frame = Image.new("RGB", (4, 4), (200, 0, 0))
        mask = Image.new("L", (4, 4), 0)
        out = Compositor(Background("color", (0, 0, 255))).apply(frame, mask)
        self.assertEqual(out.getpixel((0, 0)), (0, 0, 255))
        mask = Image.new("L", (4, 4), 255)
        out = Compositor(Background("color", (0, 0, 255))).apply(frame, mask)
        self.assertEqual(out.getpixel((0, 0)), (200, 0, 0))

    def test_composite_transparent(self):
        frame = Image.new("RGB", (4, 4), (10, 20, 30))
        mask = Image.new("L", (4, 4), 128)
        out = Compositor(Background()).apply(frame, mask)
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((1, 1)), (10, 20, 30, 128))

    def test_ffmpeg_present(self):
        self.assertTrue(Path(ffmpeg_exe()).exists())


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = MODELS_BY_KEY["u2netp"]
        if not is_downloaded(cls.info):
            download(cls.info)
        cls.remover = Remover(cls.info)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @unittest.skipUnless(available_gpu_provider(), "no GPU execution provider")
    def test_gpu_matches_cpu(self):
        src = self.dir / "disc_gpu.png"
        make_test_image(src)
        img = Image.open(src).convert("RGB")
        gpu = Remover(self.info, device="gpu")
        self.assertTrue(gpu.device.startswith("GPU"), gpu.fallback_reason)
        cpu = Remover(self.info, device="cpu")
        self.assertEqual(cpu.device, "CPU")
        diff = np.abs(np.asarray(gpu.mask(img), np.float32) - np.asarray(cpu.mask(img), np.float32))
        self.assertLess(diff.mean(), 2.0)

    def test_image_transparent(self):
        src = self.dir / "disc.png"
        make_test_image(src)
        out, _, res = process_image(src, self.dir / "out", self.remover, Background())
        self.assertTrue(out.exists())
        img = Image.open(out)
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.size, (320, 240))
        a = np.asarray(img)[..., 3]
        self.assertGreater(a[120, 160], 128, "center of the disc should be kept")
        self.assertLess(a[5, 5], 128, "corner (background) should be removed")

    def test_video_webm_with_audio(self):
        src = self.dir / "clip.mp4"
        subprocess.run([ffmpeg_exe(), "-y", "-v", "error",
                        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=1",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)],
                       check=True)
        info = probe_video(src)
        self.assertEqual((info.width, info.height), (160, 120))
        self.assertTrue(info.has_audio)
        for fmt in ("webm", "mp4", "mov"):
            with self.subTest(fmt=fmt):
                out = process_video(src, self.dir / "out", self.remover, Background(), fmt, smooth=0.5)
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                res = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(out)],
                                     capture_output=True, text=True)
                self.assertIn("Audio:", res.stderr)
                if fmt in ("webm", "mov"):
                    # decode the first frame with alpha and check the background is transparent
                    dec = ["-c:v", "libvpx-vp9"] if fmt == "webm" else []
                    png = subprocess.run([ffmpeg_exe(), "-v", "error", *dec, "-i", str(out),
                                          "-frames:v", "1", "-pix_fmt", "rgba", "-f", "image2pipe",
                                          "-vcodec", "png", "-"], capture_output=True, check=True).stdout
                    import io
                    frame = Image.open(io.BytesIO(png))
                    self.assertEqual(frame.mode, "RGBA")
                    alpha = np.asarray(frame)[..., 3]
                    self.assertLess(alpha.min(), 255, "video should contain transparent pixels")


if __name__ == "__main__":
    unittest.main(verbosity=2)
