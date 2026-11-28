# Local BG Remover

Remove the background from **pictures and videos** on your own computer with AI. Nothing is uploaded: all processing runs offline once a model is downloaded.

- Drag & drop (or browse for) images, videos or whole folders
- 9 AI models, from tiny and fast (U2-Net Lite, 5 MB) to very high quality (BiRefNet, ~1 GB). Each model **downloads automatically the first time you select it** and is then stored locally
- Backgrounds: transparent, solid color, a custom image, or a blurred copy of the original
- Video through **ffmpeg** (bundled): transparent WebM (VP9 + alpha), transparent MOV (ProRes 4444) or MP4 (H.264). The audio track is kept
- **GPU acceleration** on any DirectX 12 graphics card (AMD, NVIDIA, Intel) via DirectML, with automatic CPU fallback
- Video flicker reduction, mask-only export, before/after preview, batch processing

## Quick start (portable package, Windows 64-bit)

1. Download `LocalBGRemover-v1.1.0-win64.zip` from the [Releases](../../releases) page and unzip it anywhere.
2. Double-click **`Start BG Remover.bat`**.
   - It needs **Python 3.12, 3.13 or 3.14**. If none is installed, it offers to install Python 3.14 for you via `winget`. (Python 3.15 is not supported yet because onnxruntime has no build for it.)
   - Everything else (onnxruntime with DirectML GPU support, numpy, Pillow, tkinterdnd2, ffmpeg) is already in the `deps` folder. Nothing gets installed into your Python.
3. Drop files into the window, pick a model, then press **Remove backgrounds**.

Results are saved next to the originals as `name_nobg.png` / `name_nobg.webm`, or in the folder you choose under **Save to**.

## Run from source

```bat
git clone https://github.com/Dr-zalbone/Local-BG-remover.git
cd Local-BG-remover
"Start BG Remover.bat"
```

On the first run the launcher creates a `.venv` and installs `requirements.txt`. To run it yourself: `pip install -r requirements.txt` and `python launcher.py`.

### Command line

```bat
python launcher.py --cli photo.jpg clip.mp4 --model u2netp --bg color --color #00ff00 --out results
python launcher.py --cli --help
```

## Models

| Model | Download | Notes |
|---|---|---|
| U2-Net Lite | 5 MB | Fastest; rough edges |
| Silueta | 44 MB | Fast, decent |
| **ISNet General** | 179 MB | Recommended default |
| U2-Net | 176 MB | Classic general model |
| U2-Net Human | 176 MB | People |
| ISNet Anime | 176 MB | Illustrations / anime |
| BiRefNet Lite | 224 MB | Detailed edges (hair), slower |
| BiRefNet | 973 MB | Best quality, very slow on CPU |
| BiRefNet Portrait | 973 MB | Best for portraits, very slow on CPU |

The models are the ONNX exports published by the [rembg](https://github.com/danielgatis/rembg) project. They are stored in the `models` folder next to the app (or `%LOCALAPPDATA%\LocalBGRemover\models` if that folder is read-only). Set `BGR_MODELS_DIR` to use another folder. Each model keeps its original license (U2-Net: Apache-2.0, ISNet: Apache-2.0, BiRefNet: MIT).

## GPU acceleration

Models run on the GPU through **DirectML**, which comes bundled (`onnxruntime-directml`) and works with any DirectX 12 GPU: AMD, NVIDIA and Intel. It needs no CUDA or other extra installs. **Settings → Run on** chooses:

- **Auto** (default): the GPU if available, otherwise the CPU. If the GPU fails with a model, it switches to the CPU on its own.
- **GPU** or **CPU only**: forced.

The CLI equivalent is `--device auto|gpu|cpu`.

Measured on an AMD Radeon RX 7700 XT, per 1080p frame:

| Model | GPU (DirectML) | CPU |
|---|---|---|
| U2-Net Lite | 22 ms | 209 ms |
| ISNet General | 98 ms | 834 ms |
| BiRefNet Lite | 2.7 s | 4.9 s |

## Building the package

```bat
py -3.14 build_package.py
```

This downloads the wheels for Python 3.12, 3.13 and 3.14 and writes `dist/LocalBGRemover-v1.1.0-win64.zip`.

## Tests

```bat
python -m unittest discover -s tests -v
```
