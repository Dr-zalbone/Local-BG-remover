"""Build the portable Windows package (everything except Python itself and the models).

    py -3.14 build_package.py            -> dist/LocalBGRemover-v1.0.0-win64.zip

Layout of the package:
    Start BG Remover.bat   launcher (finds/installs Python, starts the app)
    launcher.py            sets sys.path to the bundled libraries
    bgremover/             application code
    deps/common/           version-independent libraries (+ ffmpeg binary)
    deps/cp312|cp313|cp314 compiled libraries for each supported Python
    models/                empty; models are downloaded on first use
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bgremover import __version__  # noqa: E402

PY_VERSIONS = ["3.12", "3.13", "3.14"]
PLATFORM = "win_amd64"
REQUIREMENTS = ROOT / "requirements.txt"
BUILD = ROOT / "build"
DIST = ROOT / "dist"
NAME = f"LocalBGRemover-v{__version__}-win64"
VERSION_TAG = re.compile(r"-cp3\d+-(cp3\d+t?|abi3|none)-")


def pip(*args: str) -> None:
    cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check", *args]
    print("  $", " ".join(cmd[3:]))
    subprocess.run(cmd, check=True)


def is_version_specific(wheel: Path) -> bool:
    m = VERSION_TAG.search(wheel.name)
    return bool(m) and m.group(1).startswith("cp")  # cp312-cp312 etc.; abi3 / none are shared


def install_wheels(wheels: list[Path], target: Path, pyver: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    pip("install", "--no-deps", "--no-compile", "--only-binary=:all:", "--target", str(target),
        "--python-version", pyver, "--platform", PLATFORM, "--implementation", "cp",
        *map(str, wheels))


def main() -> int:
    pkg = BUILD / NAME
    if BUILD.exists():
        shutil.rmtree(BUILD)
    pkg.mkdir(parents=True)

    common_done: set[str] = set()
    for ver in PY_VERSIONS:
        tag = "cp" + ver.replace(".", "")
        wheel_dir = BUILD / "wheels" / tag
        print(f"[{tag}] downloading wheels")
        pip("download", "--only-binary=:all:", "--python-version", ver, "--platform", PLATFORM,
            "--implementation", "cp", "-r", str(REQUIREMENTS), "-d", str(wheel_dir))
        wheels = sorted(wheel_dir.glob("*.whl"))
        specific = [w for w in wheels if is_version_specific(w)]
        shared = [w for w in wheels if not is_version_specific(w) and w.name not in common_done]
        print(f"[{tag}] installing {len(specific)} version-specific wheels")
        install_wheels(specific, pkg / "deps" / tag, ver)
        if shared:
            print(f"[{tag}] installing {len(shared)} shared wheels into deps/common")
            install_wheels(shared, pkg / "deps" / "common", ver)
            common_done.update(w.name for w in shared)

    # tidy: console-script launchers and caches are not needed
    for d in list((pkg / "deps").glob("*/bin")) + list((pkg / "deps").rglob("__pycache__")):
        shutil.rmtree(d, ignore_errors=True)

    print("copying app")
    shutil.copytree(ROOT / "bgremover", pkg / "bgremover",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("launcher.py", "Start BG Remover.bat", "README.md", "LICENSE", "requirements.txt"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, pkg / f)
    (pkg / "models").mkdir()
    (pkg / "models" / "README.txt").write_text(
        "AI models are downloaded here automatically the first time you select them.\n", "utf-8")

    DIST.mkdir(exist_ok=True)
    zip_path = DIST / f"{NAME}.zip"
    zip_path.unlink(missing_ok=True)
    print(f"zipping -> {zip_path}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(pkg))
    print(f"done: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
