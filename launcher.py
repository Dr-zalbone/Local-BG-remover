"""Entry point used by "Start BG Remover.bat".

In the portable package all third-party libraries live in ``deps/``:
``deps/common`` (pure-Python / version independent, incl. the ffmpeg binary)
and ``deps/cpXY`` (compiled for one Python version). This script puts the
right folders on ``sys.path`` and starts the UI (or the CLI with ``--cli``).
"""

import os
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
DEPS = os.path.join(ROOT, "deps")


def _error(msg: str) -> None:
    try:
        with open(os.path.join(ROOT, "error.log"), "w", encoding="utf-8") as f:
            f.write(msg)
    except OSError:
        pass
    print(msg, file=sys.stderr)
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("Local BG Remover", msg[-1500:])
        r.destroy()
    except Exception:
        pass


def _setup_path() -> None:
    if os.path.isdir(DEPS):
        tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
        vdir = os.path.join(DEPS, tag)
        if not os.path.isdir(vdir):
            have = sorted(d for d in os.listdir(DEPS) if d.startswith("cp"))
            supported = ", ".join(f"{d[2]}.{d[3:]}" for d in have)
            raise SystemExit(_error(
                f"This package includes libraries for Python {supported}, "
                f"but it was started with Python {sys.version_info[0]}.{sys.version_info[1]}.\n"
                f"Install one of the supported versions from python.org (or run the .bat file, "
                f"which offers to install it).") or 1)
        sys.path[0:0] = [vdir, os.path.join(DEPS, "common")]
    sys.path.insert(0, ROOT)


def main() -> int:
    _setup_path()
    args = sys.argv[1:]
    try:
        if args and args[0] == "--cli":
            from bgremover.cli import main as cli_main
            return cli_main(args[1:])
        from bgremover.app import main as app_main
        app_main(args)
        return 0
    except SystemExit:
        raise
    except Exception:
        _error("Local BG Remover crashed:\n\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
