"""Tkinter desktop UI with drag & drop."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

from PIL import Image, ImageTk

from . import APP_NAME, __version__
from .media import VIDEO_FORMATS, Background, Cancelled, kind_of, load_image, process_image, process_video
from .models import (DEFAULT_MODEL, MODELS, MODELS_BY_KEY, DownloadCancelled, download, is_downloaded,
                     models_dir)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except Exception:  # drag & drop is optional; browsing still works
    HAS_DND = False

PREVIEW_W, PREVIEW_H = 380, 280
DEVICE_LABELS = {"auto": "Auto (GPU if available)", "gpu": "GPU", "cpu": "CPU only"}


def settings_file() -> Path:
    base = Path(os.environ.get("APPDATA") or Path.home())
    return base / "LocalBGRemover" / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_file().read_text("utf-8"))
    except Exception:
        return {}


def save_settings(data: dict) -> None:
    try:
        f = settings_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data, indent=2), "utf-8")
    except OSError:
        pass


def checkerboard(w: int, h: int, cell: int = 10) -> Image.Image:
    import numpy as np
    yy, xx = np.mgrid[0:h, 0:w]
    tile = (((xx // cell) + (yy // cell)) % 2).astype(bool)
    arr = np.where(tile[..., None], np.uint8(200), np.uint8(235)).repeat(3, axis=2)
    return Image.fromarray(arr, "RGB")


def fit_preview(img: Image.Image) -> Image.Image:
    im = img.copy()
    im.thumbnail((PREVIEW_W, PREVIEW_H), Image.Resampling.LANCZOS)
    if im.mode in ("RGBA", "LA"):
        board = checkerboard(*im.size)
        board.paste(im, (0, 0), im)
        return board
    return im.convert("RGB")


def open_in_explorer(path: Path) -> None:
    try:
        if sys.platform == "win32":
            if path.is_file():
                subprocess.Popen(["explorer", "/select,", str(path)])
            else:
                os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R" if path.is_file() else "", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)])
    except Exception:
        pass


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.items: list[dict] = []  # {path, kind, status, out}
        self.remover = None
        self.remover_key = None
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self.dl_cancel = threading.Event()  # separate, so a cancelled run never aborts later downloads
        self.running = False
        self.downloading: set[str] = set()
        self.pending: dict = {}  # model key -> callback to run once its download finishes
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        s = load_settings()

        root.title(f"{APP_NAME} {__version__}")
        root.minsize(900, 640)
        self.model_var = tk.StringVar(value=s.get("model", DEFAULT_MODEL))
        if self.model_var.get() not in MODELS_BY_KEY:
            self.model_var.set(DEFAULT_MODEL)
        self.bg_mode = tk.StringVar(value=s.get("bg_mode", "transparent"))
        self.bg_color = tuple(s.get("bg_color", (255, 255, 255)))
        self.bg_image = tk.StringVar(value=s.get("bg_image", ""))
        self.video_fmt = tk.StringVar(value=s.get("video_fmt", "webm"))
        self.out_dir = tk.StringVar(value=s.get("out_dir", ""))
        self.smooth = tk.BooleanVar(value=s.get("smooth", True))
        self.mask_only = tk.BooleanVar(value=False)
        self.device = s.get("device", "auto") if s.get("device") in DEVICE_LABELS else "auto"
        self.remover_device = None
        self.status = tk.StringVar(value="Drop images or videos to get started.")

        self._build()
        self._refresh_model_status()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(80, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Drop.TLabel", font=("Segoe UI", 13), anchor="center", padding=10)
        style.configure("Hint.TLabel", foreground="#666666")
        style.configure("Big.TButton", font=("Segoe UI", 11, "bold"), padding=(18, 6))

        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(1, weight=1)

        # Drop zone
        self.drop = tk.Label(main, text="Drop pictures or videos here\nor click to browse",
                             font=("Segoe UI", 14), bg="#eef3fb", fg="#33507a", relief="groove",
                             bd=2, height=4, cursor="hand2")
        self.drop.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.drop.bind("<Button-1>", lambda e: self.browse_files())
        if HAS_DND:
            for w in (self.drop, self.root):
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self._on_drop)
                w.dnd_bind("<<DropEnter>>", lambda e: (self.drop.configure(bg="#d7e6fb"), e.action)[1])
                w.dnd_bind("<<DropLeave>>", lambda e: (self.drop.configure(bg="#eef3fb"), e.action)[1])
        else:
            self.drop.configure(text="Click to choose pictures or videos\n(drag & drop unavailable)")

        # Settings panel
        sp = ttk.LabelFrame(main, text="Settings", padding=10)
        sp.grid(row=0, column=1, rowspan=2, sticky="nsew")
        sp.columnconfigure(1, weight=1)
        r = 0
        ttk.Label(sp, text="AI model").grid(row=r, column=0, sticky="w")
        self.model_combo = ttk.Combobox(sp, state="readonly", width=34,
                                        values=[self._model_label(m) for m in MODELS])
        self.model_combo.grid(row=r, column=1, sticky="ew", pady=2)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        r += 1
        self.model_desc = ttk.Label(sp, text="", style="Hint.TLabel", wraplength=300, justify="left")
        self.model_desc.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.model_state = ttk.Label(sp, text="")
        self.model_state.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.dl_bar = ttk.Progressbar(sp, mode="determinate", maximum=1000)
        self.dl_bar.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(2, 8))
        r += 1

        ttk.Label(sp, text="Run on").grid(row=r, column=0, sticky="w")
        self.dev_combo = ttk.Combobox(sp, state="readonly", values=list(DEVICE_LABELS.values()))
        self.dev_combo.grid(row=r, column=1, sticky="ew", pady=2)
        self.dev_combo.current(list(DEVICE_LABELS).index(self.device))
        self.dev_combo.bind("<<ComboboxSelected>>",
                            lambda e: setattr(self, "device", list(DEVICE_LABELS)[self.dev_combo.current()]))
        r += 1
        self.dev_info = ttk.Label(sp, text=self._device_hint(), style="Hint.TLabel", wraplength=300)
        self.dev_info.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1

        ttk.Separator(sp).grid(row=r, column=0, columnspan=2, sticky="ew", pady=4)
        r += 1
        ttk.Label(sp, text="Background").grid(row=r, column=0, sticky="nw")
        bgf = ttk.Frame(sp)
        bgf.grid(row=r, column=1, sticky="w")
        ttk.Radiobutton(bgf, text="Transparent", value="transparent", variable=self.bg_mode).grid(
            row=0, column=0, sticky="w")
        ttk.Radiobutton(bgf, text="Color", value="color", variable=self.bg_mode).grid(row=1, column=0, sticky="w")
        self.color_swatch = tk.Label(bgf, width=4, relief="solid", bd=1, cursor="hand2")
        self.color_swatch.grid(row=1, column=1, padx=6, sticky="w")
        self.color_swatch.bind("<Button-1>", lambda e: self.pick_color())
        ttk.Radiobutton(bgf, text="Image", value="image", variable=self.bg_mode).grid(row=2, column=0, sticky="w")
        ttk.Button(bgf, text="Choose…", command=self.pick_bg_image, width=9).grid(row=2, column=1, padx=6, sticky="w")
        self.bg_image_label = ttk.Label(bgf, text="", style="Hint.TLabel", width=22)
        self.bg_image_label.grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(bgf, text="Blurred original", value="blur", variable=self.bg_mode).grid(
            row=4, column=0, columnspan=2, sticky="w")
        self._update_bg_widgets()
        self.bg_image.trace_add("write", lambda *a: self._update_bg_widgets())
        r += 1

        ttk.Separator(sp).grid(row=r, column=0, columnspan=2, sticky="ew", pady=6)
        r += 1
        ttk.Label(sp, text="Video output").grid(row=r, column=0, sticky="w")
        self.fmt_combo = ttk.Combobox(sp, state="readonly", values=[v[0] for v in VIDEO_FORMATS.values()])
        self.fmt_combo.grid(row=r, column=1, sticky="ew", pady=2)
        keys = list(VIDEO_FORMATS)
        self.fmt_combo.current(keys.index(self.video_fmt.get()) if self.video_fmt.get() in keys else 0)
        self.fmt_combo.bind("<<ComboboxSelected>>",
                            lambda e: self.video_fmt.set(keys[self.fmt_combo.current()]))
        r += 1
        ttk.Label(sp, text="MP4 with a transparent background gets a green screen.",
                  style="Hint.TLabel", wraplength=300).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ttk.Checkbutton(sp, text="Reduce flicker in videos", variable=self.smooth).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(4, 0))
        r += 1
        ttk.Checkbutton(sp, text="Export mask only (black & white)", variable=self.mask_only).grid(
            row=r, column=0, columnspan=2, sticky="w")
        r += 1

        ttk.Separator(sp).grid(row=r, column=0, columnspan=2, sticky="ew", pady=6)
        r += 1
        ttk.Label(sp, text="Save to").grid(row=r, column=0, sticky="w")
        of = ttk.Frame(sp)
        of.grid(row=r, column=1, sticky="ew")
        of.columnconfigure(0, weight=1)
        self.out_label = ttk.Label(of, text="", width=24)
        self.out_label.grid(row=0, column=0, sticky="w")
        ttk.Button(of, text="…", width=3, command=self.pick_out_dir).grid(row=0, column=1)
        ttk.Button(of, text="Reset", width=6, command=lambda: self.out_dir.set("")).grid(row=0, column=2, padx=(4, 0))
        self.out_dir.trace_add("write", lambda *a: self._update_out_label())
        self._update_out_label()
        r += 1

        # File list + previews
        left = ttk.Frame(main)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 10), pady=(10, 0))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        cols = ("type", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="tree headings", height=6, selectmode="browse")
        self.tree.heading("#0", text="File")
        self.tree.heading("type", text="Type")
        self.tree.heading("status", text="Status")
        self.tree.column("#0", width=300)
        self.tree.column("type", width=60, anchor="center")
        self.tree.column("status", width=160)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<Double-1>", self._on_double_click)
        self.tree.bind("<Delete>", lambda e: self.remove_selected())

        lb = ttk.Frame(left)
        lb.grid(row=1, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Button(lb, text="Add files…", command=self.browse_files).pack(side="left")
        ttk.Button(lb, text="Add folder…", command=self.browse_folder).pack(side="left", padx=4)
        ttk.Button(lb, text="Remove", command=self.remove_selected).pack(side="left")
        ttk.Button(lb, text="Clear", command=self.clear_items).pack(side="left", padx=4)

        pv = ttk.Frame(left)
        pv.grid(row=2, column=0, columnspan=2, sticky="ew")
        for i, title in enumerate(("Original", "Result")):
            f = ttk.LabelFrame(pv, text=title, padding=4)
            f.grid(row=0, column=i, padx=(0 if i == 0 else 6, 0), sticky="nsew")
            pv.columnconfigure(i, weight=1)
            c = tk.Canvas(f, width=PREVIEW_W, height=PREVIEW_H, bg="#f4f4f4", highlightthickness=0)
            c.pack(fill="both", expand=True)
            setattr(self, "pv_" + title.lower(), c)

        # Bottom bar
        bottom = ttk.Frame(main)
        bottom.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        bottom.columnconfigure(0, weight=1)
        self.bar = ttk.Progressbar(bottom, mode="determinate", maximum=1000)
        self.bar.grid(row=0, column=0, sticky="ew")
        self.start_btn = ttk.Button(bottom, text="Remove backgrounds", style="Big.TButton", command=self.start)
        self.start_btn.grid(row=0, column=1, padx=(10, 0))
        self.cancel_btn = ttk.Button(bottom, text="Cancel", command=self.cancel_run, state="disabled")
        self.cancel_btn.grid(row=0, column=2, padx=(6, 0))
        self.open_btn = ttk.Button(bottom, text="Open output", command=self.open_output)
        self.open_btn.grid(row=0, column=3, padx=(6, 0))
        ttk.Label(bottom, textvariable=self.status).grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))

    # ------------------------------------------------------------------ helpers
    def _model_label(self, m) -> str:
        mark = "  ✓" if is_downloaded(m) else f"  ({m.size_mb} MB download)"
        return m.label + mark

    def _refresh_model_status(self):
        m = MODELS_BY_KEY[self.model_var.get()]
        self.model_combo.configure(values=[self._model_label(x) for x in MODELS])
        self.model_combo.current(MODELS.index(m))
        self.model_desc.configure(text=m.description)
        if is_downloaded(m):
            self.model_state.configure(text="✓ Ready (stored on this computer)", foreground="#1b7a2e")
            self.dl_bar["value"] = 1000
        elif m.key in self.downloading:
            self.model_state.configure(text="Downloading…", foreground="#33507a")
        else:
            self.model_state.configure(
                text=f"Not downloaded yet ({m.size_mb} MB). It downloads automatically when used.",
                foreground="#9a6700")
            self.dl_bar["value"] = 0

    def _device_hint(self) -> str:
        from .engine import available_gpu_provider
        prov = available_gpu_provider()
        if prov is None:
            return "No GPU runtime found: models run on the CPU."
        name = {"DmlExecutionProvider": "DirectML", "CUDAExecutionProvider": "CUDA"}[prov]
        return f"GPU acceleration available ({name}). Auto uses the GPU and falls back to the CPU."

    def _update_bg_widgets(self):
        self.color_swatch.configure(bg="#%02x%02x%02x" % tuple(self.bg_color[:3]))
        name = Path(self.bg_image.get()).name if self.bg_image.get() else "(no image chosen)"
        self.bg_image_label.configure(text=name)

    def _update_out_label(self):
        d = self.out_dir.get()
        self.out_label.configure(text=(Path(d).name or d) if d else "Same folder as input")

    def _settings(self) -> dict:
        return {"model": self.model_var.get(), "bg_mode": self.bg_mode.get(), "bg_color": list(self.bg_color),
                "bg_image": self.bg_image.get(), "video_fmt": self.video_fmt.get(),
                "out_dir": self.out_dir.get(), "smooth": self.smooth.get(), "device": self.device}

    def _show(self, canvas: tk.Canvas, img: Image.Image | None, key: str):
        canvas.delete("all")
        if img is None:
            self._photos.pop(key, None)
            return
        photo = ImageTk.PhotoImage(fit_preview(img))
        self._photos[key] = photo
        canvas.create_image(PREVIEW_W // 2, PREVIEW_H // 2, image=photo, anchor="center")

    @property
    def busy(self) -> bool:
        return self.running or (self.worker is not None and self.worker.is_alive())

    # ------------------------------------------------------------------ file list
    def add_paths(self, paths):
        added = skipped = 0
        known = {str(i["path"]).lower() for i in self.items}
        for p in paths:
            p = Path(p)
            if p.is_dir():
                self.add_paths(sorted(x for x in p.iterdir() if x.is_file()))
                continue
            kind = kind_of(p)
            if not kind or not p.is_file():
                skipped += 1
                continue
            if str(p).lower() in known:
                continue
            known.add(str(p).lower())
            iid = self.tree.insert("", "end", text=p.name, values=(kind, "Waiting"))
            self.items.append({"iid": iid, "path": p, "kind": kind, "status": "Waiting", "out": None})
            added += 1
        if added:
            self.status.set(f"{len(self.items)} file(s) in the list. Press “Remove backgrounds”.")
            if not self.tree.selection():
                self.tree.selection_set(self.items[-added]["iid"])
        elif skipped:
            self.status.set("Those files are not supported pictures or videos.")

    def _on_drop(self, event):
        self.drop.configure(bg="#eef3fb")
        self.add_paths(self.root.tk.splitlist(event.data))
        return event.action

    def browse_files(self):
        img = " ".join("*" + e for e in sorted({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
                                                 ".avif", ".heic"}))
        vid = " ".join("*" + e for e in (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".gif", ".wmv"))
        files = filedialog.askopenfilenames(title="Choose pictures or videos", filetypes=[
            ("Pictures and videos", img + " " + vid), ("Pictures", img), ("Videos", vid), ("All files", "*.*")])
        if files:
            self.add_paths(files)

    def browse_folder(self):
        d = filedialog.askdirectory(title="Choose a folder of pictures or videos")
        if d:
            self.add_paths([d])

    def remove_selected(self):
        if self.busy:
            return
        for iid in self.tree.selection():
            self.tree.delete(iid)
            self.items = [i for i in self.items if i["iid"] != iid]

    def clear_items(self):
        if self.busy:
            return
        self.tree.delete(*self.tree.get_children())
        self.items.clear()
        self._show(self.pv_original, None, "o")
        self._show(self.pv_result, None, "r")

    def _item(self, iid):
        return next((i for i in self.items if i["iid"] == iid), None)

    def _on_select(self, _e=None):
        sel = self.tree.selection()
        if not sel or self.busy:
            return
        it = self._item(sel[0])
        if not it:
            return
        try:
            if it["kind"] == "image":
                self._show(self.pv_original, load_image(it["path"]), "o")
            else:
                self._show(self.pv_original, _first_frame(it["path"]), "o")
        except Exception:
            self._show(self.pv_original, None, "o")
        out = it.get("out")
        if out and Path(out).exists() and Path(out).suffix.lower() == ".png":
            try:
                self._show(self.pv_result, Image.open(out), "r")
            except Exception:
                self._show(self.pv_result, None, "r")
        elif not out:
            self._show(self.pv_result, None, "r")

    def _on_double_click(self, _e=None):
        sel = self.tree.selection()
        it = self._item(sel[0]) if sel else None
        if it and it.get("out"):
            open_in_explorer(Path(it["out"]))

    # ------------------------------------------------------------------ settings actions
    def _on_model_selected(self, _e=None):
        m = MODELS[self.model_combo.current()]
        self.model_var.set(m.key)
        self._refresh_model_status()
        if not is_downloaded(m):
            self.ensure_model(m.key)  # first selection -> download automatically

    def ensure_model(self, key, then=None):
        """Download a model in the background (if needed), then call ``then()`` on the UI thread."""
        m = MODELS_BY_KEY[key]
        if is_downloaded(m):
            if then:
                then()
            return
        if then:
            self.pending[key] = then
        if key in self.downloading:
            return
        self.downloading.add(key)
        self.dl_cancel.clear()
        self._refresh_model_status()
        self.status.set(f"Downloading {m.label} ({m.size_mb} MB)… this happens only once.")

        def run():
            try:
                download(m, lambda d, t: self.q.put(("dl", key, d, t)), self.dl_cancel)
                self.q.put(("dl_done", key, None, None))
            except Exception as e:  # noqa: BLE001
                self.q.put(("dl_done", key, e, None))

        threading.Thread(target=run, daemon=True).start()

    def pick_color(self):
        c = colorchooser.askcolor(color="#%02x%02x%02x" % tuple(self.bg_color[:3]), title="Background color")
        if c and c[0]:
            self.bg_color = tuple(int(v) for v in c[0])
            self.bg_mode.set("color")
            self._update_bg_widgets()

    def pick_bg_image(self):
        f = filedialog.askopenfilename(title="Background image", filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if f:
            self.bg_image.set(f)
            self.bg_mode.set("image")

    def pick_out_dir(self):
        d = filedialog.askdirectory(title="Save results to")
        if d:
            self.out_dir.set(d)

    def open_output(self):
        done = [i for i in self.items if i.get("out")]
        if done:
            open_in_explorer(Path(done[-1]["out"]))
        elif self.out_dir.get():
            open_in_explorer(Path(self.out_dir.get()))
        elif self.items:
            open_in_explorer(self.items[0]["path"].parent)

    # ------------------------------------------------------------------ processing
    def start(self):
        if self.busy:
            return
        todo = [i for i in self.items if i["status"] != "Done"]
        if not todo:
            if self.items:
                for i in self.items:  # everything done -> allow re-running with new settings
                    i["status"] = "Waiting"
                    self.tree.set(i["iid"], "status", "Waiting")
                todo = list(self.items)
            else:
                self.browse_files()
                return
        if self.bg_mode.get() == "image" and not Path(self.bg_image.get()).is_file():
            messagebox.showwarning(APP_NAME, "Choose a background image first (Background → Image → Choose…).")
            return
        save_settings(self._settings())
        self.cancel.clear()
        key = self.model_var.get()
        self._set_busy(True)
        self.dev_combo.configure(state="disabled")
        if not is_downloaded(MODELS_BY_KEY[key]):
            self.ensure_model(key, then=lambda: self._launch(todo, key))
        else:
            self._launch(todo, key)

    def _launch(self, todo, key):
        if self.cancel.is_set():
            self._set_busy(False)
            return
        bg = Background(self.bg_mode.get(), self.bg_color, self.bg_image.get() or None)
        opts = dict(fmt=self.video_fmt.get(), smooth=0.5 if self.smooth.get() else 0.0,
                    mask_only=self.mask_only.get(), out_dir=self.out_dir.get() or None)
        self.worker = threading.Thread(target=self._work, args=(todo, key, bg, opts), daemon=True)
        self.worker.start()

    def _set_busy(self, busy: bool):
        self.running = busy
        self.start_btn.configure(state="disabled" if busy else "normal")
        self.cancel_btn.configure(state="normal" if busy else "disabled")
        self.model_combo.configure(state="disabled" if busy else "readonly")
        self.dev_combo.configure(state="disabled" if busy else "readonly")

    def cancel_run(self):
        self.cancel.set()
        if self.pending:  # Start is waiting for a model download: stop that download too
            self.dl_cancel.set()
        self.status.set("Cancelling…")

    def _work(self, todo, key, bg, opts):
        put = self.q.put
        try:
            device = self.device
            if self.remover is None or self.remover_key != key or self.remover_device != device:
                put(("status", f"Loading AI model {MODELS_BY_KEY[key].label}…"))
                from .engine import Remover
                self.remover = None
                self.remover = Remover(MODELS_BY_KEY[key], device=device)
                self.remover_key = key
                self.remover_device = device
            put(("device", self.remover.device, self.remover.fallback_reason))
            n = len(todo)
            for idx, it in enumerate(todo):
                if self.cancel.is_set():
                    break
                put(("item", it["iid"], "Working…", None))
                base = idx / n
                try:
                    if it["kind"] == "image":
                        put(("status", f"[{idx + 1}/{n}] {it['path'].name}"))
                        out, orig, res = process_image(it["path"], opts["out_dir"], self.remover, bg,
                                                       opts["mask_only"])
                        put(("preview", orig, res))
                    else:
                        def prog(i, t, idx=idx, it=it):
                            put(("progress", (idx + min(i / t, 1.0)) / n))
                            put(("status", f"[{idx + 1}/{n}] {it['path'].name} — frame {i} of ~{t}"))
                        out = process_video(it["path"], opts["out_dir"], self.remover, bg, opts["fmt"],
                                            progress=prog,
                                            preview=lambda o, r: put(("preview", _thumb(o), _thumb(r))),
                                            cancel=self.cancel, smooth=opts["smooth"],
                                            mask_only=opts["mask_only"])
                    put(("item", it["iid"], "Done", str(out)))
                    if self.remover.fallback_reason:
                        put(("device", self.remover.device, self.remover.fallback_reason))
                except Cancelled:
                    put(("item", it["iid"], "Cancelled", None))
                    break
                except Exception as e:  # noqa: BLE001 - report and continue with the next file
                    traceback.print_exc()
                    put(("item", it["iid"], "Error: " + str(e)[:200], None))
                put(("progress", (idx + 1) / n))
            put(("finished", self.cancel.is_set()))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            put(("fatal", str(e)))

    # ------------------------------------------------------------------ UI-thread message pump
    def _poll(self):
        try:
            for _ in range(200):
                msg = self.q.get_nowait()
                self._handle(msg)
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _handle(self, msg):
        kind = msg[0]
        if kind == "status":
            self.status.set(msg[1])
        elif kind == "progress":
            self.bar["value"] = int(msg[1] * 1000)
        elif kind == "preview":
            self._show(self.pv_original, msg[1], "o")
            self._show(self.pv_result, msg[2], "r")
        elif kind == "item":
            _, iid, text, out = msg
            it = self._item(iid)
            if it:
                it["status"] = "Done" if text == "Done" else text
                if out:
                    it["out"] = out
                if self.tree.exists(iid):
                    self.tree.set(iid, "status", text if text != "Done" else "✓ Done")
                    self.tree.see(iid)
        elif kind == "device":
            _, dev, why = msg
            text = f"Using: {dev}" + (f" — {why}" if why else "")
            self.dev_info.configure(text=text, foreground="#9a6700" if why else "#1b7a2e")
        elif kind == "dl":
            _, key, d, t = msg
            if key == self.model_var.get():
                self.dl_bar["value"] = int(d * 1000 / max(t, 1))
                self.model_state.configure(text=f"Downloading… {d / 1e6:.0f} / {t / 1e6:.0f} MB",
                                           foreground="#33507a")
        elif kind == "dl_done":
            _, key, err, _ = msg
            self.downloading.discard(key)
            then = self.pending.pop(key, None)
            self._refresh_model_status()
            if err is not None:
                if then:
                    self._set_busy(False)
                if isinstance(err, DownloadCancelled):
                    self.status.set("Download cancelled. It will resume next time.")
                else:
                    self.status.set("Model download failed.")
                    messagebox.showerror(APP_NAME, f"Could not download the model:\n{err}\n\n"
                                                   "Check your internet connection and try again.")
            else:
                self.status.set(f"{MODELS_BY_KEY[key].label} is ready.")
                if then:
                    then()
        elif kind == "finished":
            self._set_busy(False)
            done = sum(1 for i in self.items if i["status"] == "Done")
            errs = sum(1 for i in self.items if str(i["status"]).startswith("Error"))
            if msg[1]:
                self.status.set(f"Cancelled. {done} done.")
            else:
                self.bar["value"] = 1000
                self.status.set(f"Finished: {done} done" + (f", {errs} failed (see list)" if errs else "")
                                + ". Double-click a file to show the result.")
        elif kind == "fatal":
            self._set_busy(False)
            self.status.set("Error: " + msg[1])
            messagebox.showerror(APP_NAME, msg[1])

    def _on_close(self):
        save_settings(self._settings())
        self.cancel.set()
        self.dl_cancel.set()
        self.root.destroy()


def _thumb(img: Image.Image) -> Image.Image:
    im = img.copy()
    im.thumbnail((PREVIEW_W, PREVIEW_H))
    return im


def _first_frame(path) -> Image.Image:
    import io

    from .media import _NO_WINDOW, ffmpeg_exe
    res = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True,
                         creationflags=_NO_WINDOW, timeout=30)
    return Image.open(io.BytesIO(res.stdout))


def main(argv=None):
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    app = App(root)
    args = sys.argv[1:] if argv is None else argv
    if args:
        app.add_paths(args)
    print(f"Models folder: {models_dir()}")
    root.mainloop()


if __name__ == "__main__":
    main()
