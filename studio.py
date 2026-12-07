"""Windows desktop interface for open-audio-restore."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave
import winsound

from oar.audio_io import probe
from oar.spectral import (
    PALETTES,
    SourceFingerprint,
    SpectrogramCache,
    StftConfig,
    render_ppm,
)
from oar.timeline import AudioInfo, SampleSpan, frame_to_seconds, seconds_to_frame

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "audio.py"
WIDTH, HEIGHT = 512, 256
CACHE_MAX_BYTES = 64 * 1024 * 1024


def _default_palette() -> str:
    if "magma" in PALETTES:
        return "magma"
    return next(iter(PALETTES))


def min_view_frames(rate_hz: int, total_frames: int) -> int:
    """Minimum frame span allowed when zooming in."""
    if total_frames <= 0:
        return 0
    return min(total_frames, max(2048, rate_hz // 10))


def pixel_to_frame(x: float, width: int, view_span: SampleSpan) -> int:
    """Map a canvas X coordinate to an integer frame within view_span."""
    if width <= 0 or view_span.frames <= 0:
        return view_span.start_frame
    clamped = min(float(width), max(0.0, float(x)))
    offset = round(clamped / width * view_span.frames)
    return min(view_span.end_frame, max(view_span.start_frame, view_span.start_frame + offset))


def frame_to_pixel(frame: int, width: int, view_span: SampleSpan) -> float:
    """Map an integer frame to a canvas X coordinate relative to view_span."""
    if width <= 0 or view_span.frames <= 0:
        return 0.0
    return (frame - view_span.start_frame) * width / view_span.frames


def zoom_span(
    view_span: SampleSpan,
    total_frames: int,
    factor: float,
    anchor_frame: int | None = None,
    min_frames: int = 2048,
) -> SampleSpan:
    """Return a zoomed SampleSpan clamped to [0, total_frames].

    factor > 1.0 zooms in (narrower span); 0 < factor < 1.0 zooms out (wider span).
    """
    if total_frames <= 0:
        return SampleSpan(0, 0)
    if factor <= 0:
        raise ValueError("Zoom factor must be positive.")
    effective_min = min(total_frames, max(1, min_frames))
    current_frames = view_span.frames if view_span.frames > 0 else total_frames
    new_frames = max(effective_min, min(total_frames, round(current_frames / factor)))
    if anchor_frame is None:
        anchor = (view_span.start_frame + view_span.end_frame) // 2
    else:
        anchor = max(0, min(total_frames, anchor_frame))
    if view_span.frames > 0 and view_span.start_frame <= anchor <= view_span.end_frame:
        ratio = (anchor - view_span.start_frame) / view_span.frames
        new_start = round(anchor - ratio * new_frames)
    else:
        new_start = round(anchor - new_frames / 2)
    new_start = max(0, min(total_frames - new_frames, new_start))
    return SampleSpan(new_start, new_start + new_frames)


def pan_span(view_span: SampleSpan, total_frames: int, delta_frames: int) -> SampleSpan:
    """Return a panned SampleSpan with preserved width clamped to [0, total_frames]."""
    if total_frames <= 0:
        return SampleSpan(0, 0)
    width_frames = min(view_span.frames, total_frames)
    new_start = max(0, min(total_frames - width_frames, view_span.start_frame + delta_frames))
    return SampleSpan(new_start, new_start + width_frames)


def selection_pixels(
    selection_span: SampleSpan | None,
    view_span: SampleSpan | None,
    width: int,
) -> tuple[float, float] | None:
    """Map a canonical frame selection to visible [x0, x1] canvas coordinates."""
    if (
        selection_span is None
        or view_span is None
        or selection_span.frames <= 0
        or view_span.frames <= 0
        or width <= 0
    ):
        return None
    vis_start = max(selection_span.start_frame, view_span.start_frame)
    vis_end = min(selection_span.end_frame, view_span.end_frame)
    if vis_start >= vis_end:
        return None
    x0 = frame_to_pixel(vis_start, width, view_span)
    x1 = frame_to_pixel(vis_end, width, view_span)
    if x1 - x0 < 1.0:
        x1 = min(float(width), x0 + 1.0)
    return (x0, x1)


class Studio:
    def __init__(self, window, workspace):
        self.window = window
        self.workspace = workspace
        self.info: AudioInfo | None = None
        self.source: Path | None = None
        self.fingerprint: SourceFingerprint | None = None
        self.cleaned: Path | None = None
        self.channels = 0
        self.duration = 0.0
        self.view_span: SampleSpan | None = None
        self.selection_span: SampleSpan | None = None
        self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        self.stft_config = StftConfig()
        self._cache_lock = threading.Lock()
        self.render_seq = 0
        self.last_views = []
        self.job = None
        self.log = None
        self.plots: list[tk.Canvas] = []
        self.plot_items: list[int] = []
        self.images: list[tk.PhotoImage] = []
        self.anchor_frame: int | None = None
        self._syncing_entries = False
        self._closed = False

        window.title("open-audio-restore")
        window.minsize(590, 760)
        window.configure(bg="#101820")
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TFrame", background="#101820")
        style.configure("TLabel", background="#101820", foreground="#d9e7eb")
        style.configure("Title.TLabel", font=("Segoe UI", 19, "bold"), foreground="#f4f9f9")
        style.configure("TButton", padding=(9, 6))
        style.configure("Nav.TButton", padding=(7, 3))
        style.configure("Accent.TButton", background="#8ce1cf", foreground="#102522")
        style.map(
            "Accent.TButton",
            background=[("active", "#a9ecde"), ("disabled", "#34434a")],
            foreground=[("disabled", "#bcc8cb")],
        )
        style.configure(
            "TCombobox",
            fieldbackground="#182430",
            background="#182430",
            foreground="#d9e7eb",
            arrowcolor="#d9e7eb",
        )

        frame = ttk.Frame(window, padding=(24, 14))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="open-audio-restore", style="Title.TLabel").pack(anchor="w")
        self.filename = tk.StringVar(value="Nenhum WAV aberto")
        ttk.Label(frame, textvariable=self.filename, wraplength=530).pack(anchor="w", pady=(3, 10))

        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.open_button = ttk.Button(actions, text="Abrir WAV", command=self.choose)
        self.before_button = ttk.Button(actions, text="Ouvir antes", command=lambda: self.play(self.source))
        self.after_button = ttk.Button(actions, text="Ouvir depois", command=lambda: self.play(self.cleaned))
        self.stop_button = ttk.Button(actions, text="Parar", command=self.stop_playback)
        self.save_button = ttk.Button(actions, text="Salvar WAV", command=self.export)
        for button in (self.open_button, self.before_button, self.after_button, self.stop_button, self.save_button):
            button.pack(side="left", padx=(0, 5))

        nav = ttk.Frame(frame)
        nav.pack(fill="x", pady=(8, 2))
        self.zoom_in_button = ttk.Button(nav, text="Zoom +", style="Nav.TButton", command=self.zoom_in)
        self.zoom_out_button = ttk.Button(nav, text="Zoom -", style="Nav.TButton", command=self.zoom_out)
        self.reset_zoom_button = ttk.Button(nav, text="Ver tudo", style="Nav.TButton", command=self.reset_zoom)
        self.pan_left_button = ttk.Button(nav, text="◀", width=3, style="Nav.TButton", command=self.pan_left)
        self.pan_right_button = ttk.Button(nav, text="▶", width=3, style="Nav.TButton", command=self.pan_right)
        for button in (
            self.zoom_in_button,
            self.zoom_out_button,
            self.reset_zoom_button,
            self.pan_left_button,
            self.pan_right_button,
        ):
            button.pack(side="left", padx=(0, 4))

        self.palette = tk.StringVar(value=_default_palette())
        self.palette_box = ttk.Combobox(
            nav,
            textvariable=self.palette,
            values=tuple(PALETTES.keys()),
            state="readonly",
            width=10,
        )
        self.palette_box.pack(side="right")
        ttk.Label(nav, text="Paleta").pack(side="right", padx=(8, 4))
        self.palette_box.bind("<<ComboboxSelected>>", self.on_palette_change)

        self.plots_frame = ttk.Frame(frame)
        self.plots_frame.pack(fill="x", pady=(4, 2))
        self.axis_text = tk.StringVar(value="")
        self.axis_label = ttk.Label(frame, textvariable=self.axis_text)
        self.axis_label.pack(anchor="w")

        profile = ttk.Frame(frame)
        profile.pack(fill="x", pady=(4, 0))
        self.start = tk.StringVar(value="0")
        self.end = tk.StringVar()
        for label, variable in (("Início (s)", self.start), ("Fim (s)", self.end)):
            ttk.Label(profile, text=label).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(profile, width=8, textvariable=variable)
            entry.pack(side="left", padx=(0, 12))
        self.process_button = ttk.Button(profile, text="Reduzir ruído", style="Accent.TButton", command=self.process)
        self.process_button.pack(side="left")
        self.status = tk.StringVar(value="Abra um WAV PCM de 16 bits.")
        ttk.Label(frame, textvariable=self.status, wraplength=530).pack(anchor="w", pady=(8, 0))
        self.start.trace_add("write", self.on_entries_change)
        self.end.trace_add("write", self.on_entries_change)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_buttons()

    def refresh_buttons(self):
        idle = self.job is None
        loaded = self.info is not None and self.view_span is not None
        can_zoom_in = False
        can_zoom_out = False
        can_pan_left = False
        can_pan_right = False
        if loaded:
            min_f = min_view_frames(self.info.rate_hz, self.info.frames)
            can_zoom_in = self.view_span.frames > min_f
            can_zoom_out = self.view_span.frames < self.info.frames
            can_pan_left = self.view_span.start_frame > 0
            can_pan_right = self.view_span.end_frame < self.info.frames

        for button, enabled in (
            (self.open_button, idle),
            (self.before_button, self.source is not None),
            (self.stop_button, self.source is not None),
            (self.after_button, self.cleaned is not None),
            (self.save_button, self.cleaned is not None),
            (self.process_button, idle and loaded and bool(self.plots)),
            (self.zoom_in_button, can_zoom_in),
            (self.zoom_out_button, can_zoom_out),
            (self.reset_zoom_button, can_zoom_out),
            (self.pan_left_button, can_pan_left),
            (self.pan_right_button, can_pan_right),
        ):
            button.state(["!disabled" if enabled else "disabled"])

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")])
        if path:
            self.open_wav(Path(path))

    def open_wav(self, path):
        if self.job:
            return
        resolved = Path(path).resolve()
        try:
            info = probe(resolved)
            fingerprint = SourceFingerprint.from_path(resolved)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            messagebox.showerror("Abrir WAV", str(error))
            return
        self.stop_playback()
        self.render_seq += 1
        self.info = info
        self.source = resolved
        self.fingerprint = fingerprint
        self.channels = info.channels
        self.duration = info.duration_s
        self.view_span = SampleSpan(0, info.frames)
        self.selection_span = None
        self.cleaned = None
        self.anchor_frame = None
        self.last_views = []
        with self._cache_lock:
            self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        self._set_entries("0", "")
        self.filename.set(f"{info.path.name}  ·  {info.rate_hz:,} Hz  ·  {info.duration_s:.2f} s")
        self._build_plots()
        self.status.set("Renderizando espectrograma…")
        self.refresh_buttons()
        self.request_render(check_source=False)

    def _build_plots(self):
        for child in self.plots_frame.winfo_children():
            child.destroy()
        self.plots.clear()
        self.plot_items.clear()
        self.images.clear()
        if self.info is None:
            self.axis_text.set("")
            return
        for name in self.info.channel_names:
            ttk.Label(
                self.plots_frame,
                text=f"{name}  ·  Frequência 0–{self.info.rate_hz / 2000:g} kHz",
            ).pack(anchor="w")
            canvas = tk.Canvas(
                self.plots_frame,
                width=WIDTH,
                height=HEIGHT,
                highlightthickness=0,
                bg="#101820",
            )
            canvas.pack(anchor="w")
            item_id = canvas.create_image(0, 0, anchor="nw")
            canvas.bind("<ButtonPress-1>", self.select_begin)
            canvas.bind("<B1-Motion>", self.select_move)
            canvas.bind("<ButtonRelease-1>", self.select_end)
            canvas.bind("<MouseWheel>", self.on_mouse_wheel)
            canvas.bind("<Shift-MouseWheel>", self.on_shift_mouse_wheel)
            self.plots.append(canvas)
            self.plot_items.append(item_id)
        self._update_axis_label()

    def _update_axis_label(self):
        if self.info is None or self.view_span is None:
            self.axis_text.set("")
            return
        start_s = frame_to_seconds(self.view_span.start_frame, self.info.rate_hz)
        end_s = frame_to_seconds(self.view_span.end_frame, self.info.rate_hz)
        zoom_factor = self.info.frames / self.view_span.frames if self.view_span.frames else 1.0
        self.axis_text.set(f"{start_s:.3f} s  →  {end_s:.3f} s  ·  Zoom {zoom_factor:.1f}x")

    def _check_source_changed(self) -> bool:
        """Detect external WAV changes on disk and invalidate stale state."""
        if self.source is None or self.info is None:
            return False
        try:
            current_fp = SourceFingerprint.from_path(self.source)
        except OSError as error:
            self.render_seq += 1
            with self._cache_lock:
                self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
            self.cleaned = None
            self.last_views = []
            self.status.set(f"Arquivo original indisponível: {error}")
            self.refresh_buttons()
            return True

        if current_fp == self.fingerprint:
            return False

        self.stop_playback()
        self.render_seq += 1
        with self._cache_lock:
            self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        self.cleaned = None
        self.last_views = []

        try:
            new_info = probe(self.source)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            self.fingerprint = None
            self.selection_span = None
            self.anchor_frame = None
            self.status.set(f"Arquivo alterado no disco e inválido: {error}")
            self.refresh_buttons()
            return True

        self.info = new_info
        self.fingerprint = current_fp
        self.channels = new_info.channels
        self.duration = new_info.duration_s
        self.view_span = SampleSpan(0, new_info.frames)
        self.selection_span = None
        self.anchor_frame = None
        self._set_entries("0", "")
        self.filename.set(f"{new_info.path.name}  ·  {new_info.rate_hz:,} Hz  ·  {new_info.duration_s:.2f} s")
        self._build_plots()
        self.status.set("Arquivo alterado no disco. Espectrograma recarregado e seleção limpa.")
        self.refresh_buttons()
        self.request_render(check_source=False)
        return True

    def request_render(self, check_source: bool = True):
        if self.info is None or self.view_span is None:
            return
        if check_source and self._check_source_changed():
            return
        self.render_seq += 1
        seq = self.render_seq
        info = self.info
        span = self.view_span
        cache = self.cache
        palette = self.palette.get()
        config = self.stft_config
        self._update_axis_label()
        self.refresh_selection()
        self.refresh_buttons()

        def worker():
            views = []
            ppms = []
            try:
                for channel in range(info.channels):
                    if seq != self.render_seq or self._closed:
                        return
                    with self._cache_lock:
                        if seq != self.render_seq or self._closed:
                            return
                        view = cache.render_view(
                            info.path,
                            channel,
                            span,
                            WIDTH,
                            HEIGHT,
                            config=config,
                            info=info,
                        )
                    ppm = render_ppm(view, palette=palette)
                    views.append(view)
                    ppms.append(ppm)
            except (OSError, EOFError, ValueError, wave.Error) as error:
                self._schedule(self._handle_render_error, seq, str(error))
                return
            if seq != self.render_seq or self._closed:
                return
            self._schedule(self._apply_render, seq, views, ppms, palette)

        threading.Thread(target=worker, daemon=True).start()

    def _schedule(self, callback, *args):
        if self._closed:
            return
        try:
            self.window.after(0, callback, *args)
        except tk.TclError:
            pass

    def _apply_render(self, seq, views, ppms, rendered_palette):
        if self._closed or seq != self.render_seq or len(views) != len(self.plots):
            return
        self.last_views = views
        current_palette = self.palette.get()
        if current_palette != rendered_palette and current_palette in PALETTES:
            ppms = [render_ppm(view, palette=current_palette) for view in views]
        self.images = [tk.PhotoImage(data=ppm) for ppm in ppms]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()
        if self.job is None and self.status.get() == "Renderizando espectrograma…":
            self.status.set("Arraste no espectrograma um trecho com apenas ruído.")

    def _handle_render_error(self, seq, message):
        if self._closed or seq != self.render_seq:
            return
        self.status.set(f"Falha ao renderizar espectrograma: {message}")

    def on_palette_change(self, *_):
        if not self.last_views or len(self.last_views) != len(self.plots):
            return
        palette = self.palette.get()
        self.images = [tk.PhotoImage(data=render_ppm(view, palette=palette)) for view in self.last_views]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()

    def _apply_view_span(self, new_span: SampleSpan):
        if self.info is None or self.view_span is None:
            return
        if new_span == self.view_span:
            self.refresh_buttons()
            return
        self.view_span = new_span
        self.request_render()

    def zoom_in(self, anchor_frame: int | None = None):
        if self.info is None or self.view_span is None:
            return
        if anchor_frame is None and self.selection_span is not None and self.selection_span.frames > 0:
            anchor_frame = (self.selection_span.start_frame + self.selection_span.end_frame) // 2
        new_span = zoom_span(
            self.view_span,
            self.info.frames,
            2.0,
            anchor_frame=anchor_frame,
            min_frames=min_view_frames(self.info.rate_hz, self.info.frames),
        )
        self._apply_view_span(new_span)

    def zoom_out(self, anchor_frame: int | None = None):
        if self.info is None or self.view_span is None:
            return
        new_span = zoom_span(
            self.view_span,
            self.info.frames,
            0.5,
            anchor_frame=anchor_frame,
            min_frames=min_view_frames(self.info.rate_hz, self.info.frames),
        )
        self._apply_view_span(new_span)

    def reset_zoom(self):
        if self.info is None:
            return
        self._apply_view_span(SampleSpan(0, self.info.frames))

    def pan_left(self):
        if self.info is None or self.view_span is None:
            return
        step = max(1, round(self.view_span.frames * 0.25))
        self._apply_view_span(pan_span(self.view_span, self.info.frames, -step))

    def pan_right(self):
        if self.info is None or self.view_span is None:
            return
        step = max(1, round(self.view_span.frames * 0.25))
        self._apply_view_span(pan_span(self.view_span, self.info.frames, step))

    def on_mouse_wheel(self, event):
        if self.info is None or self.view_span is None or not event.delta:
            return
        if event.state & 0x0001:
            self.on_shift_mouse_wheel(event)
            return
        anchor = pixel_to_frame(event.x, WIDTH, self.view_span)
        if event.delta > 0:
            self.zoom_in(anchor_frame=anchor)
        else:
            self.zoom_out(anchor_frame=anchor)

    def on_shift_mouse_wheel(self, event):
        if self.info is None or self.view_span is None or not event.delta:
            return
        if event.delta > 0:
            self.pan_left()
        else:
            self.pan_right()

    def _set_entries(self, start_text: str, end_text: str):
        self._syncing_entries = True
        try:
            self.start.set(start_text)
            self.end.set(end_text)
        finally:
            self._syncing_entries = False

    def select_begin(self, event):
        if self.info is None or self.view_span is None:
            return
        self.anchor_frame = pixel_to_frame(event.x, WIDTH, self.view_span)
        self.select_move(event)

    def select_move(self, event):
        if self.anchor_frame is None or self.info is None or self.view_span is None:
            return
        current_frame = pixel_to_frame(event.x, WIDTH, self.view_span)
        left, right = sorted((self.anchor_frame, current_frame))
        self.selection_span = SampleSpan(left, right) if right > left else None
        start_s = frame_to_seconds(left, self.info.rate_hz)
        end_s = frame_to_seconds(right, self.info.rate_hz)
        self._set_entries(f"{start_s:.6f}", f"{end_s:.6f}" if right > left else "")
        self.refresh_selection()

    def select_end(self, event):
        self.select_move(event)
        self.anchor_frame = None

    def bounds(self):
        return tuple(float(v.get().replace(",", ".")) for v in (self.start, self.end))

    def on_entries_change(self, *_):
        if self._syncing_entries or self.info is None:
            return
        try:
            start_s, end_s = self.bounds()
        except ValueError:
            self.selection_span = None
            self.refresh_selection()
            return
        if 0 <= start_s < end_s <= self.info.duration_s + 1e-6:
            clamped_end = min(end_s, self.info.duration_s)
            start_f = max(0, min(self.info.frames, seconds_to_frame(start_s, self.info.rate_hz)))
            end_f = max(0, min(self.info.frames, seconds_to_frame(clamped_end, self.info.rate_hz)))
            self.selection_span = SampleSpan(start_f, end_f) if start_f < end_f else None
        else:
            self.selection_span = None
        self.refresh_selection()

    def refresh_selection(self, *_):
        rect = selection_pixels(self.selection_span, self.view_span, WIDTH)
        for canvas in self.plots:
            canvas.delete("interval")
            if rect is not None:
                x0, x1 = rect
                canvas.create_rectangle(
                    x0,
                    0,
                    x1,
                    HEIGHT,
                    outline="#a4ffe9",
                    width=2,
                    fill="#a4ffe9",
                    stipple="gray12",
                    tags="interval",
                )

    def process(self):
        if self.info is None or self.source is None:
            return
        if self._check_source_changed():
            return
        if (
            self.selection_span is None
            or self.selection_span.frames <= 0
            or self.selection_span.end_frame > self.info.frames
        ):
            self.status.set("Selecione um intervalo de ruído válido.")
            return
        start = frame_to_seconds(self.selection_span.start_frame, self.info.rate_hz)
        end = frame_to_seconds(self.selection_span.end_frame, self.info.rate_hz)
        self.stop_playback()
        self.cleaned = None
        output = Path(tempfile.mkdtemp(dir=self.workspace)) / "tratado.wav"

        def completed():
            self.cleaned = output
            self.status.set("Tratamento concluído. Compare Ouvir antes e Ouvir depois.")

        self.run_engine(
            "Reduzindo ruído…",
            [
                "denoise",
                self.source,
                output,
                "--profile-start",
                f"{start:.9f}",
                "--profile-end",
                f"{end:.9f}",
            ],
            completed,
        )

    def run_engine(self, status, args, completed):
        self.status.set(status)
        self.log = tempfile.TemporaryFile(dir=self.workspace)
        try:
            self.job = subprocess.Popen(
                [sys.executable, str(ENGINE), *map(str, args)],
                stdout=self.log,
                stderr=self.log,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError as error:
            self.log.close()
            self.log = None
            self.status.set(str(error))
            self.refresh_buttons()
            return
        self.refresh_buttons()
        self.window.after(60, self.poll, completed)

    def poll(self, completed):
        code = self.job.poll()
        if code is None:
            self.window.after(60, self.poll, completed)
            return
        self.job = None
        self.log.seek(0)
        details = self.log.read().decode("utf-8", errors="replace").strip()
        self.log.close()
        self.log = None
        if code:
            self.status.set(details[-460:] or "Falha ao processar o WAV.")
        else:
            try:
                completed()
            except (OSError, tk.TclError) as error:
                self.status.set(str(error))
        self.refresh_buttons()

    def play(self, path):
        if path is not None:
            try:
                winsound.PlaySound(
                    str(path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            except RuntimeError as error:
                self.status.set(f"Falha de reprodução: {error}")

    def stop_playback(self):
        winsound.PlaySound(None, 0)

    def export(self):
        if self.source is None or self.cleaned is None:
            return
        name = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
            initialfile=f"{self.source.stem}-tratado.wav",
        )
        if name:
            try:
                destination = Path(name)
                if destination.exists() and os.path.samefile(destination, self.source):
                    raise ValueError("Escolha um caminho diferente do WAV original.")
                with self.cleaned.open("rb") as original, destination.open("xb") as target:
                    shutil.copyfileobj(original, target)
                self.status.set(f"Salvo: {destination.name}")
            except (OSError, ValueError) as error:
                messagebox.showerror("Salvar WAV", str(error))

    def close(self):
        if self.job:
            self.status.set("Aguarde o processamento para fechar.")
            return
        self._closed = True
        self.render_seq += 1
        self.stop_playback()
        self.window.destroy()


def main():
    with tempfile.TemporaryDirectory(prefix="studio-", dir=ROOT) as workspace:
        window = tk.Tk()
        Studio(window, workspace)
        window.mainloop()


if __name__ == "__main__":
    main()
