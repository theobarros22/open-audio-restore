"""Windows desktop interface for open-audio-restore."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave
import winsound

from oar.audio_io import probe
from oar.profile import NoiseProfile, learn_profile
from oar.project import Project, load_project, resolve_project_source, save_project
from oar.render import (
    ProfileDenoiseOp,
    RenderCancelled,
    RenderOperation,
    RenderRequest,
    SpectralGainOp,
    render,
)
from oar.spectral import (
    PALETTES,
    SourceFingerprint,
    SpectrogramCache,
    StftConfig,
    render_ppm,
)
from oar.timeline import (
    AudioInfo,
    FrequencyBand,
    SampleSpan,
    frame_to_seconds,
    seconds_to_frame,
)

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 512, 256
CACHE_MAX_BYTES = 64 * 1024 * 1024


def _operation_from_dict(data: dict) -> RenderOperation:
    op_type = data.get("type")
    if op_type == "profile_denoise":
        return ProfileDenoiseOp.from_dict(data)
    if op_type == "spectral_gain":
        return SpectralGainOp.from_dict(data)
    raise ValueError(f"Tipo de operação desconhecido: {op_type!r}")


def _parse_float(value: str, label: str) -> float:
    text = value.strip().replace(",", ".")
    if not text:
        raise ValueError(f"Informe {label}.")
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"{label} inválido.") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} deve ser finito.")
    return number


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
        self.residual: Path | None = None
        self.channels = 0
        self.duration = 0.0
        self.view_span: SampleSpan | None = None
        self.selection_span: SampleSpan | None = None
        self.profiles: dict[str, NoiseProfile] = {}
        self.operations: list[RenderOperation] = []
        self.render_history: list[dict] = []
        self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        self.stft_config = StftConfig()
        self._cache_lock = threading.Lock()
        self.render_seq = 0
        self.last_views = []
        self.render_job_active = False
        self._cancel_event = threading.Event()
        self._job_seq = 0
        self._pending_close = False
        self.plots: list[tk.Canvas] = []
        self.plot_items: list[int] = []
        self.images: list[tk.PhotoImage] = []
        self.anchor_frame: int | None = None
        self._syncing_entries = False
        self._closed = False

        window.title("open-audio-restore")
        window.minsize(640, 780)
        window.configure(bg="#101820")
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TFrame", background="#101820")
        style.configure("TLabel", background="#101820", foreground="#d9e7eb")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"), foreground="#f4f9f9")
        style.configure("TButton", padding=(8, 4))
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

        frame = ttk.Frame(window, padding=(18, 10))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="open-audio-restore", style="Title.TLabel").pack(anchor="w")
        self.filename = tk.StringVar(value="Nenhum WAV aberto")
        ttk.Label(frame, textvariable=self.filename, wraplength=590).pack(anchor="w", pady=(2, 6))

        file_actions = ttk.Frame(frame)
        file_actions.pack(fill="x")
        self.open_button = ttk.Button(file_actions, text="Abrir WAV", command=self.choose)
        self.open_project_button = ttk.Button(
            file_actions, text="Abrir projeto", command=self.open_project_dialog
        )
        self.save_project_button = ttk.Button(
            file_actions, text="Salvar projeto", command=self.save_project_dialog
        )
        self.save_button = ttk.Button(file_actions, text="Salvar WAV", command=self.export)
        for button in (
            self.open_button,
            self.open_project_button,
            self.save_project_button,
            self.save_button,
        ):
            button.pack(side="left", padx=(0, 5))

        playback = ttk.Frame(frame)
        playback.pack(fill="x", pady=(5, 0))
        self.before_button = ttk.Button(playback, text="Ouvir antes", command=lambda: self.play(self.source))
        self.after_button = ttk.Button(playback, text="Ouvir depois", command=lambda: self.play(self.cleaned))
        self.residual_button = ttk.Button(
            playback, text="Ouvir resíduo", command=lambda: self.play(self.residual)
        )
        self.stop_button = ttk.Button(playback, text="Parar", command=self.stop_playback)
        for button in (self.before_button, self.after_button, self.residual_button, self.stop_button):
            button.pack(side="left", padx=(0, 5))

        nav = ttk.Frame(frame)
        nav.pack(fill="x", pady=(6, 2))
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
        self.reduction_db = tk.StringVar(value="12")
        for label, variable, width in (
            ("Início (s)", self.start, 8),
            ("Fim (s)", self.end, 8),
            ("Redução (dB)", self.reduction_db, 5),
        ):
            ttk.Label(profile, text=label).pack(side="left", padx=(0, 4))
            entry = ttk.Entry(profile, width=width, textvariable=variable)
            entry.pack(side="left", padx=(0, 8))
        self.process_button = ttk.Button(profile, text="Reduzir ruído", style="Accent.TButton", command=self.process)
        self.process_button.pack(side="left", padx=(0, 5))
        self.cancel_button = ttk.Button(profile, text="Cancelar", command=self.cancel_render)
        self.cancel_button.pack(side="left")

        mask_row = ttk.Frame(frame)
        mask_row.pack(fill="x", pady=(4, 0))
        self.freq_low = tk.StringVar(value="100")
        self.freq_high = tk.StringVar(value="1000")
        self.mask_gain_db = tk.StringVar(value="-12")
        for label, variable, width in (
            ("Freq mín (Hz)", self.freq_low, 7),
            ("Freq máx (Hz)", self.freq_high, 7),
            ("Ganho (dB)", self.mask_gain_db, 5),
        ):
            ttk.Label(mask_row, text=label).pack(side="left", padx=(0, 4))
            entry = ttk.Entry(mask_row, width=width, textvariable=variable)
            entry.pack(side="left", padx=(0, 8))
        self.mask_button = ttk.Button(mask_row, text="Aplicar máscara", command=self.apply_mask)
        self.mask_button.pack(side="left")

        self.status = tk.StringVar(value="Abra um WAV PCM de 16 bits.")
        ttk.Label(frame, textvariable=self.status, wraplength=590).pack(anchor="w", pady=(6, 0))
        self.start.trace_add("write", self.on_entries_change)
        self.end.trace_add("write", self.on_entries_change)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_buttons()

    def refresh_buttons(self):
        idle = not self.render_job_active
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
            (self.open_project_button, idle),
            (
                self.save_project_button,
                idle and loaded and self.source is not None and self.fingerprint is not None,
            ),
            (self.save_button, idle and self.cleaned is not None),
            (self.before_button, self.source is not None),
            (self.after_button, self.cleaned is not None),
            (self.residual_button, self.residual is not None),
            (self.stop_button, self.source is not None),
            (self.process_button, idle and loaded and bool(self.plots)),
            (self.mask_button, idle and loaded and bool(self.plots)),
            (self.cancel_button, self.render_job_active),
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

    def open_wav(self, path) -> bool:
        if self.render_job_active:
            return False
        resolved = Path(path).resolve()
        try:
            info = probe(resolved)
            fingerprint = SourceFingerprint.from_path(resolved)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            messagebox.showerror("Abrir WAV", str(error))
            return False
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
        self.residual = None
        self.profiles = {}
        self.operations = []
        self.render_history = []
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
        return True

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
            self.residual = None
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
        self.residual = None
        self.profiles = {}
        self.operations = []
        self.render_history = []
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
        if not self.render_job_active and self.status.get() == "Renderizando espectrograma…":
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

    def _next_profile_id(self) -> str:
        idx = len(self.profiles) + 1
        while f"profile-{idx}" in self.profiles:
            idx += 1
        return f"profile-{idx}"

    def _valid_selection(self) -> SampleSpan | None:
        if (
            self.info is None
            or self.selection_span is None
            or self.selection_span.frames <= 0
            or self.selection_span.end_frame > self.info.frames
        ):
            return None
        return self.selection_span

    def process(self):
        if self.render_job_active or self.info is None or self.source is None or self.fingerprint is None:
            return
        if self._check_source_changed():
            return
        selection = self._valid_selection()
        if selection is None:
            self.status.set("Selecione um intervalo de ruído válido.")
            return
        try:
            limit_db = _parse_float(self.reduction_db.get(), "Redução (dB)")
            if not (0.0 < limit_db <= 30.0):
                raise ValueError("Redução (dB) deve estar entre 0 e 30.")
        except ValueError as error:
            self.status.set(str(error))
            return

        profile_id = self._next_profile_id()
        source = self.source
        info = self.info
        config = self.stft_config
        existing_profiles = dict(self.profiles)
        existing_ops = tuple(self.operations)

        def build_step(cancel_event: threading.Event):
            if cancel_event.is_set():
                raise RenderCancelled("Render cancelled.")
            profile = learn_profile(
                source,
                selection,
                config=config,
                profile_id=profile_id,
                info=info,
            )
            if cancel_event.is_set():
                raise RenderCancelled("Render cancelled.")
            op = ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=limit_db)
            profiles_map = dict(existing_profiles)
            profiles_map[profile.profile_id] = profile
            return (
                (*existing_ops, op),
                profiles_map,
                op,
                profile,
                profile.warnings,
            )

        self._start_render_job(
            label="Reduzindo ruído…",
            build_step=build_step,
            done_message="Tratamento concluído. Compare antes, depois e resíduo.",
        )

    def apply_mask(self):
        if self.render_job_active or self.info is None or self.source is None or self.fingerprint is None:
            return
        if self._check_source_changed():
            return
        selection = self._valid_selection()
        if selection is None:
            self.status.set("Selecione um intervalo de tempo válido para a máscara.")
            return
        try:
            low_hz = _parse_float(self.freq_low.get(), "Freq mín (Hz)")
            high_hz = _parse_float(self.freq_high.get(), "Freq máx (Hz)")
            gain_db = _parse_float(self.mask_gain_db.get(), "Ganho (dB)")
            band = FrequencyBand(low_hz, high_hz)
            band.validate_for(self.info.rate_hz)
            op = SpectralGainOp(span=selection, band=band, gain_db=gain_db)
        except ValueError as error:
            self.status.set(str(error))
            return

        existing_profiles = dict(self.profiles)
        existing_ops = tuple(self.operations)

        def build_step(cancel_event: threading.Event):
            if cancel_event.is_set():
                raise RenderCancelled("Render cancelled.")
            return ((*existing_ops, op), existing_profiles, op, None, ())

        self._start_render_job(
            label="Aplicando máscara espectral…",
            build_step=build_step,
            done_message="Máscara aplicada. Compare antes, depois e resíduo.",
        )

    def _start_render_job(self, *, label: str, build_step, done_message: str):
        if self.info is None or self.source is None or self.fingerprint is None:
            return
        self.stop_playback()
        self.render_job_active = True
        self._cancel_event = threading.Event()
        cancel_event = self._cancel_event
        self._job_seq += 1
        job_seq = self._job_seq

        source = self.source
        fingerprint = self.fingerprint
        config = self.stft_config
        job_dir = Path(tempfile.mkdtemp(dir=self.workspace))
        treated_path = job_dir / "tratado.wav"
        residual_path = job_dir / "residuo.wav"

        self.status.set(label)
        self.refresh_buttons()

        def worker():
            last_pct = -1
            profile_warnings: tuple[str, ...] = ()

            def on_event(event: dict):
                nonlocal last_pct
                if cancel_event.is_set() or self._closed:
                    return
                pct = int(round(float(event.get("progress", 0.0)) * 100))
                if pct != last_pct:
                    last_pct = pct
                    self._schedule(
                        self._on_render_progress,
                        job_seq,
                        label,
                        pct,
                        profile_warnings,
                    )

            try:
                operations, profiles_map, new_op, new_profile, profile_warnings = build_step(
                    cancel_event
                )
                if profile_warnings and not cancel_event.is_set():
                    self._schedule(
                        self._on_render_progress,
                        job_seq,
                        label,
                        0,
                        profile_warnings,
                    )
                request = RenderRequest(
                    source=source,
                    operations=operations,
                    outputs=("treated", "residual"),
                    output_paths={"treated": treated_path, "residual": residual_path},
                    profiles=profiles_map,
                    config=config,
                    expected_fingerprint=fingerprint,
                )
                result = render(
                    request,
                    on_event=on_event,
                    is_cancelled=cancel_event.is_set,
                )
                if cancel_event.is_set():
                    raise RenderCancelled("Render cancelled.")
            except RenderCancelled:
                shutil.rmtree(job_dir, ignore_errors=True)
                self._schedule(self._on_render_cancelled, job_seq)
                return
            except Exception as error:
                shutil.rmtree(job_dir, ignore_errors=True)
                self._schedule(self._on_render_error, job_seq, str(error))
                return

            self._schedule(
                self._on_render_success,
                job_seq,
                job_dir,
                treated_path,
                residual_path,
                new_op,
                new_profile,
                result,
                profile_warnings,
                done_message,
            )

        threading.Thread(target=worker, daemon=True).start()

    def _on_render_progress(
        self,
        job_seq: int,
        label: str,
        pct: int,
        warnings: tuple[str, ...],
    ):
        if self._closed or job_seq != self._job_seq or not self.render_job_active:
            return
        if self._cancel_event.is_set():
            return
        prefix = f"{label} {pct}%"
        if warnings:
            self.status.set(f"{prefix} · Aviso: {warnings[0]}")
        else:
            self.status.set(prefix)

    def _finish_render_job(self):
        self.render_job_active = False
        self.refresh_buttons()
        if self._pending_close and not self._closed:
            self._pending_close = False
            self.close()

    def _on_render_cancelled(self, job_seq: int):
        if self._closed or job_seq != self._job_seq:
            return
        self.status.set("Processamento cancelado.")
        self._finish_render_job()

    def _on_render_error(self, job_seq: int, message: str):
        if self._closed or job_seq != self._job_seq:
            return
        self.status.set(message or "Falha ao processar o WAV.")
        self._finish_render_job()

    def _on_render_success(
        self,
        job_seq: int,
        job_dir: Path,
        treated_path: Path,
        residual_path: Path,
        new_op: RenderOperation,
        new_profile: NoiseProfile | None,
        result,
        profile_warnings: tuple[str, ...],
        done_message: str,
    ):
        if self._closed or job_seq != self._job_seq:
            shutil.rmtree(job_dir, ignore_errors=True)
            return
        if self._cancel_event.is_set():
            shutil.rmtree(job_dir, ignore_errors=True)
            self._on_render_cancelled(job_seq)
            return
        if new_profile is not None:
            self.profiles[new_profile.profile_id] = new_profile
        self.operations.append(new_op)
        self.render_history.append(
            {
                "frames": result.frames,
                "rate_hz": result.rate_hz,
                "channels": result.channels,
                "duration_s": result.duration_s,
                "clipped_samples": result.clipped_samples,
                "output_hashes": dict(result.output_hashes),
                "warnings": list(result.warnings),
            }
        )
        self.cleaned = treated_path
        self.residual = residual_path
        all_warnings = (*profile_warnings, *result.warnings)
        if all_warnings:
            self.status.set(f"{done_message} Aviso: {' '.join(all_warnings)}")
        else:
            self.status.set(done_message)
        self._finish_render_job()

    def cancel_render(self):
        if not self.render_job_active:
            return
        self._cancel_event.set()
        self.status.set("Cancelando…")

    def save_project_dialog(self):
        if (
            self.render_job_active
            or self.info is None
            or self.source is None
            or self.fingerprint is None
        ):
            return
        if self._check_source_changed():
            return
        name = filedialog.asksaveasfilename(
            defaultextension=".oar.json",
            filetypes=[("Projeto OAR", "*.oar.json"), ("JSON", "*.json")],
            initialfile=f"{self.source.stem}.oar.json",
        )
        if not name:
            return
        selections = (
            (self.selection_span,)
            if self.selection_span is not None and self.selection_span.frames > 0
            else ()
        )
        try:
            project = Project(
                source_path=str(self.source),
                source_fingerprint=self.fingerprint,
                rate_hz=self.info.rate_hz,
                channels=self.info.channels,
                frames=self.info.frames,
                selections=selections,
                profiles=dict(self.profiles),
                operations=tuple(op.to_dict() for op in self.operations),
                renders=tuple(self.render_history),
            )
            saved = save_project(Path(name), project)
            self.status.set(f"Projeto salvo: {saved.name}")
        except (OSError, ValueError) as error:
            messagebox.showerror("Salvar projeto", str(error))

    def open_project_dialog(self):
        if self.render_job_active:
            return
        name = filedialog.askopenfilename(
            filetypes=[("Projeto OAR", "*.oar.json"), ("JSON", "*.json")],
        )
        if not name:
            return
        project_path = Path(name)
        try:
            project = load_project(project_path)
            restored_ops = [_operation_from_dict(item) for item in project.operations]
            try:
                resolved_source = resolve_project_source(project)
            except FileNotFoundError:
                relink = filedialog.askopenfilename(
                    title="Religar WAV original do projeto",
                    filetypes=[("WAV", "*.wav")],
                )
                if not relink:
                    self.status.set("Abertura de projeto cancelada.")
                    return
                resolved_source = resolve_project_source(
                    project, candidate_path=Path(relink)
                )
        except (OSError, EOFError, ValueError, json.JSONDecodeError, wave.Error) as error:
            messagebox.showerror("Abrir projeto", str(error))
            return

        if not self.open_wav(resolved_source) or self.info is None:
            return
        self.profiles = dict(project.profiles)
        self.operations = restored_ops
        self.render_history = [dict(item) for item in project.renders]
        if project.selections:
            last_sel = project.selections[-1]
            if 0 <= last_sel.start_frame < last_sel.end_frame <= self.info.frames:
                self.selection_span = last_sel
                start_s = frame_to_seconds(last_sel.start_frame, self.info.rate_hz)
                end_s = frame_to_seconds(last_sel.end_frame, self.info.rate_hz)
                self._set_entries(f"{start_s:.6f}", f"{end_s:.6f}")
                self.refresh_selection()
        self.status.set(f"Projeto carregado: {project_path.name}")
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
        if self.render_job_active:
            self._cancel_event.set()
            self._pending_close = True
            self.status.set("Cancelando…")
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
