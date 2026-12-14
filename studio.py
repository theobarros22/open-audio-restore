"""Windows desktop interface for open-audio-restore."""
from __future__ import annotations

import json
import hashlib
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import uuid
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import wave
import winsound

from oar.audio_io import probe
from oar.backends.voice_render import (
    VOICE_OP_TYPE,
    VoiceEnhanceOp,
    VoiceStageCache,
    render_with_voice,
    split_operations,
    voice_model_status,
)
from oar.ingest import SUPPORTED_EXTENSIONS, conform_audio, is_native
from oar.history import EditHistory, HistoryEntry
from oar.profile import NoiseProfile, learn_profile
from oar.project import Project, SourceSelectionRequired, load_project, resolve_project_source, save_project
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
from oar.studio_ui import MUTED, PLOT, build_workspace
from oar.studio_languages import translate
from oar.timeline import (
    AudioInfo,
    FrequencyBand,
    Marker,
    Region,
    SampleSpan,
    frame_to_seconds,
    seconds_to_frame,
)
from oar.video_export import export_mp4
from oar.waveform import (
    WaveformCache,
    WaveformCancelled,
    WaveformView,
    render_waveform_ppm,
)

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 512, 256
OVERVIEW_HEIGHT = 44
CACHE_MAX_BYTES = 64 * 1024 * 1024
WAVE_CACHE_MAX_BYTES = 32 * 1024 * 1024
MIN_VERTICAL_GAIN = 0.25
MAX_VERTICAL_GAIN = 16.0


def _operation_from_dict(data: dict) -> RenderOperation:
    op_type = data.get("type")
    if op_type == "profile_denoise":
        return ProfileDenoiseOp.from_dict(data)
    if op_type == "spectral_gain":
        return SpectralGainOp.from_dict(data)
    if op_type == VOICE_OP_TYPE:
        return VoiceEnhanceOp.from_dict(data)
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


def zoom_to_selection(
    view_span: SampleSpan,
    selection_span: SampleSpan | None,
    total_frames: int,
    min_frames: int = 2048,
) -> SampleSpan | None:
    """Return a viewport SampleSpan zoomed to selection_span, or None if selection is empty."""
    if selection_span is None or selection_span.frames <= 0 or total_frames <= 0:
        return None
    sel_start = max(0, min(total_frames, selection_span.start_frame))
    sel_end = max(0, min(total_frames, selection_span.end_frame))
    if sel_end <= sel_start:
        return None
    effective_min = min(total_frames, max(1, min_frames))
    sel_width = sel_end - sel_start
    if sel_width >= effective_min:
        return SampleSpan(sel_start, sel_end)
    center = (sel_start + sel_end) // 2
    new_start = max(0, min(total_frames - effective_min, center - effective_min // 2))
    return SampleSpan(new_start, new_start + effective_min)


def center_span_on_frame(
    view_span: SampleSpan,
    total_frames: int,
    target_frame: int,
) -> SampleSpan:
    """Center view_span on target_frame while preserving width and clamping to [0, total_frames]."""
    if total_frames <= 0:
        return SampleSpan(0, 0)
    width_frames = min(view_span.frames if view_span.frames > 0 else total_frames, total_frames)
    clamped_target = max(0, min(total_frames, target_frame))
    new_start = max(0, min(total_frames - width_frames, clamped_target - width_frames // 2))
    return SampleSpan(new_start, new_start + width_frames)


class Studio:
    def __init__(self, window, workspace):
        self.window = window
        self.workspace = workspace
        self.info: AudioInfo | None = None
        self.source: Path | None = None
        self.fingerprint: SourceFingerprint | None = None
        self.source_sha256: str | None = None
        self.cleaned: Path | None = None
        self.residual: Path | None = None
        self.channels = 0
        self.duration = 0.0
        self.view_span: SampleSpan | None = None
        self.selection_span: SampleSpan | None = None
        self.selection_channels: tuple[int, ...] | None = None
        self.cursor_frame: int | None = None
        self.profiles: dict[str, NoiseProfile] = {}
        self.operations: list[RenderOperation | VoiceEnhanceOp] = []
        self.voice_cache = VoiceStageCache(Path(workspace) / "voice-cache")
        self.render_history: list[dict] = []
        self.regions: list[Region] = []
        self.markers: list[Marker] = []
        self.history: EditHistory | None = None
        self._region_seq = 0
        self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        self.wave_cache = WaveformCache(max_bytes=WAVE_CACHE_MAX_BYTES)
        self.stft_config = StftConfig()
        self._cache_lock = threading.Lock()
        self._wave_cache_lock = threading.Lock()
        self._source_version = 0
        self.render_seq = 0
        self._overview_seq = 0
        self._overview_cancel_event = threading.Event()
        self._detail_cancel_event = threading.Event()
        self.last_views = []
        self.last_wave_views: list[WaveformView] = []
        self.overview_views: list[WaveformView] = []
        self.overview_images: list[tk.PhotoImage] = []
        self.overview_items: list[int] = []
        self.vertical_gain = 1.0
        self.render_job_active = False
        self._import_active = False
        self._cancel_event = threading.Event()
        self._job_seq = 0
        self._project_open_seq = 0
        self._pending_close = False
        self.plots: list[tk.Canvas] = []
        self.plot_items: list[int] = []
        self.plot_labels: list[ttk.Label] = []
        self.images: list[tk.PhotoImage] = []
        self.anchor_frame: int | None = None
        self._syncing_entries = False
        self._closed = False

        self.plot_width, self.plot_height = WIDTH, HEIGHT
        self._plot_resize_job = None
        build_workspace(self, width=WIDTH, overview_height=OVERVIEW_HEIGHT,
                        palettes=tuple(PALETTES), default_palette=_default_palette())
        self.start.trace_add("write", self.on_entries_change)
        self.end.trace_add("write", self.on_entries_change)
        window.bind("<Control-z>", self._on_undo_shortcut)
        window.bind("<Control-Z>", self._on_undo_shortcut)
        window.bind("<Control-y>", self._on_redo_shortcut)
        window.bind("<Control-Y>", self._on_redo_shortcut)
        window.bind("<Escape>", lambda _event: self.cancel_render())
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_buttons()

    def _on_undo_shortcut(self, event):
        if event.widget is not None and event.widget.winfo_class() in ("TEntry", "Entry", "Text"):
            return None
        self.undo()
        return "break"

    def _on_redo_shortcut(self, event):
        if event.widget is not None and event.widget.winfo_class() in ("TEntry", "Entry", "Text"):
            return None
        self.redo()
        return "break"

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

        is_waveform = self.layer.get() == "Waveform"
        can_vzoom_in = loaded and is_waveform and self.vertical_gain < MAX_VERTICAL_GAIN - 1e-6
        can_vzoom_out = loaded and is_waveform and self.vertical_gain > MIN_VERTICAL_GAIN + 1e-6
        can_vzoom_reset = loaded and is_waveform and abs(self.vertical_gain - 1.0) > 1e-6
        can_undo = idle and self.history is not None and self.history.can_undo
        can_redo = idle and self.history is not None and self.history.can_redo
        has_region = self._selected_region() is not None

        for button, enabled in (
            (self.open_button, idle),
            (self.open_project_button, idle),
            (
                self.save_project_button,
                idle and loaded and self.source is not None and self.fingerprint is not None,
            ),
            (self.save_button, idle and loaded and bool(self.operations)),
            (self.export_mp4_button, idle),
            (self.undo_button, can_undo),
            (self.redo_button, can_redo),
            (self.before_button, idle and loaded),
            (self.after_button, idle and loaded and bool(self.operations)),
            (self.residual_button, idle and loaded and bool(self.operations)),
            (self.stop_button, self.source is not None),
            (self.process_button, idle and loaded and bool(self.plots)),
            (self.mask_button, idle and loaded and bool(self.plots)),
            (self.voice_button, idle and loaded and bool(self.plots)),
            (self.cancel_button, self.render_job_active),
            (self.zoom_in_button, can_zoom_in),
            (self.zoom_out_button, can_zoom_out),
            (self.zoom_sel_button, loaded),
            (self.reset_zoom_button, can_zoom_out),
            (self.pan_left_button, can_pan_left),
            (self.pan_right_button, can_pan_right),
            (self.vzoom_in_button, can_vzoom_in),
            (self.vzoom_out_button, can_vzoom_out),
            (self.vzoom_reset_button, can_vzoom_reset),
            (self.create_region_button, idle and loaded and self.history is not None),
            (self.select_region_button, loaded and has_region),
            (self.rename_region_button, idle and loaded and has_region),
            (self.delete_region_button, idle and loaded and has_region),
            (self.play_region_button, idle and loaded and has_region),
            (self.export_region_button, idle and loaded and has_region),
        ):
            button.state(["!disabled" if enabled else "disabled"])
        for button in self.marker_buttons:
            button.state(["!disabled" if idle and loaded else "disabled"])

    def choose(self):
        patterns = " ".join(f"*{ext}" for ext in SUPPORTED_EXTENSIONS)
        path = filedialog.askopenfilename(
            title=self.translate("Abrir áudio"),
            filetypes=[(self.translate("Áudio"), patterns), ("WAV", "*.wav"), ("*", "*.*")],
        )
        if path:
            self.open_audio(Path(path))

    def open_audio(self, path) -> bool:
        """Open any supported audio file; non-WAV inputs get a cached 24-bit working copy."""
        if self.render_job_active or getattr(self, "_import_active", False):
            return False
        resolved = Path(path).resolve()
        if is_native(resolved):
            return self.open_wav(resolved)
        self._import_active = True
        self.status.set(self.translate("Convertendo para WAV de trabalho…"))

        def worker():
            try:
                result = conform_audio(resolved)
            except Exception as error:  # reported to the user on the Tk thread
                self._schedule(self._on_import_failed, str(error))
                return
            self._schedule(self._on_import_done, result)

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _on_import_failed(self, message):
        self._import_active = False
        self.status.set(message)
        messagebox.showerror(self.translate("Abrir áudio"), message)

    def _on_import_done(self, result):
        self._import_active = False
        if not self.open_wav(result.working):
            return
        note = self.translate("Original preservado; editando cópia PCM 24 bits de {fmt}: {name}").format(
            fmt=result.source_format, name=result.source.name)
        if result.warnings:
            note = f"{note} · {result.warnings[0]}"
        self.status.set(note)

    def _build_project_snapshot(self, *, include_selection: bool = False) -> Project:
        assert self.info is not None and self.source is not None and self.fingerprint is not None
        selections: tuple[SampleSpan, ...] = ()
        if (
            include_selection
            and self.selection_span is not None
            and self.selection_span.frames > 0
            and self.selection_span.end_frame <= self.info.frames
        ):
            selections = (self.selection_span,)
        return Project(
            revision_id=self.history.revision_id if self.history is not None else 1,
            source_path=str(self.source),
            source_fingerprint=self.fingerprint,
            source_sha256=self.source_sha256,
            rate_hz=self.info.rate_hz,
            channels=self.info.channels,
            frames=self.info.frames,
            selections=selections,
            profiles=dict(self.profiles),
            operations=tuple(op.to_dict() for op in self.operations),
            renders=tuple(dict(item) for item in self.render_history),
            markers=tuple(self.markers),
            regions=tuple(self.regions),
        )

    def _cancel_view_renders(self):
        self._overview_cancel_event.set()
        self._detail_cancel_event.set()
        self.render_seq += 1
        self._overview_seq += 1

    def open_wav(self, path) -> bool:
        if self.render_job_active:
            return False
        resolved = Path(path).resolve()
        try:
            info = probe(resolved)
            fingerprint = SourceFingerprint.from_path(resolved)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            messagebox.showerror(self.translate("Abrir WAV"), str(error))
            return False
        self.stop_playback()
        self._source_version += 1
        self._cancel_view_renders()
        self.info = info
        self.source = resolved
        self.fingerprint = fingerprint
        self.source_sha256 = None
        self.channels = info.channels
        self.duration = info.duration_s
        self.view_span = SampleSpan(0, info.frames)
        self.selection_span = None
        self.selection_channels = None
        self.cursor_frame = None
        self.cleaned = None
        self.residual = None
        self.profiles = {}
        self.operations = []
        self.render_history = []
        self.regions = []
        self.markers = []
        self._region_seq = 0
        self.anchor_frame = None
        self.last_views = []
        self.last_wave_views = []
        self.overview_views = []
        self.overview_images = []
        self.overview_items = []
        self.overview_canvas.delete("all")
        self.vertical_gain = 1.0
        with self._cache_lock:
            self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        with self._wave_cache_lock:
            self.wave_cache = WaveformCache(max_bytes=WAVE_CACHE_MAX_BYTES)
        self.history = None
        self.history = EditHistory(self._build_project_snapshot(), description="Abrir WAV")
        self._set_entries("0", "")
        self.filename.set(f"{info.path.name}  ·  {info.rate_hz:,} Hz  ·  {info.sample_width * 8} bits  ·  {info.duration_s:.2f} s")
        self._build_plots()
        self._refresh_regions_ui()
        self._refresh_markers_ui()
        self.status.set(
            "Renderizando espectrograma…"
            if self.layer.get() == "Espectrograma"
            else "Renderizando waveform…"
        )
        self.refresh_buttons()
        self.request_overview_render()
        self.request_render(check_source=False)
        self._request_source_hash()
        return True

    def _request_source_hash(self):
        source, fingerprint, version = self.source, self.fingerprint, self._source_version

        def worker():
            try:
                with source.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if SourceFingerprint.from_path(source) != fingerprint:
                    return
            except OSError:
                return
            self._schedule(self._apply_source_hash, version, fingerprint, digest)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_source_hash(self, version, fingerprint, digest):
        if not self._closed and version == self._source_version and fingerprint == self.fingerprint:
            self.source_sha256 = digest

    def translate(self, label: str) -> str:
        language = getattr(self, "language", None)
        return translate(language.get() if language is not None else "Português", label)

    def _plot_label_text(self, channel_name: str) -> str:
        if self.info is None:
            return channel_name
        if self.layer.get() == "Waveform":
            return f"{channel_name}  ·  {self.translate('Forma de onda (min/max)')}"
        return f"{channel_name}  ·  {self.translate('Frequência')} 0–{self.info.rate_hz / 2000:g} kHz"

    def _build_plots(self):
        for child in self.plots_frame.winfo_children():
            if child is not self.empty_state:
                child.destroy()
        self.plots.clear()
        self.plot_items.clear()
        self.plot_labels.clear()
        self.images.clear()
        if self.info is None:
            self.empty_state.place(relx=.5, rely=.5, anchor="center")
            self.axis_text.set("")
            self.ruler.delete("all")
            return
        self.empty_state.place_forget()
        for name in self.info.channel_names:
            lbl = ttk.Label(
                self.plots_frame,
                text=self._plot_label_text(name), style="PanelMuted.TLabel", padding=(8, 4),
            )
            lbl.pack(fill="x")
            self.plot_labels.append(lbl)
            canvas = tk.Canvas(
                self.plots_frame,
                width=1,
                height=self.plot_height,
                highlightthickness=0,
                bg=PLOT,
            )
            canvas.pack(fill="x")
            item_id = canvas.create_image(0, 0, anchor="nw")
            canvas.bind("<ButtonPress-1>", self.select_begin)
            canvas.bind("<B1-Motion>", self.select_move)
            canvas.bind("<ButtonRelease-1>", self.select_end)
            canvas.bind("<MouseWheel>", self.on_mouse_wheel)
            canvas.bind("<Shift-MouseWheel>", self.on_shift_mouse_wheel)
            canvas.bind("<Motion>", self.on_cursor_move)
            self.plots.append(canvas)
            self.plot_items.append(item_id)
        self._schedule_plot_resize()
        self._update_axis_label()

    def _schedule_plot_resize(self, _event=None):
        if self._plot_resize_job is not None:
            self.window.after_cancel(self._plot_resize_job)
        self._plot_resize_job = self.window.after(115, self._measure_plots)

    def _measure_plots(self):
        self._plot_resize_job = None
        width = self.plots_frame.winfo_width()
        if self._closed or width < 2:
            return
        labels = sum(label.winfo_reqheight() for label in self.plot_labels)
        available = self.plots_frame.winfo_height() - labels
        height = max(44, available // max(1, len(self.plots)))
        self._resize_plots(width, height)

    def _resize_plots(self, width, height):
        width, height = min(3840, width), min(576, height)
        if (width, height) == (self.plot_width, self.plot_height):
            return
        width_changed = width != self.plot_width
        self.plot_width, self.plot_height = width, height
        self.overview_canvas.configure(width=width)
        for canvas in self.plots:
            canvas.configure(height=height)
        if not self.info:
            return
        self.last_views = []
        self.last_wave_views = []
        for canvas, item_id in zip(self.plots, self.plot_items):
            canvas.itemconfigure(item_id, image="")
        if width_changed:
            self.overview_canvas.delete("overview_img")
            self.request_overview_render()
        self.request_render()

    def _draw_time_ruler(self):
        self.ruler.delete("all")
        if self.info is None or self.view_span is None:
            return
        width = self.plot_width
        divisions = max(1, width // 105)
        for index in range(divisions + 1):
            x = round((width - 1) * index / divisions)
            frame = self.view_span.start_frame + round(self.view_span.frames * index / divisions)
            minutes, millis = divmod(round(frame * 1000 / self.info.rate_hz), 60000)
            label = f"{minutes:02d}:{millis / 1000:06.3f}"
            anchor = "w" if index == 0 else "e" if index == divisions else "center"
            inset = 5 if index == 0 else -5 if index == divisions else 0
            self.ruler.create_text(x + inset, 9, text=label, anchor=anchor,
                                   fill=MUTED, font=("Consolas", 9))
            self.ruler.create_line(x, 18, x, 25, fill="#687c89")

    def _update_axis_label(self):
        self._draw_time_ruler()
        if self.info is None or self.view_span is None:
            self.axis_text.set("")
            return
        start_s = frame_to_seconds(self.view_span.start_frame, self.info.rate_hz)
        end_s = frame_to_seconds(self.view_span.end_frame, self.info.rate_hz)
        zoom_factor = self.info.frames / self.view_span.frames if self.view_span.frames else 1.0
        extra = f"  ·  V {self.vertical_gain:.2g}x" if self.layer.get() == "Waveform" else ""
        self.axis_text.set(f"{start_s:.3f} s  →  {end_s:.3f} s  ·  Zoom {zoom_factor:.1f}x{extra}")

    def _check_source_changed(self) -> bool:
        """Detect external WAV changes on disk and invalidate stale state."""
        if self.source is None or self.info is None:
            return False
        try:
            current_fp = SourceFingerprint.from_path(self.source)
        except OSError as error:
            self._source_version += 1
            self._cancel_view_renders()
            with self._cache_lock:
                self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
            with self._wave_cache_lock:
                self.wave_cache = WaveformCache(max_bytes=WAVE_CACHE_MAX_BYTES)
            self.cleaned = None
            self.residual = None
            self.last_views = []
            self.last_wave_views = []
            self.overview_views = []
            self.status.set(f"Arquivo original indisponível: {error}")
            self.refresh_buttons()
            return True

        if current_fp == self.fingerprint:
            return False

        self.stop_playback()
        self._source_version += 1
        self._cancel_view_renders()
        with self._cache_lock:
            self.cache = SpectrogramCache(max_bytes=CACHE_MAX_BYTES)
        with self._wave_cache_lock:
            self.wave_cache = WaveformCache(max_bytes=WAVE_CACHE_MAX_BYTES)
        self.cleaned = None
        self.residual = None
        self.profiles = {}
        self.operations = []
        self.render_history = []
        self.regions = []
        self.markers = []
        self._region_seq = 0
        self.last_views = []
        self.last_wave_views = []
        self.overview_views = []
        self.overview_images = []
        self.overview_items = []
        self.overview_canvas.delete("all")

        try:
            new_info = probe(self.source)
        except (OSError, EOFError, ValueError, wave.Error) as error:
            self.fingerprint = None
            self.selection_span = None
            self.selection_channels = None
            self.cursor_frame = None
            self.anchor_frame = None
            self.history = None
            self._refresh_regions_ui()
            self._refresh_markers_ui()
            self.status.set(f"Arquivo alterado no disco e inválido: {error}")
            self.refresh_buttons()
            return True

        self.info = new_info
        self.fingerprint = current_fp
        self.source_sha256 = None
        self.channels = new_info.channels
        self.duration = new_info.duration_s
        self.view_span = SampleSpan(0, new_info.frames)
        self.selection_span = None
        self.selection_channels = None
        self.cursor_frame = None
        self.anchor_frame = None
        self.history = EditHistory(self._build_project_snapshot(), description="Recarregar WAV")
        self._set_entries("0", "")
        self.filename.set(f"{new_info.path.name}  ·  {new_info.rate_hz:,} Hz  ·  {new_info.sample_width * 8} bits  ·  {new_info.duration_s:.2f} s")
        self._build_plots()
        self._refresh_regions_ui()
        self._refresh_markers_ui()
        self.status.set("Arquivo alterado no disco. Visualização recarregada e seleção limpa.")
        self.refresh_buttons()
        self.request_overview_render()
        self.request_render(check_source=False)
        self._request_source_hash()
        return True

    def request_overview_render(self):
        if self.info is None:
            return
        self._overview_cancel_event.set()
        self._overview_cancel_event = threading.Event()
        cancel_event = self._overview_cancel_event
        self._overview_seq += 1
        seq = self._overview_seq
        src_ver = self._source_version
        info = self.info
        wave_cache = self.wave_cache
        width = self.plot_width
        full_span = SampleSpan(0, info.frames)
        strip_height = max(1, OVERVIEW_HEIGHT // max(1, info.channels))

        def is_cancelled() -> bool:
            return (
                cancel_event.is_set()
                or self._closed
                or seq != self._overview_seq
                or src_ver != self._source_version
            )

        def worker():
            views: list[WaveformView] = []
            ppms: list[bytes] = []
            try:
                for channel in range(info.channels):
                    if is_cancelled():
                        return
                    with self._wave_cache_lock:
                        if is_cancelled():
                            return
                        view = wave_cache.render_view(
                            info.path,
                            channel,
                            full_span,
                            width,
                            info=info,
                            is_cancelled=is_cancelled,
                        )
                    ppm = render_waveform_ppm(view, strip_height, vertical_gain=1.0)
                    views.append(view)
                    ppms.append(ppm)
            except WaveformCancelled:
                return
            except (OSError, EOFError, ValueError, wave.Error) as error:
                self._schedule(self._handle_overview_error, seq, src_ver, str(error))
                return
            if is_cancelled():
                return
            self._schedule(self._apply_overview, seq, src_ver, views, ppms, strip_height)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_overview(self, seq: int, src_ver: int, views, ppms, strip_height: int):
        if (
            self._closed
            or seq != self._overview_seq
            or src_ver != self._source_version
            or self.info is None
        ):
            return
        self.overview_views = views
        self.overview_images = [tk.PhotoImage(data=ppm) for ppm in ppms]
        self.overview_canvas.delete("overview_img")
        self.overview_items = []
        for idx, photo in enumerate(self.overview_images):
            item_id = self.overview_canvas.create_image(
                0,
                idx * strip_height,
                anchor="nw",
                image=photo,
                tags="overview_img",
            )
            self.overview_items.append(item_id)
        self._refresh_overview_overlay()

    def _handle_overview_error(self, seq: int, src_ver: int, message: str):
        if self._closed or seq != self._overview_seq or src_ver != self._source_version:
            return
        self.status.set(f"Falha ao renderizar visão geral: {message}")

    def _refresh_overview_overlay(self):
        self.overview_canvas.delete("view_rect")
        self.overview_canvas.delete("sel_rect")
        self.overview_canvas.delete("cursor")
        if self.info is None or self.info.frames <= 0:
            return
        full_span = SampleSpan(0, self.info.frames)
        cursor = getattr(self, "cursor_frame", None)
        if cursor is not None:
            x = frame_to_pixel(cursor, self.plot_width, full_span)
            self.overview_canvas.create_line(x, 0, x, OVERVIEW_HEIGHT, fill="#f9cc79", tags="cursor")
        sel_px = selection_pixels(self.selection_span, full_span, self.plot_width)
        if sel_px is not None:
            sx0, sx1 = sel_px
            self.overview_canvas.create_rectangle(
                sx0,
                0,
                sx1,
                OVERVIEW_HEIGHT,
                outline="#a4ffe9",
                width=1,
                tags="sel_rect",
            )
        view_px = selection_pixels(self.view_span, full_span, self.plot_width)
        if view_px is not None:
            vx0, vx1 = view_px
            self.overview_canvas.create_rectangle(
                vx0,
                1,
                vx1,
                OVERVIEW_HEIGHT - 1,
                outline="#a9b7c2",
                width=1,
                tags="view_rect",
            )

    def on_overview_click(self, event):
        if self.info is None or self.view_span is None or self.info.frames <= 0:
            return
        full_span = SampleSpan(0, self.info.frames)
        target_frame = pixel_to_frame(event.x, self.plot_width, full_span)
        self.cursor_frame = target_frame
        new_span = center_span_on_frame(self.view_span, self.info.frames, target_frame)
        self._apply_view_span(new_span)

    def request_render(self, check_source: bool = True):
        if self.info is None or self.view_span is None:
            return
        if check_source and self._check_source_changed():
            return
        self._detail_cancel_event.set()
        self._detail_cancel_event = threading.Event()
        cancel_event = self._detail_cancel_event
        self.render_seq += 1
        seq = self.render_seq
        src_ver = self._source_version
        info = self.info
        span = self.view_span
        layer = self.layer.get()
        width, height = self.plot_width, self.plot_height
        self._update_axis_label()
        self.refresh_selection()
        self.refresh_buttons()

        if layer == "Waveform":
            wave_cache = self.wave_cache
            vertical_gain = self.vertical_gain

            def is_cancelled() -> bool:
                return (
                    cancel_event.is_set()
                    or self._closed
                    or seq != self.render_seq
                    or src_ver != self._source_version
                )

            def wave_worker():
                views: list[WaveformView] = []
                ppms: list[bytes] = []
                try:
                    for channel in range(info.channels):
                        if is_cancelled():
                            return
                        with self._wave_cache_lock:
                            if is_cancelled():
                                return
                            view = wave_cache.render_view(
                                info.path,
                                channel,
                                span,
                                width,
                                info=info,
                                is_cancelled=is_cancelled,
                            )
                        ppm = render_waveform_ppm(view, height, vertical_gain=vertical_gain)
                        views.append(view)
                        ppms.append(ppm)
                except WaveformCancelled:
                    return
                except (OSError, EOFError, ValueError, wave.Error) as error:
                    self._schedule(self._handle_render_error, seq, src_ver, str(error))
                    return
                if is_cancelled():
                    return
                self._schedule(self._apply_waveform_render, seq, src_ver, views, ppms, vertical_gain)

            threading.Thread(target=wave_worker, daemon=True).start()
            return

        cache = self.cache
        palette = self.palette.get()
        config = self.stft_config

        def spec_worker():
            views = []
            ppms = []
            try:
                for channel in range(info.channels):
                    if (
                        cancel_event.is_set()
                        or seq != self.render_seq
                        or src_ver != self._source_version
                        or self._closed
                    ):
                        return
                    with self._cache_lock:
                        if (
                            cancel_event.is_set()
                            or seq != self.render_seq
                            or src_ver != self._source_version
                            or self._closed
                        ):
                            return
                        view = cache.render_view(
                            info.path,
                            channel,
                            span,
                            width,
                            height,
                            config=config,
                            info=info,
                        )
                    ppm = render_ppm(view, palette=palette)
                    views.append(view)
                    ppms.append(ppm)
            except (OSError, EOFError, ValueError, wave.Error) as error:
                self._schedule(self._handle_render_error, seq, src_ver, str(error))
                return
            if (
                cancel_event.is_set()
                or seq != self.render_seq
                or src_ver != self._source_version
                or self._closed
            ):
                return
            self._schedule(self._apply_render, seq, src_ver, views, ppms, palette)

        threading.Thread(target=spec_worker, daemon=True).start()

    def _schedule(self, callback, *args):
        if self._closed:
            return
        try:
            self.window.after(0, callback, *args)
        except tk.TclError:
            pass

    def _apply_render(self, seq: int, src_ver: int, views, ppms, rendered_palette: str):
        if (
            self._closed
            or seq != self.render_seq
            or src_ver != self._source_version
            or self.layer.get() != "Espectrograma"
            or len(views) != len(self.plots)
        ):
            return
        self.last_views = views
        current_palette = self.palette.get()
        if current_palette != rendered_palette and current_palette in PALETTES:
            ppms = [render_ppm(view, palette=current_palette) for view in views]
        self.images = [tk.PhotoImage(data=ppm) for ppm in ppms]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()
        if not self.render_job_active and self.status.get() in (
            "Renderizando espectrograma…",
            "Renderizando waveform…",
        ):
            self.status.set("Arraste no gráfico um trecho com apenas ruído.")

    def _apply_waveform_render(
        self,
        seq: int,
        src_ver: int,
        views: list[WaveformView],
        ppms: list[bytes],
        rendered_gain: float,
    ):
        if (
            self._closed
            or seq != self.render_seq
            or src_ver != self._source_version
            or self.layer.get() != "Waveform"
            or len(views) != len(self.plots)
        ):
            return
        self.last_wave_views = views
        if abs(self.vertical_gain - rendered_gain) > 1e-9:
            ppms = [
                render_waveform_ppm(view, self.plot_height, vertical_gain=self.vertical_gain)
                for view in views
            ]
        self.images = [tk.PhotoImage(data=ppm) for ppm in ppms]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()
        self.refresh_buttons()
        if not self.render_job_active and self.status.get() in (
            "Renderizando espectrograma…",
            "Renderizando waveform…",
        ):
            self.status.set("Arraste no gráfico um trecho com apenas ruído.")

    def _handle_render_error(self, seq: int, src_ver: int, message: str):
        if self._closed or seq != self.render_seq or src_ver != self._source_version:
            return
        self.status.set(f"Falha ao renderizar visualização: {message}")

    def on_palette_change(self, *_):
        if self.layer.get() != "Espectrograma":
            return
        if not self.last_views or len(self.last_views) != len(self.plots):
            return
        palette = self.palette.get()
        self.images = [tk.PhotoImage(data=render_ppm(view, palette=palette)) for view in self.last_views]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()

    def on_layer_change(self, *_):
        if self.info is None or self.view_span is None:
            self.refresh_buttons()
            return
        for lbl, name in zip(self.plot_labels, self.info.channel_names):
            lbl.configure(text=self._plot_label_text(name))
        self._update_axis_label()
        self.refresh_buttons()
        layer = self.layer.get()
        if layer == "Espectrograma":
            if (
                self.last_views
                and len(self.last_views) == len(self.plots)
                and self.last_views[0].span == self.view_span
            ):
                self._detail_cancel_event.set()
                self.render_seq += 1
                palette = self.palette.get()
                self.images = [
                    tk.PhotoImage(data=render_ppm(view, palette=palette))
                    for view in self.last_views
                ]
                for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
                    canvas.itemconfigure(item_id, image=photo)
                self.refresh_selection()
            else:
                self.request_render(check_source=False)
        else:
            if (
                self.last_wave_views
                and len(self.last_wave_views) == len(self.plots)
                and self.last_wave_views[0].span == self.view_span
            ):
                self._detail_cancel_event.set()
                self.render_seq += 1
                self._redraw_waveform_from_views()
            else:
                self.request_render(check_source=False)

    def _redraw_waveform_from_views(self):
        if (
            self.layer.get() != "Waveform"
            or not self.last_wave_views
            or len(self.last_wave_views) != len(self.plots)
        ):
            return
        self.images = [
            tk.PhotoImage(data=render_waveform_ppm(view, self.plot_height, vertical_gain=self.vertical_gain))
            for view in self.last_wave_views
        ]
        for canvas, item_id, photo in zip(self.plots, self.plot_items, self.images):
            canvas.itemconfigure(item_id, image=photo)
        self.refresh_selection()

    def _set_vertical_gain(self, gain: float):
        clamped = max(MIN_VERTICAL_GAIN, min(MAX_VERTICAL_GAIN, gain))
        if abs(clamped - self.vertical_gain) < 1e-9:
            self.refresh_buttons()
            return
        self.vertical_gain = clamped
        self._update_axis_label()
        self._redraw_waveform_from_views()
        self.refresh_buttons()

    def vertical_zoom_in(self):
        self._set_vertical_gain(self.vertical_gain * 1.5)

    def vertical_zoom_out(self):
        self._set_vertical_gain(self.vertical_gain / 1.5)

    def vertical_zoom_reset(self):
        self._set_vertical_gain(1.0)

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

    def zoom_selection(self):
        if self.info is None or self.view_span is None:
            return
        min_f = min_view_frames(self.info.rate_hz, self.info.frames)
        target = zoom_to_selection(
            self.view_span,
            self._valid_selection(),
            self.info.frames,
            min_frames=min_f,
        )
        if target is None:
            self.status.set("Selecione um trecho antes de dar zoom na seleção.")
            return
        self._apply_view_span(target)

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
        anchor = pixel_to_frame(event.x, self.plot_width, self.view_span)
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
        self.anchor_frame = pixel_to_frame(event.x, self.plot_width, self.view_span)
        self.selection_channels = None
        self.select_move(event)

    def select_move(self, event):
        if self.anchor_frame is None or self.info is None or self.view_span is None:
            return
        current_frame = pixel_to_frame(event.x, self.plot_width, self.view_span)
        self.cursor_frame = current_frame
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
        self.selection_channels = None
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
        rect = selection_pixels(self.selection_span, self.view_span, self.plot_width)
        for canvas in self.plots:
            canvas.delete("interval")
            canvas.delete("cursor")
            cursor = getattr(self, "cursor_frame", None)
            if cursor is not None and self.view_span is not None and self.view_span.start_frame <= cursor <= self.view_span.end_frame:
                x = frame_to_pixel(cursor, self.plot_width, self.view_span)
                canvas.create_line(x, 0, x, self.plot_height, fill="#f9cc79", tags="cursor")
            if rect is not None:
                x0, x1 = rect
                canvas.create_rectangle(
                    x0,
                    0,
                    x1,
                    self.plot_height,
                    outline="#a4ffe9",
                    width=2,
                    tags="interval",
                )
        self._refresh_overview_overlay()

    def on_cursor_move(self, event):
        if self.view_span is not None:
            self.cursor_frame = pixel_to_frame(event.x, self.plot_width, self.view_span)
            self.refresh_selection()

    def _invalidate_render_result(self):
        self.stop_playback()
        self.cleaned = None
        self.residual = None

    def _restore_from_project(self, project: Project):
        self.stop_playback()
        self.profiles = dict(project.profiles)
        self.operations = [_operation_from_dict(item) for item in project.operations]
        self.regions = list(project.regions)
        self.markers = list(project.markers)
        self.render_history = [dict(item) for item in project.renders]
        self.cleaned = None
        self.residual = None
        self._refresh_regions_ui()
        self._refresh_markers_ui()
        self.refresh_buttons()

    def undo(self):
        if self.render_job_active or self.history is None or not self.history.can_undo:
            return
        entry = self.history.undo()
        self._restore_from_project(entry.project)
        self.status.set(f"Desfeito (rev. {entry.revision_id}: {entry.description}).")

    def redo(self):
        if self.render_job_active or self.history is None or not self.history.can_redo:
            return
        entry = self.history.redo()
        self._restore_from_project(entry.project)
        self.status.set(f"Refeito (rev. {entry.revision_id}: {entry.description}).")

    def _format_region_entry(self, region: Region) -> str:
        if self.info is None:
            return region.label or region.id
        start_s = frame_to_seconds(region.start_frame, self.info.rate_hz)
        end_s = frame_to_seconds(region.end_frame, self.info.rate_hz)
        return f"{region.label or region.id} [{start_s:.2f}s–{end_s:.2f}s]"

    def _selected_marker(self) -> Marker | None:
        idx = self.marker_box.current()
        return self.markers[idx] if 0 <= idx < len(self.markers) else None

    def _refresh_markers_ui(self):
        self.marker_box["values"] = tuple(f"{m.label or m.id} [{m.frame}]" for m in self.markers)
        if self.markers:
            self.marker_box.current(0)
        else:
            self.marker_box.set("")

    def _commit_markers(self, project: Project, description: str):
        self.history.commit(project, description)
        self.markers = list(project.markers)
        self._invalidate_render_result()
        self._refresh_markers_ui()
        self.refresh_buttons()

    def create_marker(self):
        if self.render_job_active or self.history is None or self.info is None or self._check_source_changed():
            return
        frame = self.cursor_frame if self.cursor_frame is not None else 0
        marker = Marker(str(uuid.uuid4()), frame, f"Marcador {len(self.markers) + 1}")
        self._commit_markers(self.history.current_project.with_marker_added(marker), "Criar marcador")

    def delete_marker(self):
        if self.render_job_active or self.history is None:
            return
        marker = self._selected_marker()
        if marker is not None:
            self._commit_markers(self.history.current_project.with_marker_deleted(marker.id), "Excluir marcador")

    def rename_marker(self):
        if self.render_job_active or self.history is None:
            return
        marker = self._selected_marker()
        if marker is None:
            return
        label = simpledialog.askstring(self.translate("Renomear marcador"), self.translate("Nome:"),
                                       initialvalue=marker.label, parent=self.window)
        if label is not None and label.strip() != marker.label:
            project = replace(self.history.current_project,
                              markers=tuple(replace(m, label=label.strip()) if m.id == marker.id else m for m in self.markers))
            self._commit_markers(project, "Renomear marcador")

    def jump_marker(self):
        marker = self._selected_marker()
        if marker is not None and self.info is not None and self.view_span is not None:
            self.cursor_frame = marker.frame
            self._apply_view_span(center_span_on_frame(self.view_span, self.info.frames, marker.frame))

    def _refresh_regions_ui(self, selected_id: str | None = None):
        prev_region = self._selected_region()
        target_id = selected_id if selected_id is not None else (prev_region.id if prev_region is not None else None)
        values = tuple(self._format_region_entry(region) for region in self.regions)
        self.region_box["values"] = values
        if not self.regions:
            self.region_var.set("")
            return
        chosen_idx = 0
        if target_id is not None:
            for idx, region in enumerate(self.regions):
                if region.id == target_id:
                    chosen_idx = idx
                    break
        self.region_box.current(chosen_idx)

    def _selected_region(self) -> Region | None:
        if not self.regions:
            return None
        try:
            idx = self.region_box.current()
        except tk.TclError:
            return None
        if 0 <= idx < len(self.regions):
            return self.regions[idx]
        return None

    def _next_region_id(self) -> tuple[str, int]:
        existing = {region.id for region in self.regions}
        seq = max(self._region_seq + 1, len(self.regions) + 1)
        while f"reg-{seq}" in existing:
            seq += 1
        self._region_seq = seq
        return f"reg-{seq}", seq

    def create_region(self):
        if self.render_job_active or self.info is None or self.history is None:
            return
        if self._check_source_changed():
            return
        selection = self._valid_selection()
        if selection is None:
            self.status.set("Selecione um trecho antes de criar uma região.")
            return
        reg_id, seq = self._next_region_id()
        region = Region(
            id=reg_id,
            start_frame=selection.start_frame,
            end_frame=selection.end_frame,
            label=f"Região {seq}",
            channels=self.selection_channels,
        )
        updated = self.history.current_project.with_region_added(region)
        self.history.commit(updated, f"Criar região {region.id}")
        self._invalidate_render_result()
        self.regions = list(updated.regions)
        self._refresh_regions_ui(selected_id=region.id)
        self.status.set(f"Região criada: {region.label or region.id}")
        self.refresh_buttons()

    def select_region(self):
        if self.info is None:
            return
        region = self._selected_region()
        if region is None:
            return
        self.selection_span = region.span
        self.selection_channels = region.channels
        self.cursor_frame = region.start_frame
        start_s = frame_to_seconds(region.start_frame, self.info.rate_hz)
        end_s = frame_to_seconds(region.end_frame, self.info.rate_hz)
        self._set_entries(f"{start_s:.6f}", f"{end_s:.6f}")
        self.refresh_selection()
        self.status.set(f"Região selecionada: {region.label or region.id}")

    def rename_region(self):
        if self.render_job_active or self.info is None or self.history is None:
            return
        region = self._selected_region()
        if region is None:
            return
        new_label = simpledialog.askstring(
            self.translate("Renomear região"),
            self.translate("Novo nome da região:"),
            initialvalue=region.label,
            parent=self.window,
        )
        if new_label is None:
            return
        cleaned_label = new_label.strip()
        if cleaned_label == region.label:
            return
        updated = self.history.current_project.with_region_renamed(region.id, cleaned_label)
        self.history.commit(updated, f"Renomear região {region.id}")
        self._invalidate_render_result()
        self.regions = list(updated.regions)
        self._refresh_regions_ui(selected_id=region.id)
        self.status.set(f"Região renomeada: {cleaned_label or region.id}")
        self.refresh_buttons()

    def delete_region(self):
        if self.render_job_active or self.info is None or self.history is None:
            return
        region = self._selected_region()
        if region is None:
            return
        updated = self.history.current_project.with_region_deleted(region.id)
        self.history.commit(updated, f"Excluir região {region.id}")
        self._invalidate_render_result()
        self.regions = list(updated.regions)
        self._refresh_regions_ui()
        self.status.set(f"Região excluída: {region.label or region.id}")
        self.refresh_buttons()

    def play_region(self):
        if (
            self.render_job_active
            or self.info is None
            or self.source is None
            or self.fingerprint is None
            or self.history is None
        ):
            return
        if self._check_source_changed():
            return
        region = self._selected_region()
        if region is None:
            return
        self.select_region()
        self._start_region_render_job(region=region, destination=None)

    def play_selection(self, output: str):
        if self.render_job_active or self.info is None or self.history is None:
            return
        if self._check_source_changed():
            return
        span = self._valid_selection() or SampleSpan(0, self.info.frames)
        region = Region("selection", span.start_frame, span.end_frame,
                        channels=self.selection_channels)
        self._start_region_render_job(region=region, destination=None, output=output)

    def export_region(self):
        if (
            self.render_job_active
            or self.info is None
            or self.source is None
            or self.fingerprint is None
            or self.history is None
        ):
            return
        if self._check_source_changed():
            return
        region = self._selected_region()
        if region is None:
            return
        self.select_region()
        raw_slug = region.label or region.id
        safe_slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_slug).strip("_") or region.id
        name = filedialog.asksaveasfilename(
            title=self.translate("Exportar região"),
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
            initialfile=f"{self.source.stem}-{safe_slug}.wav",
        )
        if not name:
            return
        destination = Path(name)
        try:
            if os.path.lexists(destination):
                raise ValueError("Arquivo de destino já existe. Escolha um novo caminho.")
            if destination.exists() and os.path.samefile(destination, self.source):
                raise ValueError("Escolha um caminho diferente do WAV original.")
        except (OSError, ValueError) as error:
            messagebox.showerror(self.translate("Exportar região"), str(error))
            return
        self._start_region_render_job(region=region, destination=destination)

    def _start_region_render_job(self, *, region: Region, destination: Path | None, output: str = "treated"):
        if (
            self.info is None
            or self.source is None
            or self.fingerprint is None
            or self.history is None
        ):
            return
        self.stop_playback()
        self.render_job_active = True
        self._cancel_event = threading.Event()
        cancel_event = self._cancel_event
        self._job_seq += 1
        job_seq = self._job_seq
        pinned_revision = self.history.revision_id
        pinned_source_version = self._source_version
        pinned_selection = (self.selection_span, self.selection_channels)

        source = self.source
        fingerprint = self.fingerprint
        config = self.stft_config
        operations = () if output == "original" else tuple(self.operations)
        render_output = "treated" if output == "original" else output
        profiles_map = dict(self.profiles)
        is_export = destination is not None
        label = (
            f"Exportando região {region.label or region.id}…"
            if is_export
            else f"Renderizando região {region.label or region.id}…"
        )
        job_dir: Path | None = None
        if destination is None:
            job_dir = Path(tempfile.mkdtemp(dir=self.workspace))
            out_path = job_dir / "regiao.wav"
        else:
            out_path = destination

        self.status.set(label)
        self.refresh_buttons()

        def worker():
            last_pct = -1

            def on_event(event: dict):
                nonlocal last_pct
                if cancel_event.is_set() or self._closed:
                    return
                pct = int(round(float(event.get("progress", 0.0)) * 100))
                if pct != last_pct:
                    last_pct = pct
                    self._schedule(self._on_render_progress, job_seq, label, pct, ())

            try:
                voice_ops, classic_ops = split_operations(operations)
                request = RenderRequest(
                    source=source,
                    span=region.span,
                    channels=region.channels,
                    operations=classic_ops,
                    outputs=(render_output,),
                    output_paths={render_output: out_path},
                    profiles=profiles_map,
                    config=config,
                    expected_fingerprint=fingerprint,
                    # Exports keep the source bit depth; playback previews are 16-bit.
                    sample_width=None if destination is not None else 2,
                )
                result = self._render_chain(
                    request,
                    voice_ops,
                    on_event=on_event,
                    is_cancelled=cancel_event.is_set,
                )
                if cancel_event.is_set():
                    raise RenderCancelled("Render cancelled.")
            except RenderCancelled:
                if job_dir is not None:
                    shutil.rmtree(job_dir, ignore_errors=True)
                self._schedule(self._on_render_cancelled, job_seq)
                return
            except Exception as error:
                if job_dir is not None:
                    shutil.rmtree(job_dir, ignore_errors=True)
                self._schedule(self._on_render_error, job_seq, str(error))
                return

            self._schedule(
                self._on_region_render_success,
                job_seq,
                pinned_revision,
                pinned_source_version,
                job_dir,
                out_path,
                region,
                is_export,
                result,
                pinned_selection,
            )

        threading.Thread(target=worker, daemon=True).start()

    def _on_region_render_success(
        self,
        job_seq: int,
        pinned_revision: int,
        pinned_source_version: int,
        job_dir: Path | None,
        out_path: Path,
        region: Region,
        is_export: bool,
        result,
        pinned_selection=None,
    ):
        if self._closed or job_seq != self._job_seq:
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            return
        if (
            pinned_source_version != self._source_version
            or self.history is None
            or not self.history.is_current_revision(pinned_revision)
        ):
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            self._finish_render_job()
            return
        if self._cancel_event.is_set():
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            self._on_render_cancelled(job_seq)
            return
        if self._check_source_changed():
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            self._finish_render_job()
            return
        if not is_export and pinned_selection is not None and pinned_selection != (self.selection_span, self.selection_channels):
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)
            self.status.set("Seleção alterada; prévia descartada.")
            self._finish_render_job()
            return
        if is_export:
            self.status.set(f"Região exportada: {out_path.name}")
        else:
            self.play(out_path)
            self.status.set(f"Reproduzindo região: {region.label or region.id}")
        self._finish_render_job()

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
        selection_channels = self.selection_channels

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
            op = ProfileDenoiseOp(profile_id=profile.profile_id, limit_db=limit_db,
                                  channels=selection_channels)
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
            history_description=f"Reduzir ruído ({limit_db:g} dB)",
        )

    def _render_chain(self, request, voice_ops, *, on_event, is_cancelled):
        """Classic render, or the voice stage followed by the classic ops."""
        if not voice_ops:
            return render(request, on_event=on_event, is_cancelled=is_cancelled)
        return render_with_voice(request, voice_ops, cache=self.voice_cache,
                                 on_event=on_event, is_cancelled=is_cancelled)

    def voice_enhance(self):
        """Queue local DeepFilterNet3 speech enhancement on the selection (or whole file)."""
        if self.render_job_active or self.info is None or self.source is None or self.fingerprint is None:
            return
        if self._check_source_changed():
            return
        try:
            limit_db = _parse_float(self.voice_limit_db.get(), "Limite (dB)")
            if not (0.0 <= limit_db <= 60.0):
                raise ValueError("Limite (dB) deve estar entre 0 (sem limite) e 60.")
            mix = _parse_float(self.voice_mix.get(), "Mistura (%)")
            if not (0.0 < mix <= 100.0):
                raise ValueError("Mistura (%) deve estar entre 1 e 100.")
        except ValueError as error:
            self.status.set(str(error))
            return
        try:
            status = voice_model_status()
        except Exception as error:  # describe() must never crash the Studio
            status = {"status": f"erro: {error}"}
        if status.get("status") != "ready":
            self.status.set(
                "IA de voz indisponível neste computador (modelo ou ONNX Runtime ausente: "
                f"{status.get('status')}). Nada foi alterado."
            )
            return
        selection = self._valid_selection()
        if selection is not None and selection.frames >= self.info.frames:
            selection = None
        op = VoiceEnhanceOp(span=selection, limit_db=limit_db or None, mix=mix / 100.0)
        existing_profiles = dict(self.profiles)
        existing_ops = tuple(self.operations)

        def build_step(cancel_event: threading.Event):
            if cancel_event.is_set():
                raise RenderCancelled("Render cancelled.")
            return ((*existing_ops, op), existing_profiles, op, None, ())

        where = "seleção" if selection is not None else "arquivo inteiro"
        limit_text = f"{limit_db:g} dB" if limit_db else "sem limite"
        self._start_render_job(
            label=f"Melhorando voz com IA local ({where})…",
            build_step=build_step,
            done_message="Voz tratada pela IA local. Compare antes, depois e resíduo.",
            history_description=f"Voz IA ({where}, {limit_text}, {mix:g}%)",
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
            op = SpectralGainOp(span=selection, band=band, gain_db=gain_db,
                                channels=self.selection_channels)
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
            history_description=f"Máscara {low_hz:g}–{high_hz:g} Hz ({gain_db:+g} dB)",
        )

    def _start_render_job(
        self,
        *,
        label: str,
        build_step,
        done_message: str,
        history_description: str,
    ):
        if (
            self.info is None
            or self.source is None
            or self.fingerprint is None
            or self.history is None
        ):
            return
        self.stop_playback()
        self.render_job_active = True
        self._cancel_event = threading.Event()
        cancel_event = self._cancel_event
        self._job_seq += 1
        job_seq = self._job_seq
        pinned_revision = self.history.revision_id
        pinned_source_version = self._source_version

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
                voice_ops, classic_ops = split_operations(operations)
                request = RenderRequest(
                    source=source,
                    operations=classic_ops,
                    outputs=("treated", "residual"),
                    output_paths={"treated": treated_path, "residual": residual_path},
                    profiles=profiles_map,
                    config=config,
                    expected_fingerprint=fingerprint,
                    sample_width=2,  # playback previews only; exports re-render at source depth
                )
                result = self._render_chain(
                    request,
                    voice_ops,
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
                pinned_revision,
                pinned_source_version,
                job_dir,
                treated_path,
                residual_path,
                new_op,
                new_profile,
                result,
                profile_warnings,
                done_message,
                history_description,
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
        pinned_revision: int,
        pinned_source_version: int,
        job_dir: Path,
        treated_path: Path,
        residual_path: Path,
        new_op: RenderOperation,
        new_profile: NoiseProfile | None,
        result,
        profile_warnings: tuple[str, ...],
        done_message: str,
        history_description: str,
    ):
        if self._closed or job_seq != self._job_seq:
            shutil.rmtree(job_dir, ignore_errors=True)
            return
        if (
            pinned_source_version != self._source_version
            or self.history is None
            or not self.history.is_current_revision(pinned_revision)
        ):
            shutil.rmtree(job_dir, ignore_errors=True)
            self._finish_render_job()
            return
        if self._cancel_event.is_set():
            shutil.rmtree(job_dir, ignore_errors=True)
            self._on_render_cancelled(job_seq)
            return
        if self._check_source_changed():
            shutil.rmtree(job_dir, ignore_errors=True)
            self._finish_render_job()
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
        self.history.commit(self._build_project_snapshot(), history_description)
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
        if self.source_sha256 is None:
            self.status.set("Aguarde a verificação SHA-256 do WAV antes de salvar o projeto.")
            return
        name = filedialog.asksaveasfilename(
            title=self.translate("Salvar projeto"),
            defaultextension=".oar.json",
            filetypes=[(self.translate("Projeto OAR"), "*.oar.json"), ("JSON", "*.json")],
            initialfile=f"{self.source.stem}.oar.json",
        )
        if not name:
            return
        try:
            project = self._build_project_snapshot(include_selection=True)
            saved = save_project(Path(name), project)
            self.status.set(f"Projeto salvo: {saved.name}")
        except (OSError, ValueError) as error:
            messagebox.showerror(self.translate("Salvar projeto"), str(error))

    def open_project_dialog(self):
        if self.render_job_active:
            return
        name = filedialog.askopenfilename(
            title=self.translate("Abrir projeto"),
            filetypes=[(self.translate("Projeto OAR"), "*.oar.json"), ("JSON", "*.json")],
        )
        if not name:
            return
        self._project_open_seq += 1
        token = (self._project_open_seq, self._source_version,
                 self.history.revision_id if self.history is not None else None, self._job_seq)
        self.status.set("Verificando projeto…")
        self._resolve_project_async(Path(name), token)

    def _project_open_current(self, token):
        return not self._closed and not self.render_job_active and token == (
            self._project_open_seq, self._source_version,
            self.history.revision_id if self.history is not None else None, self._job_seq)

    def _resolve_project_async(self, project_path, token, candidate_path=None):
        def worker():
            try:
                project = load_project(project_path)
                restored_ops = [_operation_from_dict(item) for item in project.operations]
                resolved_source = resolve_project_source(project, candidate_path=candidate_path)
                resolved_fingerprint = SourceFingerprint.from_path(resolved_source)
            except (FileNotFoundError, SourceSelectionRequired):
                self._schedule(self._on_project_missing, project_path, token)
                return
            except (OSError, EOFError, ValueError, json.JSONDecodeError, wave.Error) as error:
                self._schedule(self._on_project_error, token, str(error))
                return
            self._schedule(self._on_project_ready, token, project_path, project, restored_ops, resolved_source, resolved_fingerprint)
        threading.Thread(target=worker, daemon=True).start()

    def _on_project_missing(self, project_path, token):
        if not self._project_open_current(token):
            return
        relink = filedialog.askopenfilename(title=self.translate("Religar WAV original do projeto"),
                                            filetypes=[("WAV", "*.wav")])
        if relink:
            self._resolve_project_async(project_path, token, Path(relink))
        else:
            self.status.set("Abertura de projeto cancelada.")

    def _on_project_error(self, token, message):
        if self._project_open_current(token):
            messagebox.showerror(self.translate("Abrir projeto"), message)

    def _on_project_ready(self, token, project_path, project, restored_ops, resolved_source, resolved_fingerprint):
        if not self._project_open_current(token):
            return
        try:
            if SourceFingerprint.from_path(resolved_source) != resolved_fingerprint:
                raise ValueError("WAV alterado após a verificação do projeto. Abra novamente.")
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return

        if not self.open_wav(resolved_source) or self.info is None:
            return
        self.profiles = dict(project.profiles)
        self.source_sha256 = project.source_sha256 or self.source_sha256
        self.operations = restored_ops
        self.render_history = [dict(item) for item in project.renders]
        self.regions = list(project.regions)
        self.markers = list(project.markers)
        self._region_seq = len(self.regions)
        self.history = EditHistory(
            replace(self._build_project_snapshot(), revision_id=project.revision_id),
            description=f"Abrir projeto {project_path.name}",
        )
        self._refresh_regions_ui()
        self._refresh_markers_ui()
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
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
                    | (winsound.SND_LOOP if self.loop_playback.get() else 0),
                )
            except RuntimeError as error:
                self.status.set(f"Falha de reprodução: {error}")

    def stop_playback(self):
        winsound.PlaySound(None, 0)

    def export(self):
        if self.source is None or self.info is None or self.history is None or self.render_job_active:
            return
        if self._check_source_changed():
            return
        name = filedialog.asksaveasfilename(
            title=self.translate("Exportar WAV"),
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
            initialfile=f"{self.source.stem}-tratado.wav",
        )
        if name:
            try:
                destination = Path(name)
                if destination.exists() and os.path.samefile(destination, self.source):
                    raise ValueError("Escolha um caminho diferente do WAV original.")
                span = self._valid_selection() or SampleSpan(0, self.info.frames)
                region = Region("selection", span.start_frame, span.end_frame,
                                channels=self.selection_channels)
                self._start_region_render_job(region=region, destination=destination)
            except (OSError, ValueError) as error:
                messagebox.showerror(self.translate("Salvar WAV"), str(error))

    def export_mp4_dialog(self):
        if self.render_job_active:
            return
        video = filedialog.askopenfilename(title=self.translate("Escolher vídeo MP4"),
                                           filetypes=[("MP4", "*.mp4")])
        if not video:
            return
        wav = filedialog.askopenfilename(title=self.translate("Escolher WAV final sincronizado"),
                                         filetypes=[("WAV", "*.wav")])
        if not wav:
            return
        destination = filedialog.asksaveasfilename(
            title=self.translate("Exportar MP4"), defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4")], initialfile=f"{Path(video).stem}-tratado.mp4",
        )
        if not destination:
            return

        self.stop_playback()
        self._job_seq += 1
        job_seq = self._job_seq
        cancel_event = self._cancel_event = threading.Event()
        self.render_job_active = True
        self.status.set("Preparando exportação MP4…")
        self.refresh_buttons()
        stages = {
            "source_sync": "Conferindo a sincronia entre o vídeo e o WAV…",
            "aac": "Codificando AAC e conferindo o pico real…",
            "mux": "Copiando a imagem e montando o MP4…",
            "verify": "Conferindo a imagem e a sincronia do MP4…",
        }

        def schedule_stage(stage):
            self._schedule(self._show_mp4_stage, job_seq, stages[stage])

        def worker():
            try:
                result = export_mp4(Path(video), Path(wav), Path(destination),
                                    is_cancelled=cancel_event.is_set, on_stage=schedule_stage)
            except RenderCancelled:
                self._schedule(self._on_render_cancelled, job_seq)
            except Exception as error:
                self._schedule(self._on_render_error, job_seq, str(error))
            else:
                self._schedule(self._on_mp4_exported, job_seq, Path(destination), result)

        threading.Thread(target=worker, daemon=True).start()

    def _show_mp4_stage(self, job_seq, text):
        if job_seq == self._job_seq and self.render_job_active and not self._cancel_event.is_set():
            self.status.set(text)

    def _on_mp4_exported(self, job_seq, destination, result):
        if self._closed or job_seq != self._job_seq:
            return
        text = self.translate("MP4 exportado: {name} · {frames} quadros preservados · WAV → MP4: {lag:.2f} ms em {windows} janelas · {lufs:.1f} LUFS / {peak:.1f} dBTP")
        status = text.format(name=destination.name, frames=result.video_frames,
                             lag=result.output_sync.max_lag_ms, windows=result.output_sync.windows,
                             lufs=result.integrated_lufs, peak=result.true_peak_dbtp)
        if result.source_sync is None:
            status += " · " + self.translate("Vídeo base sem áudio de referência")
        else:
            status += " · " + self.translate("Vídeo base → WAV: {lag:.2f} ms").format(lag=result.source_sync.max_lag_ms)
        self.status.set(status)
        self._finish_render_job()

    def close(self):
        if self.render_job_active:
            self._cancel_event.set()
            self._pending_close = True
            self.status.set("Cancelando…")
            return
        self._closed = True
        self._source_version += 1
        self._cancel_view_renders()
        self.stop_playback()
        self.window.destroy()


def main():
    with tempfile.TemporaryDirectory(prefix="studio-") as workspace:
        window = tk.Tk()
        Studio(window, workspace)
        window.mainloop()


if __name__ == "__main__":
    main()
