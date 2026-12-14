"""Offline DeepFilterNet3 speech enhancement on ONNX Runtime and numpy.

This is a numpy port of the reference offline pipeline of DeepFilterNet3
(``df/enhance.py`` + ``libDF``, v0.5.6): Vorbis-window STFT (960/480 at 48 kHz),
ERB and complex unit-norm features, the three official ONNX graphs
(``enc``, ``erb_dec``, ``df_dec``), ERB gain mask, deep filtering of the lowest
96 bins and inverse STFT. No torch, no Rust extension and no network access.

Long signals are processed in windows of ``core_frames`` with ``context_frames``
of left context and ``lookahead_frames`` of right context. The feature
normalization state is carried exactly across windows; only the recurrent state
of the network is re-warmed on the left context, which is the single (measured)
deviation from a whole-file pass.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import io
import math
from pathlib import Path
import tarfile

import numpy as np

from oar.resample import ReadFn, zero_padded_reader

SAMPLE_RATE_HZ = 48000
FFT_SIZE = 960
HOP_SIZE = 480
FREQ_BINS = FFT_SIZE // 2 + 1
NB_ERB = 32
NB_DF = 96
DF_ORDER = 5
DF_LOOKAHEAD = 2
CONV_LOOKAHEAD = 2
MIN_NB_ERB_FREQS = 2
NORM_ALPHA = 0.99  # get_norm_alpha(): round(exp(-hop / sr / tau), 3) with tau = 1 s
MEAN_NORM_INIT = (-60.0, -90.0)
UNIT_NORM_INIT = (0.001, 0.0001)

DEFAULT_CORE_FRAMES = 1500  # 15 s per window: ~0.6 GB peak RAM in ONNX Runtime
DEFAULT_CONTEXT_FRAMES = 600  # 6 s of recurrent warm-up (GRU state is not exported)
DEFAULT_LOOKAHEAD_FRAMES = 8  # >= conv (2) + deep-filter (2) lookahead
DEFAULT_CROSSFADE_FRAMES = 50  # 0.5 s spectral crossfade between windows

_BUNDLE_MEMBERS = ("enc.onnx", "erb_dec.onnx", "df_dec.onnx", "config.ini")
_MAX_MEMBER_BYTES = 64 * 1024 * 1024


def _freq2erb(freq_hz: float) -> float:
    return 9.265 * math.log1p(freq_hz / (24.7 * 9.265))


def _erb2freq(n_erb: float) -> float:
    return 24.7 * 9.265 * (math.exp(n_erb / 9.265) - 1.0)


def erb_widths(
    sr: int = SAMPLE_RATE_HZ,
    fft_size: int = FFT_SIZE,
    nb_bands: int = NB_ERB,
    min_nb_freqs: int = MIN_NB_ERB_FREQS,
) -> np.ndarray:
    """Number of FFT bins per ERB band, identical to libDF ``erb_fb``."""
    freq_width = np.float32(sr) / np.float32(fft_size)
    erb_low = np.float32(_freq2erb(0.0))
    erb_high = np.float32(_freq2erb(sr // 2))
    step = (erb_high - erb_low) / np.float32(nb_bands)
    widths = [0] * nb_bands
    prev_freq = 0
    freq_over = 0
    for i in range(1, nb_bands + 1):
        f = np.float32(_erb2freq(float(erb_low + np.float32(i) * step)))
        fb = int(round(float(f / freq_width)))
        nb_freqs = fb - prev_freq - freq_over
        if nb_freqs < min_nb_freqs:
            freq_over = min_nb_freqs - nb_freqs
            nb_freqs = min_nb_freqs
        else:
            freq_over = 0
        widths[i - 1] = nb_freqs
        prev_freq = fb
    widths[-1] += 1
    too_large = sum(widths) - (fft_size // 2 + 1)
    if too_large > 0:
        widths[-1] -= too_large
    if sum(widths) != fft_size // 2 + 1:
        raise AssertionError("ERB filterbank does not cover the spectrum.")
    return np.asarray(widths, dtype=np.int64)


def vorbis_window(fft_size: int = FFT_SIZE) -> np.ndarray:
    half = fft_size // 2
    n = np.arange(fft_size, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (n + 0.5) / half)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


_WINDOW = vorbis_window()
_WNORM = np.float32(1.0 / (FFT_SIZE * FFT_SIZE / (2 * HOP_SIZE)))
_ERB_WIDTHS = erb_widths()
_ERB_INDEX = np.repeat(np.arange(NB_ERB), _ERB_WIDTHS)  # bin -> band
_ERB_STARTS = np.concatenate(([0], np.cumsum(_ERB_WIDTHS)[:-1]))


def stft_frames(samples, first_frame: int, n_frames: int) -> np.ndarray:
    """Analysis spectra of frames ``[first_frame, first_frame + n_frames)``.

    Frame ``i`` windows samples ``[(i - 1) * hop, (i + 1) * hop)``; samples
    outside the signal are zero, matching libDF's streaming analysis.
    ``samples`` is an array or a reader ``read(start, stop)``.
    """
    start = (first_frame - 1) * HOP_SIZE
    stop = (first_frame + n_frames) * HOP_SIZE
    read = samples if callable(samples) else zero_padded_reader(np.asarray(samples))
    buf = np.asarray(read(start, stop), dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(buf, FFT_SIZE)[::HOP_SIZE][:n_frames]
    spec = np.fft.rfft(frames * _WINDOW, axis=-1) * _WNORM
    return spec.astype(np.complex64)


class _Synthesis:
    """Streaming inverse STFT with Vorbis overlap-add (libDF ``frame_synthesis``)."""

    def __init__(self) -> None:
        self._mem = np.zeros(FFT_SIZE - HOP_SIZE, dtype=np.float32)

    def process(self, spec: np.ndarray) -> np.ndarray:
        if len(spec) == 0:
            return np.zeros(0, dtype=np.float32)
        frames = np.fft.irfft(spec, n=FFT_SIZE, axis=-1).astype(np.float32) * np.float32(FFT_SIZE)
        frames *= _WINDOW
        first, second = frames[:, :HOP_SIZE], frames[:, HOP_SIZE:]
        out = first.copy()
        out[0] += self._mem
        out[1:] += second[:-1]
        self._mem = second[-1].copy()
        return out.reshape(-1)


@dataclass
class _NormState:
    mean: np.ndarray
    unit: np.ndarray

    @classmethod
    def initial(cls) -> "_NormState":
        return cls(
            np.linspace(*MEAN_NORM_INIT, NB_ERB, dtype=np.float32),
            np.linspace(*UNIT_NORM_INIT, NB_DF, dtype=np.float32),
        )

    def copy(self) -> "_NormState":
        return _NormState(self.mean.copy(), self.unit.copy())


def compute_features(
    spec: np.ndarray,
    state: _NormState,
    snapshot_at: int | None = None,
) -> tuple[np.ndarray, np.ndarray, _NormState | None]:
    """ERB and complex features with exponential normalization (mutates ``state``).

    Returns (feat_erb [T, 32], feat_spec [T, 96] complex, state before frame
    ``snapshot_at`` or None).
    """
    power = spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2
    erb = np.add.reduceat(power, _ERB_STARTS, axis=1) / _ERB_WIDTHS.astype(np.float32)
    erb_db = (np.log10(erb + np.float32(1e-10)) * np.float32(10.0)).astype(np.float32)
    mag = np.abs(spec[:, :NB_DF]).astype(np.float32)
    alpha = np.float32(NORM_ALPHA)
    beta = np.float32(1.0) - alpha
    feat_erb = np.empty_like(erb_db)
    unit = np.empty((len(spec), NB_DF), dtype=np.float32)
    mean_s, unit_s = state.mean, state.unit
    snap = None
    for t in range(len(spec)):
        if t == snapshot_at:
            snap = _NormState(mean_s.copy(), unit_s.copy())
        mean_s = erb_db[t] * beta + mean_s * alpha
        feat_erb[t] = (erb_db[t] - mean_s) / np.float32(40.0)
        unit_s = mag[t] * beta + unit_s * alpha
        unit[t] = np.sqrt(unit_s)
    if snapshot_at == len(spec):
        snap = _NormState(mean_s.copy(), unit_s.copy())
    state.mean, state.unit = mean_s, unit_s
    feat_spec = (spec[:, :NB_DF] / unit).astype(np.complex64)
    return feat_erb, feat_spec, snap


def _shift_lookahead(x: np.ndarray, frames: int) -> np.ndarray:
    """``ConstantPad2d((0, 0, -n, n))`` on the time axis (axis 0)."""
    out = np.zeros_like(x)
    out[: len(x) - frames] = x[frames:]
    return out


def deep_filter(spec: np.ndarray, coefs: np.ndarray) -> np.ndarray:
    """Apply complex multi-frame filter of order 5 / lookahead 2 to the lowest bins.

    ``spec``: [T, F] complex, ``coefs``: [T, NB_DF, DF_ORDER] complex.
    """
    t = len(spec)
    pad_front = DF_ORDER - 1 - DF_LOOKAHEAD
    padded = np.zeros((t + DF_ORDER - 1, NB_DF), dtype=np.complex64)
    padded[pad_front : pad_front + t] = spec[:, :NB_DF]
    out = np.zeros((t, NB_DF), dtype=np.complex64)
    for n in range(DF_ORDER):
        out += padded[n : n + t] * coefs[:, :, n]
    return out


class DeepFilterNet3Model:
    """The three DeepFilterNet3 ONNX graphs loaded from the verified release tarball."""

    def __init__(self, bundle_path: Path | str, provider: str = "CPUExecutionProvider",
                 *, threads: int | None = None) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        members = read_bundle(bundle_path)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None:
            options.intra_op_num_threads = threads
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        self.provider = provider
        self.enc = ort.InferenceSession(members["enc.onnx"], options, providers=providers)
        self.erb_dec = ort.InferenceSession(members["erb_dec.onnx"], options, providers=providers)
        self.df_dec = ort.InferenceSession(members["df_dec.onnx"], options, providers=providers)
        self.config = members["config.ini"].decode("utf-8")
        _check_config(self.config)

    def run(self, feat_erb: np.ndarray, feat_spec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (erb mask [T, 32], df coefs [T, 96, 5] complex, lsnr [T])."""
        t = len(feat_erb)
        erb_in = _shift_lookahead(feat_erb, CONV_LOOKAHEAD)[None, None].astype(np.float32)
        spec_in = _shift_lookahead(feat_spec, CONV_LOOKAHEAD)
        spec_in = np.stack((spec_in.real, spec_in.imag))[None].astype(np.float32)
        e0, e1, e2, e3, emb, c0, lsnr = self.enc.run(None, {"feat_erb": erb_in, "feat_spec": spec_in})
        (mask,) = self.erb_dec.run(["m"], {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})
        (coefs,) = self.df_dec.run(["coefs"], {"emb": emb, "c0": c0})
        coefs = coefs.reshape(t, NB_DF, DF_ORDER, 2)
        coefs_c = (coefs[..., 0] + 1j * coefs[..., 1]).astype(np.complex64)
        return mask.reshape(t, NB_ERB), coefs_c, lsnr.reshape(t)


def _check_config(text: str) -> None:
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read_string(text)
    expected = {
        ("train", "model"): "deepfilternet3",
        ("df", "sr"): str(SAMPLE_RATE_HZ),
        ("df", "fft_size"): str(FFT_SIZE),
        ("df", "hop_size"): str(HOP_SIZE),
        ("df", "nb_erb"): str(NB_ERB),
        ("df", "nb_df"): str(NB_DF),
        ("df", "df_order"): str(DF_ORDER),
        ("df", "df_lookahead"): str(DF_LOOKAHEAD),
        ("df", "norm_tau"): "1",
        ("df", "min_nb_erb_freqs"): str(MIN_NB_ERB_FREQS),
        ("deepfilternet", "conv_lookahead"): str(CONV_LOOKAHEAD),
        ("deepfilternet", "mask_pf"): "False",
    }
    for (section, key), value in expected.items():
        if cfg.get(section, key, fallback=None) != value:
            raise ValueError(f"Unexpected DeepFilterNet3 config {section}.{key}.")


def read_bundle(bundle_path: Path | str) -> dict[str, bytes]:
    """Read the ONNX graphs and config from the release ``.tar.gz`` into memory.

    Nothing is extracted to disk; only regular-file members with the expected
    base names are read.
    """
    found: dict[str, bytes] = {}
    with tarfile.open(bundle_path, mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name.rsplit("/", 1)[-1]
            if name not in _BUNDLE_MEMBERS:
                continue
            if not member.isreg() or member.size > _MAX_MEMBER_BYTES or name in found:
                raise ValueError(f"Unexpected model bundle member: {member.name}")
            handle = tar.extractfile(member)
            if handle is None:
                raise ValueError(f"Unreadable model bundle member: {member.name}")
            found[name] = handle.read()
    missing = [name for name in _BUNDLE_MEMBERS if name not in found]
    if missing:
        raise ValueError(f"Model bundle is missing: {', '.join(missing)}")
    return found


def enhance_spectrum(
    model: DeepFilterNet3Model,
    spec: np.ndarray,
    feat_erb: np.ndarray,
    feat_spec: np.ndarray,
    atten_lim_db: float | None,
) -> np.ndarray:
    """Enhanced spectrum for one window (same frames as ``spec``)."""
    mask, coefs, _ = model.run(feat_erb, feat_spec)
    gains = mask[:, _ERB_INDEX]
    enhanced = spec * gains
    enhanced[:, :NB_DF] = deep_filter(spec, coefs)
    if atten_lim_db is not None and abs(atten_lim_db) > 0:
        lim = np.float32(10 ** (-abs(atten_lim_db) / 20))
        enhanced = spec * lim + enhanced * (np.float32(1.0) - lim)
    return enhanced.astype(np.complex64)


def enhance(
    model: DeepFilterNet3Model,
    samples: np.ndarray,
    *,
    atten_lim_db: float | None = None,
    core_frames: int = DEFAULT_CORE_FRAMES,
    context_frames: int = DEFAULT_CONTEXT_FRAMES,
    lookahead_frames: int = DEFAULT_LOOKAHEAD_FRAMES,
    crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES,
    is_cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Enhance a mono 48 kHz float array (full scale 1.0); output has the same length."""
    out = np.concatenate(list(enhance_iter(
        model, samples, atten_lim_db=atten_lim_db, core_frames=core_frames,
        context_frames=context_frames, lookahead_frames=lookahead_frames,
        crossfade_frames=crossfade_frames, is_cancelled=is_cancelled, on_progress=on_progress,
    )) or [np.zeros(0, dtype=np.float32)])
    return out


def enhance_iter(
    model: DeepFilterNet3Model,
    samples: np.ndarray | ReadFn,
    *,
    n_samples: int | None = None,
    atten_lim_db: float | None = None,
    core_frames: int = DEFAULT_CORE_FRAMES,
    context_frames: int = DEFAULT_CONTEXT_FRAMES,
    lookahead_frames: int = DEFAULT_LOOKAHEAD_FRAMES,
    crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES,
    is_cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> Iterator[np.ndarray]:
    """Yield enhanced audio in consecutive blocks whose total length equals ``len(samples)``.

    Matches the reference ``enhance(pad=True)``: the signal is extended by one
    FFT of zeros and the STFT/ISTFT delay of ``fft - hop`` samples is removed.
    """
    if (core_frames <= 0 or context_frames < 0 or crossfade_frames < 0
            or crossfade_frames > core_frames
            or lookahead_frames < CONV_LOOKAHEAD + DF_LOOKAHEAD):
        raise ValueError("Invalid DeepFilterNet3 window configuration.")
    if callable(samples):
        if n_samples is None:
            raise ValueError("n_samples is required with a reader.")
        x: np.ndarray | ReadFn = samples
        orig_len = int(n_samples)
    else:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        x, orig_len = zero_padded_reader(arr), len(arr)
    if orig_len == 0:
        return
    total_frames = (orig_len + FFT_SIZE) // HOP_SIZE
    delay = FFT_SIZE - HOP_SIZE
    synth = _Synthesis()
    state = _NormState.initial()  # normalization state before frame `state_frame`
    state_frame = 0
    emitted = 0  # output samples emitted (after delay trimming)
    produced = 0  # synthesized samples so far
    core_start = 0
    tail: np.ndarray | None = None  # previous window's estimate of the next frames
    while core_start < total_frames:
        if is_cancelled is not None and is_cancelled():
            from oar.render import RenderCancelled

            raise RenderCancelled("Voice processing cancelled.")
        core_end = min(total_frames, core_start + core_frames)
        win_start = max(0, core_start - context_frames)
        win_end = min(total_frames, core_end + crossfade_frames + lookahead_frames)
        if win_start != state_frame:
            raise AssertionError("Normalization state is out of sync.")
        spec = stft_frames(x, win_start, win_end - win_start)
        next_start = max(0, core_end - context_frames)
        snap_idx = next_start - win_start
        feat_erb, feat_spec, snap = compute_features(spec, state, snapshot_at=snap_idx)
        assert snap is not None
        state, state_frame = snap, next_start
        enhanced = enhance_spectrum(model, spec, feat_erb, feat_spec, atten_lim_db)
        core = enhanced[core_start - win_start : core_end - win_start]
        if tail is not None and len(tail):
            # The previous window has a warm recurrent state here; fade it out
            # while this window's state settles, so no boundary step remains.
            n = min(len(tail), len(core))
            w = ((np.arange(n, dtype=np.float32) + 0.5) / n)[:, None]
            core = core.copy()
            core[:n] = tail[:n] * (np.float32(1.0) - w) + core[:n] * w
        tail = enhanced[core_end - win_start : min(win_end, core_end + crossfade_frames) - win_start]
        audio = synth.process(core)
        lo = max(0, delay - produced)
        produced += len(audio)
        block = audio[lo:]
        block = block[: max(0, orig_len - emitted)]
        emitted += len(block)
        if len(block):
            yield block
        if on_progress is not None:
            on_progress(core_end / total_frames)
        core_start = core_end
    if emitted != orig_len:
        raise AssertionError("DeepFilterNet3 output length mismatch.")
