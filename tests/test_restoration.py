"""Declipper, polarity fix, linear-phase EQ and the objective quality gate."""
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from oar.mastering.eq import Band, apply_fir, design_fir, equalize, magnitude_db
from oar.quality import analyze, check
from oar.restoration.declip import DeclipSettings, clip_mask, declip
from oar.restoration.run import restore_file
from oar.restoration.stereo import MONO, MONO_INVERTED, STEREO, analyze_stereo, fix_polarity

ROOT = Path(__file__).resolve().parents[1]
RATE = 44100


def music(seconds=4.0, seed=1):
    """Harmonic tones with a moving envelope plus a little noise: AR-friendly but not trivial."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    x = np.zeros_like(t)
    for f0, amp in ((110, 1.0), (220, 0.6), (330, 0.4), (523.25, 0.5), (659.3, 0.3), (1318.5, 0.15)):
        x += amp * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.28))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * t) ** 2
    x = x * env + 0.003 * rng.standard_normal(len(t))
    return x / np.max(np.abs(x)) * 0.99


def sdr(ref, est):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - est) ** 2))


def clip_at(x, fraction):
    level = np.quantile(np.abs(x), 1 - fraction)
    return np.clip(x, -level, level), level


def write_wav(path, data, rate=RATE, width=2):
    data = np.atleast_2d(data.T).T
    scale = 2 ** (8 * width - 1)
    ints = np.clip(np.round(data * scale), -scale, scale - 1).astype("<i4")
    raw = b"".join(int(v).to_bytes(4, "little", signed=True)[:width] for v in ints.reshape(-1)) if width == 3 \
        else ints.astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        width, ch, n = w.getsampwidth(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        return np.frombuffer(raw, "<i2").reshape(-1, ch) / 32768.0
    b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
    v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return (v / float(1 << 23)).reshape(-1, ch)


# ------------------------------------------------------------------ declip

def test_unclipped_input_is_returned_bit_identical():
    x = music(1.0) * 0.5
    x[100] = 0.5  # a lone sample at the peak is not a clipped run
    y, report = declip(x[:, None])
    assert np.array_equal(y[:, 0], x)
    assert report.runs == [0]


@pytest.mark.parametrize("fraction,min_gain_db", [(0.01, 6.0), (0.05, 6.0), (0.10, 5.0)])
def test_declip_recovers_the_true_waveform(fraction, min_gain_db):
    x = music()
    y, _ = clip_at(x, fraction)
    z, report = declip(y[:, None])
    assert report.clipped_fraction[0] == pytest.approx(fraction, rel=0.25)
    assert sdr(x, z[:, 0]) - sdr(x, y) >= min_gain_db


def test_declip_only_touches_clipped_samples_and_respects_the_constraint():
    x = music(2.0)
    y, level = clip_at(x, 0.05)
    z, _ = declip(y[:, None])
    mask, found = clip_mask(y, DeclipSettings())
    assert found == pytest.approx(level * 0.995)
    assert np.array_equal(z[~mask, 0], y[~mask])
    assert np.all(np.sign(y[mask]) * z[mask, 0] >= found - 1e-9)
    assert np.max(np.abs(z)) <= 2.0 * found + 1e-9


# ------------------------------------------------------------------ polarity

def test_stereo_verdicts():
    x = music(1.0)
    rng = np.random.default_rng(3)
    assert analyze_stereo(np.stack([x, -0.9 * x], 1)).verdict == MONO_INVERTED
    assert analyze_stereo(np.stack([x, x], 1)).verdict == MONO
    other = np.roll(x, 517) * 0.8 + 0.2 * rng.standard_normal(len(x))
    assert analyze_stereo(np.stack([x, other], 1)).verdict == STEREO


def test_fix_polarity_folds_inverted_pair_to_mono():
    x = music(1.0)
    out, changed = fix_polarity(np.stack([x, -x], 1))
    assert changed
    assert np.allclose(out[:, 0], x) and np.allclose(out[:, 1], x)
    same, changed = fix_polarity(np.stack([x, x], 1))
    assert not changed and np.array_equal(same[:, 1], x)


def test_restore_file_uses_the_other_channel_where_only_one_clipped(tmp_path):
    x = music(3.0) * 2.0           # true signal, peaks well above full scale
    left = np.clip(x, -0.999, 0.999)
    right = np.clip(-0.93 * x, -0.999, 0.999)   # quieter inverted leg clips less
    src = tmp_path / "mesa.wav"
    write_wav(src, np.stack([left, right], 1))
    out = tmp_path / "restaurada.wav"
    result = restore_file(src, out, headroom_db=-6.0)
    assert result.polarity_fixed and result.stereo.verdict == MONO_INVERTED
    assert result.inverted_gain == pytest.approx(0.93, abs=0.01)
    assert result.both_clipped_fraction < result.clipped_fraction[0]
    y = read_wav(out)
    assert np.allclose(y[:, 0], y[:, 1])
    restored = y[:, 0] / 10 ** (-6 / 20)
    per_channel, _ = declip(left[:, None])
    assert sdr(x, restored) > sdr(x, per_channel[:, 0]) + 1.0
    assert sdr(x, restored) > sdr(x, left) + 10.0
    assert src.read_bytes()  # source untouched and still readable


# ------------------------------------------------------------------ EQ

def test_eq_matches_its_design_and_adds_no_delay():
    bands = [Band("peak", 3000, 4, 0.8), Band("high_shelf", 7000, 5), Band("low_shelf", 180, -2)]
    fir = design_fir(bands, RATE)
    freqs = np.array([100.0, 1000.0, 3000.0, 12000.0])
    want = magnitude_db(bands, RATE, freqs)
    spec = np.fft.rfft(fir, 1 << 16)
    got = 20 * np.log10(np.abs(spec[np.round(freqs / RATE * (1 << 16)).astype(int)]))
    assert np.allclose(got, want, atol=0.3)
    impulse = np.zeros(8000)
    impulse[3000] = 1.0
    assert int(np.argmax(np.abs(apply_fir(impulse, fir)))) == 3000


def test_flat_eq_is_transparent():
    x = music(1.0)
    y = equalize(x, RATE, [Band("peak", 1000, 0.0)])
    assert sdr(x, y) > 60


# ------------------------------------------------------------------ quality gate

def squash(x, amount=0.95):
    """Crude heavy compressor: flattens the slow envelope."""
    w = 2205
    n = len(x) // w * w
    env = np.sqrt((x[:n].reshape(-1, w) ** 2).mean(1)).repeat(w)
    y = x[:n] / (env + 1e-6) ** amount
    return y / np.max(np.abs(y)) * 0.5


def dynamic_source(seconds=24):
    x = music(seconds, seed=7)
    t = np.arange(len(x)) / RATE
    swell = 10 ** ((-18 + 18 * (np.sin(2 * np.pi * t / 12) ** 2)) / 20)   # 18 dB swells
    return x * swell * 0.9


def test_quality_gate_flags_overcompression_and_boom_but_passes_a_clean_copy():
    src = equalize(dynamic_source(), RATE, [Band("high_pass", 250), Band("high_pass", 250)])
    source = analyze(np.stack([src, src], 1), RATE)
    assert source.loudness_range_lu > 8
    assert [f.code for f in check(analyze(np.stack([src, src], 1) * 0.7, RATE), source)] == []
    squashed = squash(src)
    t = np.arange(len(squashed)) / RATE
    boom = squashed + 1.0 * np.std(squashed) * np.sqrt(2) * np.sin(2 * np.pi * 55 * t)
    codes = {f.code for f in check(analyze(np.stack([boom, boom], 1) * 0.3, RATE), source)}
    assert {"sobrecompressao", "embolado"} <= codes


def test_quality_gate_flags_polarity_clipping_and_muffled_treble():
    x = music(6.0) * 0.5
    noise = np.random.default_rng(5).standard_normal(len(x)) * 0.05
    bright = x + noise
    source = analyze(np.stack([bright, bright], 1), RATE)
    dull = equalize(bright, RATE, [Band("high_shelf", 2500, -15)])
    codes = {f.code for f in check(analyze(np.stack([dull, dull], 1), RATE), source)}
    assert "abafado" in codes
    clipped, _ = clip_at(x / 0.5, 0.05)
    report = analyze(np.stack([clipped, -clipped], 1), RATE)
    codes = {f.code for f in check(report)}
    assert {"polaridade", "clipagem"} <= codes
    # an inverted pair must not be measured as silence
    assert report.bands_db["corpo"] > -30


# ------------------------------------------------------------------ CLI

def test_cli_restore_then_check(tmp_path):
    x = music(3.0) * 1.3
    src = tmp_path / "in.wav"
    write_wav(src, np.stack([np.clip(x, -0.999, 0.999), np.clip(-x, -0.999, 0.999)], 1))
    out = tmp_path / "out.wav"
    run = subprocess.run([sys.executable, str(ROOT / "master.py"), "restore", str(src), str(out), "--json"],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    data = json.loads(run.stdout)
    assert data["polarity_fixed"] is True and data["stereo"]["verdict"] == MONO_INVERTED
    run = subprocess.run([sys.executable, str(ROOT / "master.py"), "check", str(out), "--json"],
                         capture_output=True, text=True, cwd=ROOT)
    report = json.loads(run.stdout)
    assert report["render"]["clipped_percent"] == 0.0
    assert report["render"]["stereo_verdict"] == MONO
    run = subprocess.run([sys.executable, str(ROOT / "master.py"), "check", str(src)],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 1 and "polaridade" in run.stdout


def test_streamed_eq_preset_matches_offline_eq(tmp_path):
    from oar.mastering.eq import PRESETS
    x = music(3.0) * 0.3
    src = tmp_path / "in.wav"
    write_wav(src, np.stack([x, x], 1), width=3)
    out = tmp_path / "eq.wav"
    run = subprocess.run([sys.executable, str(ROOT / "master.py"), "process", str(src), str(out),
                          "--eq", "show-presenca", "--json"], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    y = read_wav(out)[:, 0]
    want = equalize(read_wav(src)[:, 0], RATE, PRESETS["show-presenca"])
    assert sdr(want, y) > 60
