"""Run mastering processors over a WAV file in bounded memory and write the result safely."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from oar.audio_io import probe, read_blocks
from oar.dsp import pcm_block, quantize_pcm
from oar.mastering import FULL_SCALE_16
from oar.mastering.dither import make_dither
from oar.render import write_wav_atomic
from oar.spectral import SourceFingerprint

CHUNK = 65536  # multiple of every processor frame size


@dataclass
class ChainResult:
    output_paths: dict[str, Path]
    frames: int
    rate_hz: int
    sample_width: int
    dithered: bool
    clipped_samples: int
    elapsed_s: float
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        return self.elapsed_s / (self.frames / self.rate_hz)


class Stream:
    """Turn a context-based processor into a block stream with hidden latency.

    The processor sees each sample exactly once as "new", so its recursive
    state advances in order and the output does not depend on block sizes.
    """

    def __init__(self, processor, channels: int, chunk: int = CHUNK) -> None:
        self.p = processor
        self.chunk = chunk
        self._buf = np.zeros((processor.context_before, channels))
        self._pos = processor.context_before

    def _run(self, frames: int) -> np.ndarray:
        b, a = self.p.context_before, self.p.context_after
        ext = self._buf[self._pos - b:self._pos + frames + a]
        out = self.p.process(ext, frames)
        self._pos += frames
        return out

    def _trim(self) -> None:
        cut = self._pos - self.p.context_before
        if cut > 0:
            self._buf = self._buf[cut:]
            self._pos -= cut

    def feed(self, block: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, block], axis=0)
        out = []
        while self._buf.shape[0] - self._pos >= self.chunk + self.p.context_after:
            out.append(self._run(self.chunk))
        self._trim()
        return np.concatenate(out, axis=0) if out else np.zeros((0, self._buf.shape[1]))

    def flush(self) -> np.ndarray:
        remaining = self._buf.shape[0] - self._pos
        if remaining <= 0:
            return np.zeros((0, self._buf.shape[1]))
        padded = -(-remaining // 32) * 32
        pad = padded + self.p.context_after - remaining
        self._buf = np.concatenate([self._buf, np.zeros((pad, self._buf.shape[1]))], axis=0)
        out = []
        done = 0
        while done < padded:
            frames = min(self.chunk, padded - done)
            out.append(self._run(frames))
            done += frames
        return np.concatenate(out, axis=0)[:remaining]


def run_chain(blocks, processors, channels: int):
    """Yield (dry, wet) aligned float blocks for an iterable of (frames, channels) blocks."""
    streams = [Stream(p, channels) for p in processors]
    dry_fifo: list[np.ndarray] = []
    dry_have = 0

    def take_dry(n: int) -> np.ndarray:
        nonlocal dry_have
        parts, need = [], n
        while need:
            head = dry_fifo[0]
            if head.shape[0] <= need:
                parts.append(dry_fifo.pop(0))
                need -= head.shape[0]
            else:
                parts.append(head[:need])
                dry_fifo[0] = head[need:]
                need = 0
        dry_have -= n
        return np.concatenate(parts, axis=0)

    for block in blocks:
        dry_fifo.append(block)
        dry_have += block.shape[0]
        data = block
        for s in streams:
            data = s.feed(data)
        if data.shape[0]:
            yield take_dry(data.shape[0]), data
    for i, s in enumerate(streams):
        data = s.flush()
        for later in streams[i + 1:]:
            data = later.feed(data)
        if data.shape[0]:
            yield take_dry(data.shape[0]), data
    assert dry_have == 0, "chain lost samples"


def process_file(source: Path | str, processors_factory, outputs: dict[str, Path], *,
                 sample_width: int | None = None, dither: str = "auto") -> ChainResult:
    """Apply processors in series. `outputs` keys: "treated" (required) and optional "residual".

    `processors_factory(rate_hz, channels)` returns the processor list. The
    residual is source minus treated (what the chain removed or added).
    """
    started = time.perf_counter()
    source = Path(source)
    info = probe(source)
    fp_before = SourceFingerprint.from_path(source)
    out_width = sample_width or info.sample_width
    processors = list(processors_factory(info.rate_hz, info.channels))
    dithers = {name: make_dither(dither, info.sample_width, out_width, stream=name) for name in outputs}
    clipped = 0
    for dest in outputs.values():
        if os.path.lexists(dest):
            raise ValueError(f"Output already exists: {dest}")
    parent = Path(outputs["treated"]).parent
    parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = out_width * info.channels

    def check() -> None:
        if SourceFingerprint.from_path(source) != fp_before:
            raise ValueError("Source WAV changed during processing.")

    # Spool PCM to disk next to the output, so memory stays bounded for long files.
    with tempfile.TemporaryDirectory(prefix=".oar-master-", dir=parent) as scratch:
        spool = {name: Path(scratch) / f"{name}.pcm" for name in outputs}
        handles = {name: open(path, "wb") for name, path in spool.items()}
        try:
            blocks = (pcm_block(b.raw, info.channels, info.sample_width) / FULL_SCALE_16
                      for b in read_blocks(source, block_frames=CHUNK))
            for dry, wet in run_chain(blocks, processors, info.channels):
                for name in outputs:
                    values = (wet if name == "treated" else dry - wet) * FULL_SCALE_16
                    if dithers[name] is not None:
                        values = dithers[name].apply(values)
                    pcm, count = quantize_pcm(values, out_width)
                    clipped += count
                    handles[name].write(pcm)
        finally:
            for handle in handles.values():
                handle.close()
        for path in spool.values():
            if path.stat().st_size != info.frames * frame_bytes:
                raise ValueError("Processing lost samples.")

        def chunks(path: Path):
            with open(path, "rb") as handle:
                while data := handle.read(CHUNK * frame_bytes):
                    yield data

        written: list[Path] = []
        try:
            for name, dest in outputs.items():
                write_wav_atomic(dest, info.rate_hz, info.channels, chunks(spool[name]),
                                 before_publish=check, sample_width=out_width)
                written.append(dest)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise
    stats = {}
    for p in processors:
        stats[f"{type(p).__name__}.max_reduction_db"] = round(p.max_reduction_seen_db, 2)
    return ChainResult(dict(outputs), info.frames, info.rate_hz, out_width,
                       any(d is not None for d in dithers.values()), clipped,
                       time.perf_counter() - started, stats)
