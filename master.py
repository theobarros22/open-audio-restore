"""Mastering tools: loudness/true-peak meter, de-esser, true-peak limiter, dither.

Nothing here overwrites the source: results go to a new file.

Examples:
  python master.py measure mix.wav
  python master.py measure mix.wav --target streaming --json
  python master.py process voz.wav voz-deess.wav --deess --residual sibilancia.wav
  python master.py process mix.wav master.wav --target -14 --ceiling -1 --bits 16
  python master.py restore mesa.wav mesa-restaurada.wav
  python master.py check master.wav --source mesa.wav
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import wave

from oar.ingest import conform_audio
from oar.mastering.chain import process_file
from oar.mastering.eq import PRESETS as EQ_PRESETS, EqProcessor
from oar.mastering.dynamics import Deesser, DeesserSettings, LimiterSettings, TruePeakLimiter
from oar.mastering.loudness import measure_file

TARGETS = {
    "ebu-r128": -23.0,
    "streaming": -14.0,
    "podcast": -16.0,
}


def _fmt(value, unit):
    return "-inf" if value is None or not math.isfinite(value) else f"{value:.1f} {unit}"


def measure(args):
    conformed = conform_audio(args.source)
    for warning in conformed.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    report = measure_file(conformed.working)
    data = report.to_dict()
    data["source"] = str(args.source)
    target = TARGETS.get(args.target, None) if isinstance(args.target, str) else args.target
    if target is not None:
        gain = report.gain_to_target(target)
        data["target_lufs"] = target
        data["gain_to_target_db"] = None if gain is None else round(gain, 2)
        data["true_peak_after_gain_dbtp"] = (
            None if gain is None or not math.isfinite(report.true_peak_dbtp)
            else round(report.true_peak_dbtp + gain, 2))
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print(f"Arquivo:            {args.source}")
    print(f"Formato:            {report.rate_hz} Hz, {report.channels} canal(is), {report.duration_s:.2f} s")
    print(f"Integrado:          {_fmt(report.integrated_lufs, 'LUFS')}")
    print(f"Faixa (LRA):        {report.loudness_range_lu:.1f} LU")
    print(f"Momentâneo máx.:    {_fmt(report.momentary_max_lufs, 'LUFS')}")
    print(f"Curto prazo máx.:   {_fmt(report.short_term_max_lufs, 'LUFS')}")
    print(f"True peak:          {_fmt(report.true_peak_dbtp, 'dBTP')}")
    print(f"Pico de amostra:    {_fmt(report.sample_peak_dbfs, 'dBFS')}")
    if target is not None:
        gain = data["gain_to_target_db"]
        print(f"Alvo:               {target:.1f} LUFS")
        if gain is None:
            print("Ganho até o alvo:   indefinido (sinal abaixo do gate de -70 LUFS)")
        else:
            after = data["true_peak_after_gain_dbtp"]
            print(f"Ganho até o alvo:   {gain:+.1f} dB")
            if after is not None:
                note = "  (passa de -1 dBTP: precisa de limitador)" if after > -1.0 else ""
                print(f"True peak previsto: {after:.1f} dBTP{note}")
    print(f"Tempo de análise:   {report.elapsed_s:.2f} s (RTF {data['rtf']})")
    return 0


def process(args):
    conformed = conform_audio(args.source)
    for warning in conformed.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    source = conformed.working
    before = measure_file(source)
    target = TARGETS.get(args.target) if isinstance(args.target, str) else args.target
    gain_db = args.gain
    if target is not None:
        gain = before.gain_to_target(target)
        if gain is None:
            raise ValueError("Cannot reach a loudness target: the input is below the -70 LUFS gate.")
        gain_db = gain
    use_limiter = args.limit or gain_db != 0.0
    if not (args.deess or use_limiter or args.eq):
        raise ValueError("Nothing to do: choose --eq, --deess, --limit, --gain or --target.")
    deess = DeesserSettings(low_hz=args.deess_low, high_hz=args.deess_high, threshold_db=args.deess_threshold,
                            ratio=args.deess_ratio, max_reduction_db=args.deess_max)
    limit = LimiterSettings(ceiling_dbtp=args.ceiling, lookahead_ms=args.lookahead, release_ms=args.release,
                            input_gain_db=gain_db)
    if use_limiter:
        limit.validate()

    def factory(rate_hz, channels):
        chain = []
        if args.eq:
            chain.append(EqProcessor(rate_hz, channels, EQ_PRESETS[args.eq]))
        if args.deess:
            chain.append(Deesser(rate_hz, channels, deess))
        if use_limiter:
            chain.append(TruePeakLimiter(rate_hz, channels, limit))
        return chain

    width = {16: 2, 24: 3, 32: 4}[args.bits] if args.bits else None
    dither = "off" if args.no_dither else "auto"
    for path in (args.output, args.residual):
        if path is not None and os.path.lexists(path):
            raise ValueError(f"Output already exists: {path}")
    passes = 1
    if target is not None and use_limiter:
        # The limiter removes loudness when it works hard; re-aim up to 3 times
        # on scratch renders so the final file lands within 0.2 LU of the target.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".oar-master-", dir=args.output.parent) as scratch:
            for attempt in range(3):
                trial = Path(scratch) / f"pass{attempt}.wav"
                process_file(source, factory, {"treated": trial}, sample_width=width, dither=dither)
                error = target - measure_file(trial).integrated_lufs
                if not math.isfinite(error) or abs(error) <= 0.2:
                    break
                gain_db = max(-24.0, min(24.0, gain_db + error))
                limit = LimiterSettings(ceiling_dbtp=args.ceiling, lookahead_ms=args.lookahead,
                                        release_ms=args.release, input_gain_db=gain_db)
                passes += 1
    outputs = {"treated": args.output}
    if args.residual is not None:
        outputs["residual"] = args.residual
    result = process_file(source, factory, outputs, sample_width=width, dither=dither)
    after = measure_file(args.output)
    data = {
        "source": str(args.source),
        "output": str(args.output),
        "residual": None if args.residual is None else str(args.residual),
        "bits": 8 * result.sample_width,
        "dithered": result.dithered,
        "gain_db": round(gain_db, 2),
        "passes": passes,
        "before": before.to_dict(),
        "after": after.to_dict(),
        "processing": {**result.stats, "elapsed_s": round(result.elapsed_s, 3), "rtf": round(result.rtf, 4),
                       "clipped_samples": result.clipped_samples},
    }
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    print(f"Saída:              {args.output} ({data['bits']} bits{', com dither TPDF' if result.dithered else ''})")
    if args.residual is not None:
        print(f"Resíduo:            {args.residual}")
    print(f"Integrado:          {_fmt(before.integrated_lufs, 'LUFS')} -> {_fmt(after.integrated_lufs, 'LUFS')}")
    print(f"True peak:          {_fmt(before.true_peak_dbtp, 'dBTP')} -> {_fmt(after.true_peak_dbtp, 'dBTP')}")
    print(f"Faixa (LRA):        {before.loudness_range_lu:.1f} LU -> {after.loudness_range_lu:.1f} LU")
    for key, value in result.stats.items():
        if key.startswith("EqProcessor"):
            print(f"EQ:                 {args.eq}")
            continue
        label = "De-esser" if key.startswith("Deesser") else "Limitador"
        print(f"{label + ' (máx.):':<20}{-value:.1f} dB de redução")
    print(f"Tempo:              {result.elapsed_s:.2f} s (RTF {result.rtf:.3f})")
    return 0


def _load(path, start, duration):
    import numpy as np
    from oar.audio_io import probe, read_blocks
    from oar.dsp import pcm_block
    from oar.mastering import FULL_SCALE_16
    info = probe(path)
    first = int(start * info.rate_hz)
    last = None if duration is None else first + int(duration * info.rate_hz)
    parts, pos = [], 0
    for block in read_blocks(path, block_frames=1 << 18):
        x = pcm_block(block.raw, info.channels, info.sample_width) / FULL_SCALE_16
        lo, hi = max(first - pos, 0), x.shape[0] if last is None else min(last - pos, x.shape[0])
        if hi > lo:
            parts.append(x[lo:hi].astype(np.float32))
        pos += x.shape[0]
        if last is not None and pos >= last:
            break
    data = np.concatenate(parts) if parts else np.zeros((0, info.channels), np.float32)
    return data.astype(np.float64), info.rate_hz


def check(args):
    from oar.quality import analyze, check as run_check
    conformed = conform_audio(args.render)
    data, rate = _load(conformed.working, args.start, args.duration)
    report = analyze(data, rate)
    source = None
    if args.source is not None:
        src = conform_audio(args.source)
        source = analyze(*_load(src.working, args.start, args.duration))
    findings = run_check(report, source)
    errors = [f for f in findings if f.severity == "erro"]
    if args.json:
        print(json.dumps({"render": report.to_dict(), "source": None if source is None else source.to_dict(),
                          "findings": [f.__dict__ for f in findings], "ok": not errors}, indent=2,
                         ensure_ascii=False))
        return 1 if errors else 0
    for label, rep in (("Fonte", source), ("Render", report)):
        if rep is None:
            continue
        d = rep.to_dict()
        print(f"{label}: {d['integrated_lufs']} LUFS, LRA {d['loudness_range_lu']} LU, "
              f"TP {d['true_peak_dbtp']} dBTP, clip {d['clipped_percent']}%, "
              f"correlação {d['correlation']} ({d['stereo_verdict']})")
        print("   bandas (dB):  " + "  ".join(f"{k} {v}" for k, v in d["bands_db"].items()))
    if not findings:
        print("OK: nenhum problema encontrado.")
    for f in findings:
        print(f"[{f.severity.upper()}] {f.code}: {f.message}")
    return 1 if errors else 0


def restore(args):
    from oar.restoration.declip import DeclipSettings
    from oar.restoration.run import restore_file
    if os.path.lexists(args.output):
        raise ValueError(f"Output already exists: {args.output}")
    conformed = conform_audio(args.source)
    for warning in conformed.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    result = restore_file(conformed.working, args.output, declip_on=not args.no_declip,
                          fix_polarity=not args.keep_polarity, headroom_db=args.headroom,
                          settings=DeclipSettings(threshold=args.threshold))
    data = result.to_dict()
    data["source"] = str(args.source)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    s = result.stereo
    print(f"Saída:              {args.output} (24 bits, {args.headroom:+.1f} dB de folga)")
    print(f"Estéreo:            correlação {s.correlation:.3f} -> {s.verdict}"
          + (" (polaridade corrigida, somado em mono)" if result.polarity_fixed else ""))
    print(f"Clipado (fonte):    " + ", ".join(f"{100 * v:.2f}%" for v in result.clipped_fraction))
    if result.both_clipped_fraction is not None:
        print(f"Clipado nos dois:   {100 * result.both_clipped_fraction:.2f}% (o resto veio do outro canal)")
    print(f"Maior trecho:       {max(result.longest_run)} amostras")
    print(f"Tempo:              {result.elapsed_s:.1f} s (RTF {data['rtf']})")
    print("Próximo passo:      master.py process <saída> <master> --target -14")
    return 0


def _target(value):
    if value in TARGETS:
        return value
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"use a number in LUFS or one of {', '.join(TARGETS)}") from None
    if not -70 < number < 0:
        raise argparse.ArgumentTypeError("target must be between -70 and 0 LUFS")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("measure", help="BS.1770-4 / EBU R128 loudness and true peak")
    command.add_argument("source", type=Path)
    command.add_argument("--target", type=_target, default=None,
                         help="LUFS target or preset (ebu-r128=-23, streaming=-14, podcast=-16)")
    command.add_argument("--json", action="store_true")
    command = commands.add_parser("process", help="de-esser, gain/target, true-peak limiter, dither")
    command.add_argument("source", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--residual", type=Path, default=None, help="also write what was removed/added")
    command.add_argument("--eq", choices=sorted(EQ_PRESETS), default=None,
                         help="linear-phase EQ preset, applied first (show-presenca: +4 dB 3 kHz, +5 dB 7 kHz shelf)")
    command.add_argument("--deess", action="store_true", help="split-band de-esser")
    command.add_argument("--deess-low", type=float, default=5000.0, help="Hz (default 5000)")
    command.add_argument("--deess-high", type=float, default=10000.0, help="Hz (default 10000)")
    command.add_argument("--deess-threshold", type=float, default=-30.0, help="band RMS dBFS (default -30)")
    command.add_argument("--deess-ratio", type=float, default=4.0)
    command.add_argument("--deess-max", type=float, default=10.0, help="max reduction dB (default 10)")
    command.add_argument("--limit", action="store_true", help="true-peak limiter (on by default with --gain/--target)")
    command.add_argument("--gain", type=float, default=0.0, help="dB before the limiter")
    command.add_argument("--target", type=_target, default=None,
                         help="integrated LUFS target or preset; sets --gain automatically")
    command.add_argument("--ceiling", type=float, default=-1.0, help="dBTP (default -1)")
    command.add_argument("--lookahead", type=float, default=1.5, help="ms (default 1.5)")
    command.add_argument("--release", type=float, default=100.0, help="ms to recover 6 dB (default 100)")
    command.add_argument("--bits", type=int, choices=(16, 24, 32), default=None,
                         help="output depth (default: same as source); dither applies when reducing")
    command.add_argument("--no-dither", action="store_true")
    command.add_argument("--json", action="store_true")
    command = commands.add_parser("restore", help="fix inverted polarity and rebuild clipped peaks")
    command.add_argument("source", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--no-declip", action="store_true")
    command.add_argument("--keep-polarity", action="store_true", help="do not fold an inverted pair to mono")
    command.add_argument("--headroom", type=float, default=-12.0, help="dB applied to the output (default -12)")
    command.add_argument("--threshold", type=float, default=0.995,
                         help="clipped when |x| >= threshold * channel peak (default 0.995)")
    command.add_argument("--json", action="store_true")
    command = commands.add_parser("check", help="objective quality report; exit 1 on errors")
    command.add_argument("render", type=Path)
    command.add_argument("--source", type=Path, default=None, help="compare against the original")
    command.add_argument("--start", type=float, default=0.0, help="seconds")
    command.add_argument("--duration", type=float, default=None, help="seconds (default: whole file)")
    command.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "measure":
            return measure(args)
        if args.command == "process":
            return process(args)
        if args.command == "restore":
            return restore(args)
        if args.command == "check":
            return check(args)
    except (ValueError, OSError, EOFError, wave.Error) as error:
        parser.exit(1, f"{error}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
