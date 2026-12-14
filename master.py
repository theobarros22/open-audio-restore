"""Mastering tools: loudness/true-peak meter (more tools in progress).

Examples:
  python master.py measure mix.wav
  python master.py measure mix.wav --target -14 --json
"""
import argparse
import json
import math
from pathlib import Path
import sys
import wave

from oar.ingest import conform_audio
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
    args = parser.parse_args(argv)
    try:
        if args.command == "measure":
            return measure(args)
    except (ValueError, OSError, EOFError, wave.Error) as error:
        parser.exit(1, f"{error}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
