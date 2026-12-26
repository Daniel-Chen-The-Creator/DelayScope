"""Command-line entry points for single pairs and the complete study."""

import argparse
import json
import math
import os
from pathlib import Path

from .core import MAX_LAG, SAMPLE_RATE, TIE_RTOL
from .signals import FRAME, recording
from .study import CONDITIONS, METHODS, SEEDS, run_study


def configure_plots():
    # Keep the CLI usable in a read-only home directory and without a window server.
    cache = Path(".mplconfig").resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))


def demo(args):
    x, y = recording(args.seed, args.delay, snr_db=args.snr, tone=args.tone,
                     echo_gain=args.echo_gain, echo_delay=args.echo_delay,
                     dropout=args.dropout)
    print(f"Reference: {args.delay:+d} samples ({1000 * args.delay / SAMPLE_RATE:+.6f} ms)")
    for method, fn in METHODS.items():
        result = fn(x, y)
        if result.valid:
            print(f"{method:6}  {result.samples:+d} samples  {result.milliseconds:+.6f} ms  "
                  f"margin={result.margin:.3%}  peak lags={result.tied_lags}")
        else:
            print(f"{method:6}  invalid ({result.status})")
    if args.out:
        configure_plots()
        from .plots import example
        args.out.mkdir(exist_ok=True, parents=True)
        label = "Clean" if args.snr is None else f"SNR {args.snr:g} dB"
        kind = "4 kHz tone" if args.tone else "Broadband"
        example(args.out, "demo", x, y, args.delay,
                f"{kind} at a reference lag of {args.delay:+d} samples",
                f"Seed {args.seed}    /    {label}    /    Echo gain {args.echo_gain:g} "
                f"at {args.echo_delay:+d}    /    Blackout {'on' if args.dropout else 'off'}")
        print(args.out / "demo.png")


def run(out):
    from .benchmark import machine, run_benchmark
    print(f"Running {len(CONDITIONS)} conditions x {len(SEEDS)} seeds x 2 methods", flush=True)
    trials, summaries = run_study(out)
    print(f"Matched decisions for {len(trials) // 2} pairs. Measuring correlation time...", flush=True)
    bench = run_benchmark(out)
    configure_plots()
    from .plots import render_figures, matplotlib
    from .report import render_report
    info = machine()
    info.update(matplotlib=matplotlib.__version__, sample_rate=SAMPLE_RATE, length=FRAME,
                max_lag=MAX_LAG, tie_rtol=TIE_RTOL, seeds=[min(SEEDS), max(SEEDS)],
                conditions=[c.fields() for c in CONDITIONS], pairs=len(trials) // 2)
    miss = render_figures(out / "figures", trials, summaries, bench, info)
    render_report(out / "pdf" / "DelayScope.pdf", summaries, miss)
    info["first_noise_miss"] = miss
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Results in {out}")


def main():
    parser = argparse.ArgumentParser(description="DelayScope offline two-channel measurements")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("demo", help="inspect one synthetic signal pair")
    one.add_argument("--seed", type=int, default=7)
    one.add_argument("--delay", type=int, default=12, help="signed shift of y in samples")
    one.add_argument("--snr", type=float, help="per-channel SNR in dB (default clean)")
    one.add_argument("--echo-gain", type=float, default=0)
    one.add_argument("--echo-delay", type=int, default=22)
    one.add_argument("--tone", action="store_true", help="use a 4 kHz sinusoid")
    one.add_argument("--dropout", action="store_true", help="blank the center of y")
    one.add_argument("--out", type=Path, help="also save a plot and raw CSV files")
    all_cases = commands.add_parser("run", help="simulate, benchmark and render")
    all_cases.add_argument("--out", type=Path, default=Path("scratch/replay"))
    args = parser.parse_args()
    if args.command == "demo":
        if args.seed < 0 or not math.isfinite(args.echo_gain):
            parser.error("use a nonnegative seed and finite echo gain")
        if args.snr is not None and not -300 <= args.snr <= 300:
            parser.error("demo SNR must be finite and within +/-300 dB")
        demo(args)
    else:
        run(args.out)


if __name__ == "__main__":
    main()
