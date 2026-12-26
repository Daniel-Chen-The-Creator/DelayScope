"""DelayScope CLI for one pair, a holdout replay, a gain sweep or a full run."""

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

from .artifacts import write_manifest
from .benchmark import BACKENDS, machine, run_benchmark
from .calibration import BACKGROUNDS, QUANTILE, calibrate
from .core import MAX_LAG, SAMPLE_RATE, TIE_RTOL
from .detection import POLICIES, Detector
from .evaluation import measure, run_evaluation
from .scenarios import (BACKGROUND_SEEDS, BLOCK_SEEDS, BY_NAME, FRAME_COUNTS, HOLDOUT, SCENARIOS,
                        SWEEP_GAINS)
from .signals import FRAME, block, independent_noise, recording, recording_block
from .study import CONDITIONS, SEEDS, run_study, write_csv


def configure_plots():
    # The app needs no window server and can run in a read-only home directory.
    cache = Path(".mplconfig").resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))


def compare(args, x, y, reference, label):
    frames = 1 if x.ndim == 1 else len(x)
    cal = calibrate(frames=frames, background=args.calibration)
    detectors = [Detector(cal, name, args.min_fraction) for name in BACKENDS]
    result = measure(detectors, x, y)
    print(label)
    print(f"Frames: {frames}  Observation: {frames * FRAME * 1000 / SAMPLE_RATE:.2f} ms")
    if reference is None:
        print("No reference path")
    else:
        print(f"Reference: {reference:+d} samples ({1000 * reference / SAMPLE_RATE:+.6f} ms)")
    print("Matching decisions from direct, FFT and vectorized direct correlation")
    if result.strongest.valid:
        print(f"Normalized peak {result.profile.peak:.5f}   {args.calibration.capitalize()}-noise cutoff {cal.cutoff:.5f}   "
              f"Guarded floor {result.floor:.5f}")
        print(f"Strongest peaks {result.strongest.tied_lags}   Margin {result.strongest.margin:.3%}")
    for p in POLICIES:
        est = result.by_name(p)
        if est.valid:
            print(f"{p:10} {est.samples:+3d} samples  {est.milliseconds:+.6f} ms")
        else:
            print(f"{p:10} no estimate ({est.status})")
    if args.out:
        configure_plots()
        from .plots import example
        args.out.mkdir(exist_ok=True, parents=True)
        picked = result.by_name(args.policy)
        outcome = f"{picked.samples:+d} samples" if picked.valid else picked.status.replace("_", " ")
        floor = {"guarded": result.floor, "gated": cal.cutoff}.get(args.policy)
        example(args.out, "demo", x, y, reference,
                f"{args.policy.capitalize()} decision   ·   {outcome}", label,
                selected=picked, floor=floor,
                floor_label="Noise cutoff" if args.policy == "gated" else "Guarded floor")
        metadata = dict(options={k: v for k, v in vars(args).items() if k != "out"},
                        reference=reference, sample_rate=SAMPLE_RATE, calibration=asdict(cal),
                        peak=result.profile.peak, floor=result.floor, strong_peaks=result.strong_peaks,
                        decisions={p: asdict(result.by_name(p)) for p in POLICIES})
        (args.out / "demo.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(args.out / "demo.png")


def demo(args):
    if args.null:
        x, y = block(lambda s, _: independent_noise(s, colored=args.null == "colored"),
                     args.seed, args.frames)
        compare(args, x, y, None, f"Independent {args.null} noise    /    Seed {args.seed}")
        return
    x, y = recording_block(args.seed, args.delay, frames=args.frames, drift=args.drift,
                           snr_db=args.snr, tone=args.tone, echo_gain=args.echo_gain,
                           echo_delay=args.echo_delay, dropout=args.dropout, colored=args.colored)
    final = args.delay + args.drift * (args.frames - 1)
    path = (f"Final reference {final:+d}" if args.drift else f"Reference {args.delay:+d}")
    parts = ["4 kHz tone" if args.tone else "Broadband", f"Seed {args.seed}",
             path, "Clean" if args.snr is None else f"{args.snr:g} dB"]
    if args.drift:
        parts.append(f"{args.drift:+d} per frame")
    if args.colored:
        parts.append("Colored noise")
    if args.echo_gain:
        last_echo = args.echo_delay + args.drift * (args.frames - 1)
        parts.append(f"Echo {args.echo_gain:g}× at {last_echo:+d}")
    if args.dropout:
        parts.append("90% blackout")
    if args.frames > 1:
        parts.append(f"{args.frames} frames")
    compare(args, x, y, final, "  /  ".join(parts))


def sweep(args):
    meter = Detector(calibrate())
    rows = []
    print("Gain     Strongest   Gated    Half    Guarded   Margin")
    for gain in SWEEP_GAINS:
        x, y = recording(args.seed, 6, echo_gain=gain, echo_delay=22, snr_db=args.snr)
        d = meter(x, y)
        k = MAX_LAG
        scores = d.profile.scores
        lags = {p: d.by_name(p).samples for p in POLICIES}
        rows.append(dict(seed=args.seed, snr_db=args.snr, gain=gain, **lags,
                         margin=d.strongest.margin, score_6=scores[k + 6] if scores is not None else None,
                         score_22=scores[k + 22] if scores is not None else None))
        margin = f"{d.strongest.margin:.3%}" if d.strongest.valid else "n/a"
        print(f"{gain:<8g}", " ".join(f"{str(lag):>8}" for lag in lags.values()), f"{margin:>10}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out / "sweep.csv", rows)
        print(args.out / "sweep.csv")


def run(out):
    print(f"Baseline: {len(CONDITIONS)} conditions x {len(SEEDS)} seeds x 2 methods", flush=True)
    trials, summaries = run_study(out)
    print(f"Follow-up: {len(SCENARIOS)} conditions x {len(HOLDOUT)} seeds x "
          f"{len(BACKENDS)} backends x {len(POLICIES)} policies", flush=True)
    policies, thresholds = run_evaluation(out)
    print("All matched. Benchmarking correlations...", flush=True)
    bench = run_benchmark(out)
    configure_plots()
    from .plots import render_figures, matplotlib
    from .report import render_report
    info = machine()
    info.update(matplotlib=matplotlib.__version__, sample_rate=SAMPLE_RATE, length=FRAME,
                max_lag=MAX_LAG, tie_rtol=TIE_RTOL, seeds=[min(SEEDS), max(SEEDS)],
                conditions=[c.fields() for c in CONDITIONS], pairs=len(trials) // 2,
                calibration={name: dict(seeds=[min(group), max(group)], quantile=QUANTILE,
                            cutoff_by_frames={str(n): calibrate(frames=n, background=name).cutoff
                                              for n in FRAME_COUNTS})
                             for name, group in BACKGROUNDS.items()},
                followup=dict(seeds=[min(HOLDOUT), max(HOLDOUT)], backends=list(BACKENDS),
                              block_seeds=[min(BLOCK_SEEDS), max(BLOCK_SEEDS)],
                              background_seeds=[min(BACKGROUND_SEEDS), max(BACKGROUND_SEEDS)],
                              calibration="white",
                              frame_pairs=sum(s.frames * len(s.seeds) for s in SCENARIOS),
                              scenarios=[s.fields() for s in SCENARIOS], policies=list(POLICIES),
                              pairs=sum(len(s.seeds) for s in SCENARIOS),
                              min_fraction=Detector(calibrate()).min_fraction))
    print("Rendering figures and one-page report...", flush=True)
    miss = render_figures(out / "figures", trials, summaries, bench, info, policies, thresholds)
    render_report(out / "pdf" / "DelayScope.pdf", policies)
    info["first_noise_miss"] = miss
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_manifest(out)
    print(f"Results in {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="DelayScope offline two-channel measurements")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("demo", help="compare decisions for a custom signal pair")
    replay = commands.add_parser("replay", help="recreate one follow-up case from the CSV")
    scan = commands.add_parser("sweep", help="vary echo amplitude for paths at +6 and +22")
    for cmd in (one, replay, scan):
        cmd.add_argument("--seed", type=int, default=None if cmd is replay else 7)
        cmd.add_argument("--out", type=Path, help="also save the example or sweep")
    for cmd in (one, replay):
        cmd.add_argument("--policy", choices=POLICIES, default="guarded",
                         help="selected decision in the optional figure")
        cmd.add_argument("--calibration", choices=BACKGROUNDS, default="white",
                         help="offline noise model for the gate and guarded rule")
        cmd.add_argument("--min-fraction", type=float, default=.25,
                         help="relative floor for the guarded rule (default 0.25)")
    for cmd in (one, scan):
        cmd.add_argument("--snr", type=float, help="per-channel SNR in dB (default clean)")
    one.add_argument("--frames", type=int, choices=FRAME_COUNTS, default=1)
    one.add_argument("--delay", type=int, default=12, help="signed shift of y in samples")
    one.add_argument("--drift", type=int, default=0,
                     help="move both delays by this many samples per frame, score the last frame")
    one.add_argument("--echo-gain", type=float, default=0)
    one.add_argument("--echo-delay", type=int, default=22)
    one.add_argument("--colored", action="store_true", help="smooth the added noise with an 8-point mean")
    one.add_argument("--tone", action="store_true", help="use a 4 kHz sinusoid")
    one.add_argument("--dropout", action="store_true", help="blank the center of y")
    one.add_argument("--null", choices=["white", "colored"], help="two unrelated channels")
    replay.add_argument("case", choices=BY_NAME, metavar="CASE", help="case ID from policies.csv")
    all_cases = commands.add_parser("run", help="simulate, benchmark and render")
    all_cases.add_argument("--out", type=Path, default=Path("scratch/replay"))
    pdf = commands.add_parser("report", help="redraw the one-page report from a policy table")
    pdf.add_argument("--data", type=Path, default=Path("output/policies.csv"))
    pdf.add_argument("--out", type=Path, default=Path("scratch/DelayScope.pdf"))
    args = parser.parse_args(argv)
    if args.command == "report":
        configure_plots()
        from .report import load_report_data, render_report

        if args.out.suffix.lower() != ".pdf":
            parser.error("report output must be a PDF file")
        try:
            render_report(args.out, load_report_data(args.data))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        print(args.out)
        return
    if args.command == "run":
        run(args.out)
        return
    if args.command == "replay" and args.seed is None:
        args.seed = BY_NAME[args.case].seeds.start
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if hasattr(args, "min_fraction") and not 0 < args.min_fraction <= 1:
        parser.error("min-fraction must be in (0, 1]")
    if getattr(args, "snr", None) is not None and not -300 <= args.snr <= 300:
        parser.error("SNR must be finite and within +/-300 dB")
    if args.command == "sweep":
        sweep(args)
    elif args.command == "replay":
        case = BY_NAME[args.case]
        if args.seed not in case.seeds:
            parser.error(f"{case.name} seeds run from {min(case.seeds)} through {max(case.seeds)}")
        d, _ = case.paths(args.seed)
        compare(args, *case.pair(args.seed), d, f"{case.name}    /    Seed {args.seed}")
    else:
        if not math.isfinite(args.echo_gain):
            parser.error("echo gain must be finite")
        if args.colored and args.snr is None:
            parser.error("--colored requires --snr for a signal, or use --null colored for noise alone")
        if args.drift and args.frames == 1:
            parser.error("--drift needs more than one frame")
        if args.null and (args.drift or args.tone or args.dropout or args.snr is not None or args.echo_gain
                          or args.delay != 12 or args.echo_delay != 22):
            parser.error("independent noise has no source, delay, echo or dropout")
        demo(args)


if __name__ == "__main__":
    main()
