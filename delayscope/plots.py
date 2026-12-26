"""Reproducible, headless experiment figures and source data for selected cases."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

from .core import correlate_direct, correlate_fft, estimate_direct
from .signals import recording
from .study import (COUNT, ECHO_PATH, FIRST_SEED, GAINS, SNR_LEVELS,
                    Condition, make_trial)

INK, MUTED, GRID = "#131416", "#61656B", "#D9DCE0"
BLUE = "#48A8EA"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.labelpad": 8, "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "pdf.fonttype": 42,
})


def canvas(title, subtitle):
    fig = plt.figure(figsize=(11, 6))
    fig.text(.075, .88, title, weight="bold", size=25)
    fig.text(.075, .81, subtitle, size=13, color=MUTED)
    return fig


def save(fig, path, note):
    fig.text(.075, .036, note, color=MUTED, size=10)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def panels(fig):
    left = fig.add_axes([.085, .21, .386, .47])
    right = fig.add_axes([.572, .21, .386, .47])
    for ax in (left, right):
        ax.grid(axis="y")
    return left, right


def correlation(x, y, path):
    lags, direct = correlate_direct(x, y)
    _, fft = correlate_fft(x, y)
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    np.savetxt(path.with_suffix(".csv"), np.column_stack([lags, direct, fft]),
               delimiter=",", header="lag,direct,fft", comments="", fmt=["%d", "%.17g", "%.17g"])
    np.savetxt(path.with_name(path.stem + "_xy.csv"), np.column_stack([x, y]),
               delimiter=",", header="x,y", comments="", fmt="%.17g")
    return lags, direct / scale if scale else np.zeros_like(direct)


def lag_plot(ax, k, r, reference, result):
    ax.axhline(0, color=MUTED, lw=.8)
    ax.plot(k, r, color=INK, lw=1.7, zorder=3)
    ax.set(xlim=(-33, 33), xticks=range(-32, 33, 8), xlabel="Lag (samples)")
    ax.margins(y=.21)
    for lag, color, marker, label in [
            (reference, INK, "o", f"Reference  {reference:+d}"),
            (result.samples, BLUE, "D", f"Selected  {result.samples:+d}" if result.valid else "Invalid")]:
        if lag is not None and lag in k:
            ax.axvline(lag, ls=":", color=color, lw=1.1)
            ax.scatter(lag, r[k == lag], color=color, s=78 if marker == "o" else 35,
                       marker=marker, zorder=4, label=label)
    ax.set_title("Scaled correlation", loc="left", pad=15)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.285), ncol=2,
                  fontsize=9, handletextpad=.2, borderaxespad=0)


def example(folder, name, x, y, reference, title, subtitle):
    path = folder / (name + ".png")
    k, r = correlation(x, y, path)
    est = estimate_direct(x, y)
    fig = canvas(title, subtitle)
    wave, lag = panels(fig)
    lag_plot(lag, k, r, reference, est)
    wave.set_title("Two channels", loc="left", pad=15)
    wave.set(xlabel="Sample index", xlim=(0, 95), ylim=(-2.1, 2.1),
             yticks=[-1, 1], yticklabels=["y", "x"], xticks=[0, 16, 32, 48, 64, 80, 95])
    for series, offset, color in [(x, 1, INK), (y, -1, BLUE)]:
        peak = np.max(np.abs(series[:96])) or 1
        wave.plot(series[:96] / peak * .86 + offset, lw=1.4, color=color)
    wave.text(.5, -.25, "First 96 samples, scaled separately", transform=wave.transAxes,
              size=9, ha="center", color=MUTED)
    save(fig, path, "Correlation is divided by the product of the two full-frame norms. "
         "Both methods use the same 65 lags.")


def noise_plot(folder, rows):
    fig = canvas("Delay errors after signal loss",
                 f"{COUNT} paired trials per setting. The blackout removes the center of y after noise is added.")
    hits, err = panels(fig)
    idx = np.arange(len(SNR_LEVELS))
    for scene, label, color, offset, marker in [
        ("noise", "Full frame", INK, -.18, "o"),
        ("dropout", "90% blackout", BLUE, .18, "s"),
    ]:
        points = [r for r in rows if r["scene"] == scene]
        rate = [r["exact_rate"] * 100 for r in points]
        means = [r["mean_abs"] for r in points]
        hits.bar(idx + offset, rate, .34, color=color, label=label)
        err.plot(idx, means, color=color, marker=marker, lw=2, label=label,
                 mfc="white" if scene == "dropout" else color)
        for i, v in enumerate(means):
            if v > 0:
                err.annotate(f"{v:.2f}", (i, v), xytext=(6, 7), textcoords="offset points",
                             color=INK, weight="bold", fontsize=10)
    hits.set_ylim(0, 105)
    hits.yaxis.set_major_formatter(PercentFormatter(100))
    err.set_ylim(-.7, 21)
    for ax, title in [(hits, "Exact hits"), (err, "Mean absolute error (samples)")]:
        ax.set_title(title, loc="left", pad=15)
        ax.set_xticks(idx, [str(v) if v is not None else "Clean" for v in SNR_LEVELS])
        ax.set_xlabel("SNR before blackout (dB)")
    err.legend(loc="upper right", fontsize=10)
    save(fig, folder / "noise.png", "Both methods selected the same lags. "
         "Hits use all labeled trials. Mean error uses valid estimates.")


def echo_plot(folder, rows):
    x, y, d = make_trial(Condition("echo", gain=GAINS[-1]), FIRST_SEED)
    path = folder / "echo.png"
    k, r = correlation(x, y, path)
    fig = canvas("A stronger echo shifts the peak",
                 f"Direct path at +{d}, echo at +{ECHO_PATH} samples. The source is broadband and noise-free.")
    lag, hits = panels(fig)
    lag_plot(lag, k, r, d, estimate_direct(x, y))
    lag.set_title(f"Scaled correlation at gain {GAINS[-1]:g}", loc="left")
    points = [p for p in rows if p["scene"] == "echo"]
    exact = np.array([p["exact_rate"] for p in points]) * 100
    idx = np.arange(len(GAINS))
    hits.bar(idx, exact, .62, color=INK, label="Direct path")
    echo = [100 * p["echo_hits"] / p["total"] for p in points]
    hits.bar(idx, echo, .62, bottom=exact, color=BLUE, label="Echo")
    hits.set_xticks(idx, [str(g) for g in GAINS])
    hits.set_ylim(0, 103)
    hits.yaxis.set_major_formatter(PercentFormatter(100))
    hits.set_xlabel("Echo amplitude / direct amplitude")
    hits.set_title("Selected lag by gain", loc="left", pad=15)
    hits.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -.285),
                fontsize=9, borderaxespad=0)
    save(fig, path, f"The left plot uses seed {FIRST_SEED}. Each bar summarizes {COUNT} trials.")


def tone_plot(folder, trials):
    x, y, d = make_trial(Condition("tone"), FIRST_SEED)
    path = folder / "tone.png"
    k, r = correlation(x, y, path)
    fig = canvas("One tone, many plausible lags",
                 "At 48 kHz, a 4 kHz tone repeats every 12 samples. Several shifted copies can align equally well.")
    lag, hist = panels(fig)
    result = estimate_direct(x, y)
    lag_plot(lag, k, r, d, result)
    counts = Counter(row["samples"] - row["reference"] for row in trials
                     if row["scene"] == "tone" and row["snr_db"] == "clean")
    offsets = sorted(counts)
    bars = hist.bar(offsets, [counts[i] for i in offsets], width=7.2,
                    color=[INK if i == 0 else BLUE for i in offsets])
    hist.bar_label(bars, padding=4)
    hist.set(xticks=offsets, xlabel="Selected lag minus reference (samples)",
             ylim=(0, max(counts.values()) * 1.17))
    hist.set_title("Clean trials by signed error", loc="left", pad=15)
    save(fig, path, f"Seed {FIRST_SEED} has tied maxima at {', '.join(map(str, result.tied_lags))} samples. "
         "The tie rule favors the peak nearest zero.")


def timing_plot(folder, bench, info):
    fig = canvas("Correlation time depends on frame length",
                 f"{info['cpu']}    /    {info['system']} {info['arch']}    /    NumPy {info['numpy']}")
    ax = fig.add_axes([.10, .215, .85, .49])
    ax.grid(axis="y", which="major")
    lengths = [r["length"] for r in bench]
    for key, color, name in [("direct_us", INK, "Direct, 65 lags"),
                             ("fft_us", BLUE, "FFT, padded then cropped")]:
        ax.plot(lengths, [r[key] for r in bench], lw=2, marker="o", color=color, label=name)
    ax.set(xscale="log", yscale="log", xlabel="Frame length (samples, log scale)",
           ylabel="Median time (µs, log scale)")
    ax.set_xticks(lengths, [str(n) for n in lengths], fontsize=9)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.legend(loc="upper left")
    row = bench[0]
    save(fig, folder / "timing.png", f"{row['warmup']} warm-ups per method, then "
         f"{row['batches']} alternating batches of {row['calls_per_batch']} calls. "
         "Timings include validation and lag extraction.")


def render_figures(folder, trials, summaries, bench, info):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [r for r in summaries if r["method"] == "direct"]
    paired = [r for r in trials if r["method"] == "direct"]
    example(folder, "waveforms", *recording(7, 12), 12,
            "A positive lag means y arrives later",
            "Clean broadband signal, seed 7. A shift of +12 samples at 48 kHz corresponds to +0.25 ms.")
    noise_plot(folder, rows)
    miss = next(r for r in paired if r["scene"] == "noise" and r["abs_error"])
    case = make_trial(Condition("noise", miss["snr_db"]), miss["seed"])
    example(folder, "failure", *case,
            "Noise moved the strongest peak",
            f"First full-frame miss at {miss['snr_db']} dB, seed {miss['seed']}. "
            f"The estimate is off by {miss['abs_error']} samples despite a margin of {miss['margin']:.1%}.")
    echo_plot(folder, rows)
    tone_plot(folder, paired)
    timing_plot(folder, bench, info)
    return miss
