"""Reproducible, headless experiment figures and source data for selected cases."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

from .core import MAX_LAG, SAMPLE_RATE, correlate_direct, correlate_fast, correlate_fft, estimate_direct
from .calibration import QUANTILE
from .evaluation import matched_counts
from .signals import FRAME, recording
from .scenarios import FRAME_COUNTS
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
    label = fig.text(.075, .81, subtitle, size=13, color=MUTED)
    # Long custom demo options and wider fallback fonts must fit the page.
    extent = label.get_window_extent(fig.canvas.get_renderer())
    if extent.width > .88 * fig.bbox.width:
        label.set_fontsize(13 * .88 * fig.bbox.width / extent.width)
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
    # Single frames retain raw sums. For blocks save the averaged normalized
    # curves, plus every source frame in chronological order.
    block = np.ndim(x) == 2
    series = []
    for corr in (correlate_direct, correlate_fft, correlate_fast):
        if block:
            curves = []
            for a, b in zip(x, y, strict=True):
                lags, sums = corr(a, b)
                scale = np.linalg.norm(a) * np.linalg.norm(b)
                curves.append(sums / scale if scale else sums)
            series.append(np.mean(curves, axis=0))
        else:
            lags, sums = corr(x, y)
            series.append(sums)
    names = ("direct", "fft", "fast")
    header = ",".join("normalized_" + n if block else n for n in names)
    np.savetxt(path.with_suffix(".csv"), np.column_stack([lags] + series),
               delimiter=",", header="lag," + header, comments="", fmt=["%d"] + ["%.17g"] * 3)
    np.savetxt(path.with_name(path.stem + "_xy.csv"), np.column_stack([x.ravel(), y.ravel()]),
               delimiter=",", header="x,y", comments="", fmt="%.17g")
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return lags, series[0] if block or not scale else series[0] / scale


def lag_plot(ax, k, r, reference, result, floor=None, floor_label="Guarded floor"):
    ax.axhline(0, color=MUTED, lw=.8)
    ax.plot(k, r, color=INK, lw=1.7, zorder=3)
    ax.set(xlim=(-33, 33), xticks=range(-32, 33, 8), xlabel="Lag (samples)")
    ax.margins(y=.21)
    for lag, color, marker, label in [
            (reference, INK, "o", f"Reference  {reference:+d}" if reference is not None else ""),
            (result.samples, BLUE, "D", f"Selected  {result.samples:+d}" if result.valid else "Invalid")]:
        if lag is not None and lag in k:
            ax.axvline(lag, ls=":", color=color, lw=1.1)
            ax.scatter(lag, r[k == lag], color=color, s=78 if marker == "o" else 35,
                       marker=marker, zorder=4, label=label)
    if floor is not None and floor <= 1:
        ax.axhline(floor, lw=1.15, ls="--", color=BLUE, label=floor_label)
    ax.set_title("Scaled correlation", loc="left", pad=15)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.285), ncol=3, columnspacing=.85,
                  fontsize=9, handletextpad=.2, borderaxespad=0)


def example(folder, name, x, y, reference, title, subtitle, *,
            selected=None, floor=None, floor_label="Guarded floor"):
    path = folder / (name + ".png")
    k, r = correlation(x, y, path)
    est = selected if selected is not None else estimate_direct(x, y)
    fig = canvas(title, subtitle)
    wave, lag = panels(fig)
    lag_plot(lag, k, r, reference, est, floor, floor_label)
    wave.set_title("Two channels", loc="left", pad=15)
    wave.set(xlabel="Sample index", xlim=(0, 95), ylim=(-2.1, 2.1),
             yticks=[-1, 1], yticklabels=["y", "x"], xticks=[0, 16, 32, 48, 64, 80, 95])
    for series, offset, color in [(x.ravel(), 1, INK), (y.ravel(), -1, BLUE)]:
        peak = np.max(np.abs(series[:96])) or 1
        wave.plot(series[:96] / peak * .86 + offset, lw=1.4, color=color)
    wave.text(.5, -.25, "First 96 samples, scaled separately", transform=wave.transAxes,
              size=9, ha="center", color=MUTED)
    note = (f"Mean of {len(x)} normalized correlation curves. The two channels show the start of frame 1."
            if x.ndim == 2 else "Correlation is divided by the product of the two full-frame norms.")
    save(fig, path, note)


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


# Keep color, marker and line patterns consistent, including in grayscale.
STYLE = {
    "strongest": ("Strongest", INK, "o", "-"),
    "gated": ("Gated", MUTED, "s", ":"),
    "half": ("Half height", MUTED, "^", "-."),
    "guarded": ("Guarded", BLUE, "D", "--"),
}


def _line(ax, x, y, style):
    label, color, marker, ls = style
    ax.plot(x, y, lw=2, marker=marker, ls=ls, ms=5.5, color=color, label=label,
            mfc=color if color != MUTED else "white")


def _legend(ax, entries):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.30), ncol=entries,
              columnspacing=1.3, fontsize=10, handlelength=2.5, handletextpad=.5, borderaxespad=0)


def _percent(ax):
    ax.set(ylim=(-3, 104), yticks=[0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100))


def timing_plot(folder, bench, info):
    fig = canvas("The faster method depends on the search",
                 f"{info['cpu']}    /    {info['system']} {info['arch']}    /    NumPy {info['numpy']}")
    lengths, widths = panels(fig)
    backends = [("direct", ("Direct loop", INK, "o", "-")),
                ("fft", ("FFT", MUTED, "s", ":")),
                ("fast", ("Vectorized direct", BLUE, "D", "--"))]
    for ax, key, lock, constant, title, xlabel in [
            (lengths, "length", "max_lag", MAX_LAG, f"Fixed window, ±{MAX_LAG} samples", "Samples per frame"),
            (widths, "lag_count", "length", FRAME, f"Fixed frame, {FRAME:,} samples", "Lags searched")]:
        points = sorted((r for r in bench if r[lock] == constant), key=lambda r: r[key])
        x = [r[key] for r in points]
        for name, style in backends:
            _line(ax, x, [r[name + "_us"] for r in points], style)
            ax.fill_between(x, [r[name + "_q25_us"] for r in points],
                            [r[name + "_q75_us"] for r in points], color=style[1], alpha=.10, lw=0)
        ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel="Median time (µs)")
        ticks = x if ax is widths else [v for v in x if v not in (1024, 3000, 16384)]
        ax.set_xticks(ticks, [str(n) for n in ticks], fontsize=10)
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_title(title, loc="left", pad=15)
    _legend(widths, 3)
    row = bench[0]
    save(fig, folder / "timing.png", f"Log scales. Shading shows the middle 50% of "
         f"{row['batches']} batches of {row['calls_per_batch']} calls after {row['warmup']} warm-ups. "
         "Timings include input checks and lag extraction.")


def selection_plot(folder, rows):
    fig = canvas("How noise changes the error distribution",
                 f"Single broadband path. Each point includes {COUNT} trials across delays from −32 to +32 samples.")
    hits, tail = panels(fig)
    for policy in ("strongest", "half", "guarded"):
        points = [r for r in rows if r["scene"] == "noise" and r["policy"] == policy
                  and r["snr_db"] != "clean" and r["snr_db"] <= -5]
        x = [r["snr_db"] for r in points]
        _line(hits, x, [100 * r["exact_rate"] for r in points], STYLE[policy])
        if policy == "strongest":
            for key, style in [("max_abs", ("Maximum", INK, "o", "-")),
                               ("p99_abs", ("P99", MUTED, "s", ":")),
                               ("p95_abs", ("P95", BLUE, "D", "--"))]:
                _line(tail, x, [r[key] for r in points], style)
    _percent(hits)
    for ax, title in [(hits, "Exact hits in all trials"), (tail, "Strongest peak error (samples)")]:
        ax.set(xticks=[-16, -14, -12, -10, -8, -6, -5], xlabel="Signal-to-noise ratio (dB)")
        ax.set_title(title, loc="left", pad=15)
        _legend(ax, 3)
    tail.set(ylim=(-2, 67), yticks=[0, 16, 32, 48, 64])
    save(fig, folder / "selection.png", "A rejected trial counts as a miss. The right panel shows absolute errors for returned lags. "
         "Large individual errors can persist after P95 falls.")


def rejection_plot(folder, thresholds):
    fig = canvas("A noise threshold depends on its background",
                 f"Each gate uses the {QUANTILE * 100:.0f}th percentile of noise peaks. Both gates see the same {COUNT} test pairs per setting.")
    null, signal = panels(fig)
    index = {(r["case"], r["background"]): r for r in thresholds if r["quantile"] == QUANTILE}
    for ax, cases, labels, field, title, xlabel in [
            (null, ["background_unrelated", "background_colored"], ["White", "Colored"],
             "accepted", "False accepts without a signal", "Test noise"),
            (signal, [f"background_signal_{v}dB" for v in (-10, -5, 0)], ["−10", "−5", "0"],
             "exact", "Exact hits with a shared signal", "Signal-to-noise ratio in colored noise (dB)")]:
        x = np.arange(len(cases))
        for bg, color, offset in [("white", INK, -.19), ("colored", BLUE, .19)]:
            counts = [index[case, bg][field] for case in cases]
            bars = ax.bar(x + offset, counts, width=.35, color=color, label=f"{bg.capitalize()} calibration")
            ax.bar_label(bars, padding=4, fontsize=10, weight="bold")
        ax.set_title(title, loc="left", pad=15)
        ax.set(ylim=(0, 1.13 * COUNT), yticks=[0, 130, 260, 390, COUNT], xlabel=xlabel)
        ax.set_xticks(x, labels)
    _legend(signal, 2)
    save(fig, folder / "rejection.png", "Only the strongest peak is tested here. An eight-sample moving average colors the noise. "
         "Each threshold uses a separate noise-only calibration set.")


def transition_plot(folder, rows):
    fig = canvas("When the echo becomes the largest peak",
                 f"Two paths separated by 16 samples. Each gain is tested on the same {COUNT} sources within a panel.")
    clean, noisy = panels(fig)
    points = [r for r in rows if r["scene"] == "sweep" and r["policy"] == "strongest"
              and .98 <= r["echo_gain"] <= 1.02]
    x = [r["echo_gain"] for r in points]
    y = [100 * r["echo_hits"] / r["total"] for r in points]
    clean.axvline(1, color=MUTED, lw=1, ls=":")
    _line(clean, x, y, STYLE["strongest"])
    clean.fill_between(x, y, color=BLUE, alpha=.13, lw=0)
    clean.set_xticks([.98, .99, 1., 1.01, 1.02])
    clean.set_title("Echo selected at +22, clean signal", loc="left", pad=15)
    for policy in ("strongest", "half", "guarded"):
        points = [r for r in rows if r["scene"] == "echo" and r["snr_db"] == -5
                  and r["policy"] == policy]
        _line(noisy, [r["echo_gain"] for r in points], [100 * r["exact_rate"] for r in points], STYLE[policy])
    noisy.set_title("First arrival found at −5 dB", loc="left", pad=15)
    noisy.set_xticks([0, .5, 1, 1.5, 2, 2.5])
    for ax in [clean, noisy]:
        _percent(ax)
        ax.set_xlabel("Echo amplitude / direct amplitude")
    _legend(noisy, 3)
    save(fig, folder / "transition.png", "Left, a close view of the gain sweep with fixed paths at +6 and +22. "
         "Right, the first delay varies from 0 to +16. Rejections count as misses.")


def averaging_plot(folder, rows):
    fig = canvas("Averaging can reinforce the wrong peak",
                 f"At −10 dB, each rule sees the same {COUNT} trials. Delays stay fixed while noise changes from frame to frame.")
    baseline, echo = panels(fig)
    for ax, gain, title in [(baseline, 0, "No echo"), (echo, 1.5, "Echo at 1.5× amplitude")]:
        for policy in ("strongest", "guarded"):
            points = matched_counts(rows, gain, policy)
            _line(ax, FRAME_COUNTS, [r["exact"] for r in points], STYLE[policy])
            ax.fill_between(FRAME_COUNTS, [COUNT * r["exact_lo"] for r in points],
                            [COUNT * r["exact_hi"] for r in points], lw=0,
                            color=STYLE[policy][1], alpha=.16)
        ax.set(xlim=(.6, 8.4), ylim=(-15, COUNT + 20), yticks=[0, 130, 260, 390, COUNT],
               xticks=FRAME_COUNTS, xlabel="Frames averaged", ylabel="Exact hits")
        ax.set_title(title, loc="left", pad=15)
    _legend(echo, 2)
    times = [n * FRAME * 1000 / SAMPLE_RATE for n in FRAME_COUNTS]
    save(fig, folder / "averaging.png", f"Observation times are {times[0]:.1f}, {times[1]:.1f} and {times[2]:.1f} ms. "
         "Shading shows pointwise 95% Wilson intervals. Rejected trials count as misses.")


def render_figures(folder, trials, summaries, bench, info, policies, thresholds):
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
    selection_plot(folder, policies)
    rejection_plot(folder, thresholds)
    transition_plot(folder, policies)
    averaging_plot(folder, policies)
    return miss
