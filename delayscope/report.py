"""Single-page, black-on-white study with two matched vector plots."""

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .core import correlate_direct, estimate_direct
from .study import COUNT, FIRST_SEED, Condition, make_trial

BLACK, GRAY, HAIRLINE = "#131416", "#61656B", "#D9DCE0"
BLUE, PALE = "#48A8EA", "#E1F3FF"
W, H, LEFT, RIGHT = 612, 792, 52, 560


def _curve(gain):
    x, y, reference = make_trial(Condition("echo", gain=gain), FIRST_SEED)
    k, r = correlate_direct(x, y)
    return k, r / (np.linalg.norm(x) * np.linalg.norm(y)), reference, estimate_direct(x, y)


def _panel(fig, left, gain):
    ax = fig.add_axes([(left + 22) / W, 1 - 490 / H, 207 / W, 116 / H])
    _, baseline, _, _ = _curve(0.0)
    k, curve, ref, result = _curve(gain)
    ax.axvspan(ref - 1, ref + 1, color=PALE, linewidth=0, zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=HAIRLINE, linewidth=.5)
    ax.plot(k, baseline, color=BLUE, dashes=(2.3, 1.6), lw=1.3, zorder=2)
    ax.plot(k, curve, color=BLACK, lw=1.35, zorder=3)
    peak = curve[k == result.samples][0]
    ax.scatter(result.samples, peak, s=18, color=BLACK, zorder=4)
    ax.annotate(f"{result.samples:+d}", (result.samples, peak), xytext=(7, 2),
                textcoords="offset points", weight="bold", size=9, color=BLACK)
    ax.set(xlim=(0, 30), ylim=(-.08, 1.04), xticks=range(0, 31, 6))
    ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.tick_params(length=0, labelsize=8.5, pad=4, colors=GRAY)
    for spine in ax.spines.values():
        spine.set_visible(False)


@mpl.rc_context({"font.family": "sans-serif",
                 "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                 "pdf.fonttype": 42, "pdf.use14corefonts": False, "axes.unicode_minus": False})
def render_report(path, summaries, miss):
    """Embed a Helvetica-compatible sans serif when available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {(r["scene"], r["snr_db"], r["echo_gain"]): r for r in summaries
            if r["method"] == "direct"}
    full, gap = rows["noise", -10, ""], rows["dropout", -10, ""]
    weak, strong = rows["echo", "clean", .5], rows["echo", "clean", 1.5]
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)

    def text(x, y, s, size=10.8, color=BLACK, bold=False, right=False):
        # Protect the right margin when only a wider fallback font is installed.
        weight = "bold" if bold else "normal"
        if x == LEFT and not right:
            prop = mpl.font_manager.FontProperties(size=size, weight=weight)
            pixels = fig.canvas.get_renderer().get_text_width_height_descent(s, prop, False)[0]
            size *= min(1, (RIGHT - LEFT) * fig.dpi / 72 / max(1, pixels))
        fig.text(x / W, 1 - y / H, s, fontsize=size, va="baseline", color=color,
                 weight=weight, ha="right" if right else "left")

    def line(x, stop, y, color=HAIRLINE, lw=.65, **kwargs):
        fig.add_artist(Line2D([x / W, stop / W], [1 - y / H] * 2,
                             color=color, lw=lw, transform=fig.transFigure, **kwargs))

    def paragraph(start, lines, size=10.8, spacing=16, color="#292B2E"):
        for i, sentence in enumerate(lines):
            text(LEFT, start + i * spacing, sentence, size, color)

    text(LEFT, 40, "DelayScope", 9.5, bold=True)
    text(RIGHT, 40, "Two-channel simulation", 9.5, GRAY, right=True)
    line(LEFT, RIGHT, 53)
    text(LEFT, 108, "Delay estimation under", 35, bold=True)
    text(LEFT, 149, "noise and echoes", 35, bold=True)
    text(LEFT, 180, "The strongest peak can come from a later arrival.", 15, GRAY)
    paragraph(219, [
        "Can cross-correlation locate the first arrival? We tested direct and FFT methods on the same",
        f"synthetic signals at 48 kHz, with 2,048 samples per frame and {COUNT} trials per condition. Both",
        "methods searched lags from -32 to +32 samples and chose the same peaks throughout.",
    ])

    text(LEFT, 299, "One signal, two echo levels", 15.5, bold=True)
    line(LEFT, LEFT + 22, 325, BLACK, 1.4)
    text(81, 328, "With echo", 9.5)
    line(159, 181, 325, BLUE, 1.4, dashes=(2.3, 1.6))
    text(188, 328, "Direct path alone", 9.5)
    fig.add_artist(Rectangle((297 / W, 1 - 330 / H), 21 / W, 11 / H,
                             transform=fig.transFigure, fc=PALE, ec="none"))
    text(325, 328, "First arrival ±1 sample", 9.5)
    text(RIGHT, 328, "Lag (samples)", 9.5, GRAY, right=True)

    for x, gain in [(LEFT, .5), (319, 1.5)]:
        text(x, 361, f"Echo gain {gain:.1f}", 11.5, bold=True)
        _panel(fig, x, gain)
    paragraph(530, [
        "The first signal arrives at +6 samples and its echo at +22. At half amplitude, the echo lost to the first",
        f"arrival in {weak['exact']} of {COUNT} trials. At 1.5 times the original amplitude, the echo won {strong['echo_hits']} of {COUNT} trials,",
        f"shifting the estimate by {strong['median_abs']:.0f} samples ({strong['median_abs'] / 48:.3f} ms). Both plots show normalized correlation.",
    ], 10, 14.5, GRAY)

    text(LEFT, 609, "What noise changes", 15.5, bold=True)
    paragraph(632, [
        f"At -10 dB, the estimate was exact in {full['exact']} of {COUNT} trials. In one miss, the peak moved from",
        f"{miss['reference']:+d} to {miss['samples']:+d} samples. Removing the middle 90% of the second channel after adding noise",
        f"reduced the number of exact estimates to {gap['exact']} of {COUNT}.",
    ])
    text(LEFT, 700, "What to test next", 15.5, bold=True)
    paragraph(723, [
        "These results apply to simulated signals. To find when the echo overtakes the first arrival,",
        "keep both delays fixed and vary the echo gain from 0.95 to 1.05. Record the first gain",
        "at which the peak moves to +22 samples.",
    ])
    fig.savefig(path, metadata={"Title": "DelayScope | Delay estimation under noise and echoes",
                                "Creator": "DelayScope", "CreationDate": None})
    plt.close(fig)
