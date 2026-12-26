"""Render a one-page English brief with two matched vector plots."""

import csv
import math

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .core import MAX_LAG, SAMPLE_RATE
from .evaluation import matched_counts, wilson
from .scenarios import FRAME_COUNTS, SCENARIOS
from .signals import FRAME
from .study import COUNT

BLACK, GRAY, HAIRLINE = "#131416", "#61656B", "#D9DCE0"
BLUE, PALE = "#48A8EA", "#E1F3FF"
W, H, LEFT, RIGHT = 612, 792, 52, 560


def load_report_data(path):
    """Select the two matched comparisons by stable case IDs in policies.csv."""
    cases = {c.name: c for c in SCENARIOS if c.scene == "block_echo"}
    expected = {(name, rule) for name in cases for rule in ("strongest", "guarded")}
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = row["case"], row["policy"]
            if key[0] not in cases or key[1] not in ("strongest", "guarded"):
                continue
            if key not in expected:
                raise ValueError(f"Duplicate comparison {key}")
            expected.remove(key)
            values = {k: int(row[k]) for k in ("exact", "accepted", "total")}
            if not 0 <= values["exact"] <= values["accepted"] <= values["total"] == COUNT:
                raise ValueError(f"Invalid counts for {key}")
            case = cases[key[0]]
            for field, value in case.fields().items():
                if row[field] != str(value):
                    raise ValueError(f"Inconsistent {field} for {key}")
            echo_hits = int(row["echo_hits"]) if row["echo_hits"] else None
            if bool(case.gain) != (echo_hits is not None) or (
                    echo_hits is not None and not 0 <= echo_hits <= values["accepted"] - values["exact"]):
                raise ValueError(f"Inconsistent echo count for {key}")
            bounds = float(row["exact_lo"]), float(row["exact_hi"])
            expected_bounds = wilson(values["exact"], values["total"])
            if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(bounds, expected_bounds, strict=True)):
                raise ValueError(f"Inconsistent interval for {key}")
            rows.append(dict(**case.fields(), policy=key[1], **values,
                             echo_hits=echo_hits, exact_lo=bounds[0], exact_hi=bounds[1]))
    if expected:
        raise ValueError(f"Missing {len(expected)} comparisons in {path}")
    return rows


def _panel(fig, left, strongest, guarded):
    ax = fig.add_axes([(left + 24) / W, 1 - 498 / H, 206 / W, 126 / H])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=HAIRLINE, linewidth=.5)
    for rows, color, style, fill in [(strongest, BLACK, "-", "#EAEAEA"),
                                      (guarded, BLUE, (0, (2.5, 1.6)), PALE)]:
        values = [r["exact"] for r in rows]
        ax.fill_between(FRAME_COUNTS, [COUNT * r["exact_lo"] for r in rows],
                        [COUNT * r["exact_hi"] for r in rows], color=fill, lw=0)
        ax.plot(FRAME_COUNTS, values, color=color, ls=style, lw=1.45, marker="o", ms=4)
        # The two curves nearly coincide at the top of the control panel.
        # Separate near-coincident labels and keep small counts above the x ticks.
        for i, (k, count) in enumerate(zip(FRAME_COUNTS, values, strict=True)):
            if strongest[0]["echo_gain"] == 0 or i == 0:
                offset = 7 if color == BLACK else -12
            else:
                offset = 7
            ax.annotate(str(count), (k, count), xytext=(0, offset), textcoords="offset points",
                        weight="bold", size=8.25, color=BLACK, ha="center")
    ax.set(xlim=(.43, 8.53), ylim=(-58, COUNT + 42), xticks=FRAME_COUNTS,
           yticks=[0, 130, 260, 390, COUNT])
    ax.tick_params(length=0, labelsize=8.5, pad=4, colors=GRAY)
    for spine in ax.spines.values():
        spine.set_visible(False)


@mpl.rc_context({"font.family": "sans-serif",
                 "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                 "pdf.fonttype": 42, "pdf.use14corefonts": False, "axes.unicode_minus": False})
def render_report(path, policies):
    """Read all counts from the study, including misses and declined estimates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    strong = matched_counts(policies, 1.5, "strongest")
    guarded = matched_counts(policies, 1.5, "guarded")
    one, last = guarded[0], guarded[-1]
    time = FRAME * 1000 / SAMPLE_RATE
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)

    def width(s, size, bold=False):
        prop = mpl.font_manager.FontProperties(size=size, weight="bold" if bold else "normal")
        return fig.canvas.get_renderer().get_text_width_height_descent(s, prop, False)[0] * 72 / fig.dpi

    def text(x, y, s, size=10.8, color=BLACK, bold=False, right=False):
        if x == LEFT and not right:
            size *= min(1, (RIGHT - LEFT) / max(1, width(s, size, bold)))
        fig.text(x / W, 1 - y / H, s, fontsize=size, va="baseline", color=color,
                 weight="bold" if bold else "normal", ha="right" if right else "left")

    def line(x, stop, y, color=HAIRLINE, lw=.65, **kwargs):
        fig.add_artist(Line2D([x / W, stop / W], [1 - y / H] * 2,
                             color=color, lw=lw, transform=fig.transFigure, **kwargs))

    def paragraph(start, body, *, size=10.8, spacing=16, color="#292B2E", limit=3):
        # Wrap at word boundaries. A wider fallback font gets a uniform size reduction.
        while size >= 9:
            lines = [""]
            for word in body.split():
                test = (lines[-1] + " " + word).strip()
                if width(test, size) <= RIGHT - LEFT - 3:
                    lines[-1] = test
                else:
                    lines.append(word)
            if len(lines) <= limit:
                break
            size -= .15
        if len(lines) > limit:
            raise ValueError("Report paragraph exceeds the available height")
        for i, sentence in enumerate(lines):
            text(LEFT, start + i * spacing, sentence, size, color)

    text(LEFT, 40, "DelayScope", 9.5, bold=True)
    text(RIGHT, 40, "Two-channel simulation", 9.5, GRAY, right=True)
    line(LEFT, RIGHT, 53)
    text(LEFT, 108, "When the echo is stronger", 35, bold=True)
    text(LEFT, 149, "than the first arrival", 35, bold=True)
    text(LEFT, 180, "Averaging can sharpen the wrong peak.", 15, GRAY)
    paragraph(216,
              f"Can more frames recover the first arrival? At a signal-to-noise ratio of {one['snr_db']} dB, we averaged "
              f"cross-correlations from {FRAME:,}-sample frames at {SAMPLE_RATE // 1000} kHz. One rule picks the strongest peak within "
              f"±{MAX_LAG} samples. The guarded rule takes the earliest peak above a noise floor and skips ambiguous trials.",
              limit=4)

    text(LEFT, 300, f"Exact hits in {COUNT} trials", 15.5, bold=True)
    line(LEFT, LEFT + 22, 325, BLACK, 1.45)
    text(81, 328, "Strongest peak", 9.5)
    line(174, 196, 325, BLUE, 1.45, dashes=(2.5, 1.6))
    text(203, 328, "Guarded first peak", 9.5)
    text(RIGHT, 328, "Frames averaged", 9.5, GRAY, right=True)
    for x, gain, label in [(LEFT, 0, "No echo"), (319, 1.5, "Echo at 1.5× amplitude")]:
        text(x, 360, label, 11.5, bold=True)
        _panel(fig, x, matched_counts(policies, gain, "strongest"), matched_counts(policies, gain, "guarded"))
    paragraph(536,
              f"The echo followed {one['gap']} samples later. With eight frames, the echo was strongest in "
              f"{strong[-1]['echo_hits']} trials. The guarded rule found {last['exact']} first arrivals. "
              "Rejections count as misses. Bands show 95% Wilson intervals.",
              size=10, spacing=14.5, color=GRAY)

    text(LEFT, 610, "The cost of waiting", 15.5, bold=True)
    paragraph(633,
              f"With an echo and one frame ({time:.1f} ms), the guarded rule returned {one['accepted']} estimates. "
              f"Only {one['exact']} were correct. With eight frames ({time * last['frames']:.1f} ms), "
              f"it returned {last['accepted']} estimates with {last['accepted'] - last['exact']} errors.")
    text(LEFT, 703, "What to test next", 15.5, bold=True)
    paragraph(726,
              "These synthetic signals keep the delay fixed. Try moving both paths by one sample per frame. "
              "How often does the averaged peak still identify the first arrival in the final frame?")
    fig.savefig(path, metadata={"Title": "DelayScope | When the echo is stronger than the first arrival",
                                "Creator": "DelayScope", "CreationDate": None})
    plt.close(fig)
