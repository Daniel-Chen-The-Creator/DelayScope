# DelayScope

Two-channel delay estimation in Python. Compare three ways to compute linear cross-correlation and four ways to decide which peak, if any, represents the first arrival.

[One-page report](output/pdf/DelayScope.pdf) · [中文快速上手](QUICKSTART.zh-CN.md) · [Methods and data](docs/methods.md) · [Results](output/policies.csv) · [Verification log](output/run.log)

**More frames can make the wrong peak clearer.** In synthetic broadband signals at −10 dB, an echo arrived 16 samples after the direct path at 1.5 times its amplitude. Averaging eight frames made the echo the largest peak in 516 of 520 trials. A rule that looks for an earlier, sufficiently strong peak found the first arrival in 514. The trade-off was 341.3 ms of signal and an assumption that both delays stayed fixed.

![Exact first-arrival counts for two peak rules using 1, 4 and 8 frames with and without a stronger echo](output/figures/averaging.png)

## Try it

Use Python 3.10+ and a macOS or Linux shell from this directory. After installing NumPy and Matplotlib, all experiments run offline, without hardware, a display or a GPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m delayscope demo --delay 6 --echo-delay 22 --echo-gain 1.5 --out scratch/echo
```

Open [the example of a stronger echo](output/figures/echo.png) or inspect your own `scratch/echo/demo.png`. For this clean example the strongest peak is at **+22 samples**. Both early-peak rules select **+6**. The sign means that channel y arrives later than x. At 48 kHz, 12 samples equal 0.25 ms.

| Question | Command |
|---|---|
| When does the echo win? | `python3 -m delayscope sweep --seed 7 --out scratch/sweep` |
| Can noise alone produce a peak? | `python3 -m delayscope demo --null colored --seed 70007` |
| What if the noise model matches? | `python3 -m delayscope demo --null colored --seed 70007 --calibration colored` |
| Which peak wins in one recorded trial? | `python3 -m delayscope replay block_echo_-10dB_g1.5_d16_k8 --seed 60000 --out scratch/replay-one` |
| How does a moving path change the estimate? | `python3 -m delayscope demo --delay 6 --echo-gain 1.5 --snr -10 --frames 8 --drift 1` |
| How can I redraw just the PDF? | `python3 -m delayscope report --data output/policies.csv --out scratch/brief.pdf` |

`demo` and `replay` print all four decisions after comparing the three correlation implementations. Add `--policy strongest` or `--policy guarded` to choose which decision appears in an optional plot. `--out` also saves the samples, correlation curves and a `demo.json` record of the options, calibration and decisions. Use `python3 -m delayscope demo --help` for all options.

## What changes the answer?

The direct loop, vectorized direct method and zero-padded FFT compute the same signed correlation over lags −32 through +32. All three agreed on the decisions across **46,280** follow-up observations. The peak rule changes what the measurement means.

| Rule | Decision |
|---|---|
| `strongest` | Take the largest positive correlation, breaking ties toward zero. |
| `gated` | Keep that peak only if it exceeds a cutoff fitted to independent noise. |
| `half` | Take the earliest positive local peak at least half as high as the largest. |
| `guarded` | Reject ambiguous or weak evidence. Choose the earliest peak above the noise and relative thresholds. |

Each cell below gives **exact hits out of 520** for matched trials at −10 dB. The two paths share a fixed delay within each trial. The no-echo control uses the same first delay, source and random draws.

| Frames | Signal duration | No echo, strongest | No echo, guarded | 1.5× echo, strongest | 1.5× echo, guarded |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.7 ms | 482 | 327 | 92 | 42 |
| 4 | 170.7 ms | 520 | 517 | 28 | 406 |
| 8 | 341.3 ms | 520 | 516 | 4 | 514 |

With a single frame and an echo, the guarded rule declined 311 trials and got only 42 right. With eight frames it returned all 520 estimates, selecting the echo four times and an earlier spurious peak twice. On the no-echo control the strongest rule had the most hits at every duration. [Inspect all paired decisions](output/decisions/block_echo.csv).

**Coverage matters.** On a separate single-path holdout at −10 dB, the guarded rule got 339 of 340 returned estimates right. It declined 180 trials. Its overall hit rate was 339/520 (65.2%), compared with 494/520 (95.0%) for the strongest rule. [See the error tails](output/figures/selection.png).

**Calibration matters.** In 520 pairs of unrelated colored noise, the strongest-peak gate accepted 292 pairs with a white-noise cutoff and 3 with a colored-noise cutoff. In the same background with a shared signal at −10 dB, changing the cutoff reduced exact hits from 270 to 29. Both comparisons used fresh evaluation seeds. [See the trade-off](output/figures/rejection.png).

## Use the estimator

```python
from delayscope import Detector, calibrate, estimate_fft
from delayscope.signals import recording

x, y = recording(seed=7, delay=6, echo_gain=1.5, echo_delay=22)
baseline = estimate_fft(x, y)
detector = Detector(calibrate(), backend="fast")
decision = detector(x, y, sample_rate=48_000, max_lag=32)
print(baseline.samples, decision.guarded.samples, decision.guarded.status)
```

Reuse a calibrated detector for the same frame length, window and frame count. A returned lag of zero is valid. If the status is anything other than `ok`, the lag and time are `None`. The estimator never receives the seed, path delays or scenario. [Read the equations, tie rules and API contracts](docs/methods.md).

## Reproduce and verify

```sh
python3 -m unittest discover -v
python3 -m delayscope.audit output
python3 reproduce.py --full
```

The last command runs tests, both studies, timing, figures, PDF export and a separate audit. With `--full`, the audit uses NumPy full correlation and an [independent peak picker](delayscope/reference.py) to check all 185,120 follow-up decisions. Omit the flag for the faster audit. It requests one numerical thread and writes commands and exit statuses to `scratch/replay/run.log`. The supplied `output/` is preserved. Use a new `--out` directory to keep multiple runs. Generated files with matching names in the target directory are replaced.

- [Original results](output/summary.csv) and [raw trials](output/trials.csv) cover 12,480 original pairs. They remain separate from the new [rule comparisons](output/policies.csv) and [per-trial files](output/decisions/).
- [Calibration maxima](output/calibration.csv), [threshold sweeps](output/thresholds.csv) and [run metadata](output/run.json) document each comparison. [Checksums](output/checksums.sha256) cover the generated data, figures, metadata and PDF.
- [Timing medians and quartiles](output/benchmark.csv) and [batch times](output/timings.csv) cover nine frame lengths and five search widths. [The timing figure](output/figures/timing.png) shows where the relative cost changes. Duration of the input signal and CPU time are separate quantities.
- [Study protocol](docs/methods.md) explains seed reuse, negative controls, denominators, timing scope and the original failure cases. [Tests](tests/) and [audit code](delayscope/audit.py) run locally.

The recorded run used Python 3.12.14, NumPy 2.3.5 and Matplotlib 3.10.8 on Linux x86_64. Linux runs with Python 3.10 and 3.13 produced the same policy counts. Native macOS execution remains unverified. CPU timings, fonts and last-bit floating-point values can vary by system.

DelayScope uses synthetic integer delays. It does not measure physical hardware, source direction or radio observations. Development and analysis used AI assistance.
