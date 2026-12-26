# DelayScope

A Python experiment comparing direct and FFT cross-correlation for two-channel delay estimation under noise, signal loss and echoes.

[中文快速上手](QUICKSTART.zh-CN.md) · [One-page report](output/pdf/DelayScope.pdf) · [Summary CSV](output/summary.csv) · [Run log](output/run.log)

**Can a clear peak point to the wrong arrival?** Yes. In a noise-free simulation with a direct path at +6 samples and a 1.5x echo at +22, both estimators chose +22 in all 520 trials. Their agreement verifies that they implemented the same peak search. It gives no guarantee that the largest peak comes from the first path.

![The two echo peaks and path choices across gains](output/figures/echo.png)

## Run locally

Use Python 3.10 or newer with NumPy and Matplotlib. The recorded run used Python 3.12.14, NumPy 2.3.5 and Matplotlib 3.10.8 on Linux x86_64. The commands below work in a macOS or Linux shell from the project root. Native macOS execution remains unverified.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m delayscope demo --delay 12
python3 reproduce.py
```

The demo prints each method's signed delay, milliseconds, peak margin and tied lags. The full run needs no display, downloads, devices or GPU after installation. It requests one numerical thread and writes to `scratch/replay/`, preserving the supplied `output/` baseline. Use a fresh `--out` directory to keep each run. Files with matching generated names in the chosen directory are replaced.

| Task | Command |
|---|---|
| Run acceptance tests | `python3 -m unittest discover -v` |
| Replay the first full-frame noise miss | `python3 -m delayscope demo --seed 10010 --delay -22 --snr -10 --out scratch/miss` |
| Explore a stronger echo | `python3 -m delayscope demo --seed 7 --delay 6 --echo-delay 22 --echo-gain 1.1 --out scratch/echo` |
| Inspect tone ambiguity | `python3 -m delayscope demo --tone --delay -32 --seed 10000 --out scratch/tone` |
| Remove most of channel y | `python3 -m delayscope demo --dropout --snr -5 --delay 12 --out scratch/gap` |
| Run the study alone | `python3 -m delayscope run --out scratch/study` |
| Audit the supplied files | `python3 -m delayscope.audit output` |
| Repeat the whole pipeline with single-thread settings | `python3 reproduce.py --out scratch/second` |

## Measurement

The default frame has 2,048 real float64 samples at 48,000 Hz. For an integer delay d, the generator copies overlapping slices to build `y[n] = x[n-d]`, filling everything outside the original frame with zeros. A positive delay means y is later. At this rate, **12 samples = 0.25 ms**.

```python
from delayscope import estimate_direct, estimate_fft
from delayscope.signals import recording

x, y = recording(seed=7, delay=12)
for estimate in (estimate_direct, estimate_fft):
    result = estimate(x, y, sample_rate=48_000, max_lag=32)
    print(result.status, result.samples, result.milliseconds, result.margin)
```

Both paths search the largest signed positive value of `R[k] = sum_n x[n] y[n+k]` over all 65 integer lags from -32 to +32, including both endpoints. The estimators accept only samples, rate and symmetric window size. The evaluator uses the reference separately when calculating error.

- **Direct** takes a dot product of the overlapping slices for each requested lag.
- **FFT** uses `irfft(conj(rfft(x, L)) * rfft(y, L), L)` with L the next power of two covering at least `2N - 1` points. At N = 2,048, L = 4,096. Negative lags are indexed from the padded result's tail.
- **Scaling** is constant across lags. Each estimator divides each channel by its maximum absolute value to prevent overflow. There is no mean subtraction, taper, overlap correction or per-lag normalization. The public `correlate_direct` and `correlate_fft` functions return lags and raw sums. Figures divide the sums by the product of the full-frame norms for display.
- **Ties** include all values within `1e-12 * norm(x) * norm(y)` of the maximum. Pick the smallest absolute lag, then the smaller signed lag. Swapping channels reverses a unique peak. A symmetric tie can break this sign symmetry.
- **Validity** requires equal-length, finite, real 1-D inputs, a positive rate and a window smaller than the frame. Empty, silent or constant channels and peaks no higher than the numerical tolerance produce a status with no time or lag. A genuine zero delay remains valid. The raw correlation functions raise `ValueError` on malformed input.
- **Peak margin** is `(p1 - max(0, p2)) / p1`, where p2 is the second-largest bin, including adjacent bins. Ties score zero. A one-bin search has no margin. A high margin measures separation only. Noise, interfering paths, DC offsets and out-of-window delays can produce misleading peaks. Inverted polarity is outside this positive-peak model.

![Two waveforms and their positive lag](output/figures/waveforms.png)

## Experimental design

Development examples and timing use seeds 0–31. Fixed evaluation seeds 10,000–10,519 provide 520 trials per condition. No model fitting or performance-based threshold selection is involved. The initial dropout comparison used clean and -5 dB pairs. After inspecting that comparison, we extended it to every SNR using the same held-out recordings. The extra dropout comparisons are exploratory. No estimator rule changed.

For each paired comparison, both methods receive the exact same arrays. Different settings reuse seed identities to isolate changes, so 12,480 pairs across 24 settings are **not** 12,480 independent seeds. The single-path delay cycles through -32 to +32 eight times. Echo and out-of-window controls use fixed reference delays. Independent NumPy `SeedSequence.spawn` streams generate the source and two noise draws.

| Condition | Controlled change |
|---|---|
| Broadband | Standard Gaussian source with independent Gaussian draws on x and y at -10, -5, 0, 5, 10, 20 dB and clean |
| Dropout | Same seven pairs per seed, with y[102:1946] set to zero after noise injection. Only 204 samples remain available |
| Tone | A 4 kHz sinusoid with random phase, clean and at 10 dB |
| Echo | Clean broadband with `y = shift(x, 6) + gain * shift(x, 22)`. Gains 0, 0.5, 0.9, 1, 1.1 and 1.5. The first path is the reference |
| Outside | Clean broadband with true lag +42, ten samples beyond the positive search boundary |
| Silence | Both channels zero, no reference |

**SNR** uses `10 log10(mean(s²) / mean(noise²))` separately for each channel. Power is the mean square over the whole clean frame, including shifted zeros, before dropout. The Gaussian draw is rescaled to the requested realized frame power. Clean trials add no noise.

**Denominators.** Validity uses all trials. Exact and within-one rates divide by all labeled trials, so invalid labeled trials count as misses. Mean, median and linear-interpolated P95 absolute errors use valid labeled estimates only, in samples. Blank fields denote undefined values, including hit rates for unlabeled silence. The median margin uses valid estimates that have a runner-up.

## Observations from the supplied run

Both implementations agreed on status, lag and tied winners for every pair. The following rows apply to either method.

| Condition | Valid | Exact | Within 1 | Median | P95 |
|---|---:|---:|---:|---:|---:|
| Broadband, -10 dB | 520 | 502 | 502 | 0 | 0 |
| Broadband, -5 dB through clean, each | 520 | 520 | 520 | 0 | 0 |
| Dropout, -10 dB | 520 | 79 | 92 | 16 | 48.05 |
| Dropout, -5 dB | 520 | 430 | 434 | 0 | 32.05 |
| Tone, clean | 520 | 184 | 184 | 12 | 24 |
| Tone, 10 dB | 520 | 273 | 273 | 0 | 24 |
| Echo, gain 1.5 | 520 | 0 | 0 | 16 | 16 |
| Reference +42 | 520 | 0 | 0 | 41.5 | 71 |
| Silence | 0 | n/a | n/a | n/a | n/a |

**Noise and missing data.** At -10 dB, fewer than 5% of full frames missed, leaving P95 at zero even though individual errors reached 56 samples. The mean absolute error was 0.94 samples. The blackout left less shared signal to accumulate coherently. Mean error rose to 18.41 samples. In [seed 10010](output/figures/failure.png), the strongest peak was +4 instead of -22 despite a 36.9% margin.

![Effect of SNR and blackout on exact hits and mean absolute error](output/figures/noise.png)

**Periodic ambiguity.** The 4 kHz tone repeats every 12 samples. Shifts separated by one period can line up over the same active part of the frame. In 336 clean trials there were multiple winners, and choosing the one nearest zero missed the reference by 12 or 24 samples. At 10 dB the draws sometimes broke a tie in favor of the reference. This result depends on the finite frame and tie policy and does not show that noise generally improves timing. [Inspect the periodic peaks](output/figures/tone.png).

**Echoes and window limits.** Equal gains yielded +6 in these trials. The earlier copy retains more samples after zero filling and its peak has a small advantage in these frames. At gains 1.1 and 1.5 the winner switched to +22 every time, yielding a 16-sample error (0.333 ms). A lag of +42 cannot be returned from this search. All 520 broadband +42 trials produced misleading in-window peaks, whereas a single impulse with no in-window overlap can return invalid.

These are synthetic integer shifts only. The experiment measures neither radio observations, source direction nor hardware calibration. It omits clock drift, fractional delays, colored noise and physical sensor response.

## Timing

[View the timing curve](output/figures/timing.png) or [all nine lengths and FFT sizes](output/benchmark.csv). On the recorded Intel Xeon Platinum 8573C Linux VM, each method ran eight warm-ups followed by 31 batches of ten calls, alternating order between batches. Reported times are medians of batch time divided by ten. They include input checks, lag construction and output extraction, excluding generation, peak picking, scoring and plotting.

Direct work covers 65 lags, roughly O(65N), with a Python loop over dot products. FFT work covers the padded correlation, roughly O(L log L), before cropping. Performance depends on frame size, padding, library and host load. The recorded FFT was faster at 128 samples and direct was faster at 32,768. Differences near 2,048 can change sign between runs. Timings carry no accuracy information.

## Files and verification

- [Estimator](delayscope/core.py), [generator](delayscope/signals.py), [study](delayscope/study.py), [benchmark](delayscope/benchmark.py), [plots](delayscope/plots.py) and [report source](delayscope/report.py).
- [Acceptance tests](tests/test_core.py) compare float64 sums at every requested lag with NumPy full correlation and with each other at `atol=rtol=1e-12` on fixed small frames, including non-powers of two. [Study tests](tests/test_study.py) check pairing, balance and denominators.
- [Raw estimates](output/trials.csv) contain method, seed, condition, reference, status, samples, milliseconds, peak margin, tied lags and error. [Summary](output/summary.csv) stores rates as fractions. [Timing batches](output/timings.csv) store elapsed nanoseconds. [Metadata](output/run.json) records the system, numerical versions, seed range and first full-frame miss.
- The four example plots have matching `*_xy.csv` frames and `*.csv` lag sums in [figures](output/figures/). Other pairs can be regenerated from the seed and condition via `make_trial`. [Audit code](delayscope/audit.py) recalculates summaries and medians and checks the saved lag curves against full correlation.
- [Follow-up experiment](QUICKSTART.zh-CN.md#个人实验) shows how to vary the echo amplitude near the switch point. This project was developed with AI assistance.
