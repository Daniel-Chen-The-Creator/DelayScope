# Measurement and verification

[Overview](../README.md) · [Chinese quick start](../QUICKSTART.zh-CN.md) · [Protocol metadata](../output/run.json) · [One-page report](../output/pdf/DelayScope.pdf)

## What the estimator measures

The default frame contains 2,048 real samples at 48,000 Hz. A signed integer shift d produces `y[n] = x[n − d]` with zeros outside the frame. A positive d means y arrives later. The target in a two-path signal is the direct path. The simulated echo follows it. A lag in samples converts to milliseconds by multiplying by 1,000 and dividing by the sample rate.

Each implementation searches the same 65 integer lags, including both boundaries. The raw linear cross-correlation is

```text
R[k] = sum_n x[n] y[n+k]             −W ≤ k ≤ W
s[k] = R[k] / (norm(x) norm(y))     W = 32 by default
```

The two norms cover the entire frame. The denominator is constant across lags. There is no per-overlap correction, centering or taper. This matters when two shifted copies retain different amounts of energy near a frame boundary.

| Function in [core.py](../delayscope/core.py) | Computation |
|---|---|
| `correlate_direct` | Loop over requested lags and dot the overlapping slices. |
| `correlate_fast` | Pad y with W zeros at each end and run `np.correlate(padded_y, x, "valid")`. Its 2W + 1 outputs start at lag −W. |
| `correlate_fft` | Compute `irfft(conj(rfft(x,L)) * rfft(y,L), L)`. The conjugate on x gives the stated sign. Read negative lags from the tail. L is the smallest power of two covering 2N − 1, so padding prevents circular wraparound. |

The raw functions return lags and sums. The corresponding `estimate_*` functions rescale each channel by its largest absolute value to avoid overflow and use the strongest rule. They accept only the channels, sample rate and window. Real inputs are converted to float64. Empty, unequal, nonfinite, constant or absent channels cannot yield a delay. Complex values, invalid shapes, nonpositive rates and invalid windows produce explicit status codes. Malformed inputs to raw functions raise `ValueError`.

[View a positive delay](../output/figures/waveforms.png) · [Inspect the raw correlation](../output/figures/waveforms.csv)

## Four decisions from one curve

[Detector](../delayscope/detection.py) returns a `Decisions` object. Its `profile.scores` holds the signed normalized curve, when available. Use `.strongest`, `.gated`, `.half` or `.guarded` to retrieve an `Estimate`. Each has a status, sample lag and time. A usable zero lag has `status == "ok"`. An absent estimate carries no numeric lag or time.

1. **Strongest** selects the maximum positive score P. A peak at or below 10⁻¹² is unusable. Ties within 10⁻¹² of P favor the smallest absolute lag, then the smaller signed lag. Swapping channels reverses a unique peak. The last tie break can break that symmetry.
2. **Gated** keeps the strongest peak only when P strictly exceeds the calibration cutoff C.
3. **Half height** picks the earliest positive local maximum at least 0.5 P high. Scan in increasing signed lag order. A boundary can be a local maximum. Adjacent scores within tolerance form a plateau represented by its left edge.
4. **Guarded** declines tied global maxima and curves with three or more local peaks at least 0.9 P high. Otherwise it takes the earliest local peak strictly above C that reaches the floor below. The relative comparison allows 10⁻¹² of numerical tolerance.

```text
MAD   = median(abs(s − median(s)))
floor = max(C, 3.5 × 1.4826 × MAD, min_fraction × P)
```

The default `min_fraction` is 0.25. The scale factor 1.4826 converts a normal distribution's median absolute deviation to a standard-deviation estimate. Adjacent lag scores may be dependent. The floor and repeated-peak checks are heuristics. They do not establish confidence in a particular path.

The strongest peak's margin is `(P − max(0, runner_up)) / P`. The runner-up can be an adjacent bin. Ties receive zero margin, and a one-bin search has no margin. A strong echo can have a large margin. In [baseline seed 10010](../output/figures/failure.png), a 36.9% margin accompanied a 26-sample error.

## Combining frames

For K = 1, pass two vectors. For larger K, each input has shape `(K, N)`. Average K normalized curves point by point, then pick peaks. Each valid frame contributes equally regardless of gain. A nonconstant frame with only negative correlation still contributes. One flat or malformed frame invalidates the entire block. A changed length or search width requires a matching calibration for the gated and guarded decisions.

```python
from delayscope import Detector, calibrate
from delayscope.signals import recording_block

meter = Detector(calibrate(length=2048, max_lag=32, frames=8))
x, y = recording_block(7, 6, frames=8, echo_delay=22, echo_gain=1.5, snr_db=-10)
decision = meter(x, y, sample_rate=48_000, max_lag=32)
print(decision.strongest.samples, decision.guarded.samples)
```

Each successive frame uses the base seed plus 1,000,000 times its zero-based index. The first frame of a block and the first four frames of an eight-frame block reproduce their shorter counterparts. Independent broadband draws model repeated observations with fixed paths. The duration K × N / 48,000 seconds assumes nonoverlapping frames. The optional demo `--drift` shifts both paths together by an integer step and labels the **last** frame. The fixed-delay study excludes those moving examples.

## Signal generation and seed separation

[signals.py](../delayscope/signals.py) uses independent NumPy `SeedSequence.spawn` streams for source, x noise and y noise. The direct signal is a standard Gaussian draw or a 4 kHz sinusoid with random phase. For an echo of gain g at delay e, clean y is `shift(x,d) + g × shift(x,e)`.

Per-channel SNR is `10 log10(mean(clean²) / mean(noise²))`. Each noise vector is scaled to the requested realized ratio. Clean power includes zero-filled edges and the echo when present. At fixed SNR, changing gain can therefore change the absolute noise amplitude on y. The source and unscaled noise draws are held fixed across a gain sweep. A dropout zeros `y[102:1946]` after noise injection, retaining 204 samples. Colored noise uses an eight-sample moving average of independent Gaussian noise with seven extra samples to avoid edge transients.

| Base seeds | Role |
|---|---|
| 0–31, 2,000–2,259 | Examples, timing and development checks |
| 10,000–10,519 | Original 24-condition baseline |
| 20,000–21,999 | White noise calibration |
| 22,000–23,999 | Colored noise calibration |
| 30,000–30,519 and 40,000–40,519 | Exploratory checks before the follow-up study |
| 50,000–50,519 | Single-frame follow-up, 66 conditions |
| 60,000–60,519 | Matched frame counts, 18 conditions |
| 70,000–70,519 | Noise model comparison, 5 conditions |

All four peak rules use the same arrays for each comparison. The follow-up has 89 × 520 = 46,280 observations, covering 77,480 frame pairs when repeated prefixes are counted. Each observation is checked on all three implementations before one wide decision record is saved. Conditions reuse seeds, so these totals include paired and repeated observations. They are not counts of independent random seeds.

The first baseline dropout comparison used clean and −5 dB signals. The additional dropout levels were exploratory. The later matched zero-gain control shares the delay distribution of the strong-echo trial. The noise-model comparison uses fresh seeds after observing failures on colored noise. No evaluation labels enter calibration or the detector.

## Follow-up conditions

| Case family in [scenarios.py](../delayscope/scenarios.py) | Design |
|---|---|
| `noise` | −16 through −5 dB in 1 dB steps, then 0, 5, 10, 20 and clean. Each signed delay from −32 to +32 appears eight times. |
| `dropout` | −10, −5, 0, 5, 10, 20 dB and clean, with the same signed-delay cycle. |
| `echo` | First delay cycles from 0 to +16. A second copy follows 16 samples later with gain 0, 0.5, 1, 1.5 or 2.5. Test clean, 0, −5 and −10 dB. |
| `sweep` | Direct +6, echo +22, clean. Twelve gains from 0.95 through 1.05, concentrated near the switch. |
| `spacing` | First delay cycles from −24 to +8, echo gain 1.5, gaps 4, 8, 16 and 24, SNR −5 dB. |
| `tone` | 4 kHz, clean and 10 dB. |
| `unrelated`, `colored`, `outside`, `silence` | Independent noise in two channels, a clean delay of ±42 alternating by trial, or two zero channels. |
| `block_*` | K in 1, 4, 8. Matched gains 0 and 1.5, full signed range with and without blackout, and independent white and colored noise. Signals at −10 dB. |
| `background_*` | Independent white and colored noise, plus a shared broadband signal with independent colored noise at −10, −5 and 0 dB. |

To replay a record, pass the `case` and `seed` columns from any [decision file](../output/decisions/) to `python3 -m delayscope replay CASE --seed SEED`. The base seed must belong to that group. Restricting replay seeds keeps a user-selected variation distinct from the supplied measurements. Custom cases use `demo`.

## Calibration and scoring

The [calibration code](../delayscope/calibration.py) takes the 99th percentile of 2,000 noise-only **search maxima** for each background and K. Every maximum comes from the complete 65-bin search on the averaged curve. Using individual lag bins would ignore the multiple opportunities to find a large value.

| Background | K = 1 | K = 4 | K = 8 |
|---|---:|---:|---:|
| White | 0.078957 | 0.039659 | 0.027366 |
| Colored | 0.166286 | 0.082441 | 0.059224 |

The primary [policy table](../output/policies.csv) always uses white calibration. The [sensitivity table](../output/thresholds.csv) changes only the gate on the strongest peak for both backgrounds at the 90th, 95th, 97.5th, 99th, 99.5th and 99.9th percentiles. Its 1,068 rows share observations. A nominal percentile does not guarantee a particular false-accept rate on a new sample or under another noise model. The upper tail is especially sensitive to the finite calibration set.

- **Coverage** divides accepted decisions by all trials. In negative controls every acceptance is false, including in-window answers to ±42. The true lag ±42 remains available for scoring but is impossible to return in this search.
- **Exact** and **within one** divide by all labeled trials. A rejected labeled trial is a miss. **Accuracy if accepted** uses accepted labeled trials only. Empty cells indicate undefined rates or unavailable values.
- **Error** statistics use accepted labeled lags, in samples. P95 and P99 use linear interpolation. A small percentile can hide rare large errors.
- **Paired wins and losses** count trials where only the selected rule or only the strongest rule was exact. An early result falls before the direct lag. Echo hits require the actual delayed copy.
- **95% Wilson intervals** accompany coverage and exact rate. They describe one condition at a time under a binomial approximation. They omit threshold-estimation uncertainty and do not quantify the difference between paired rules. The narrow plot bands rescale these rate bounds by 520.

[Inspect the noise-only maxima](../output/calibration.csv) · [Compare calibration backgrounds](../output/figures/rejection.png)

## Failure cases

- **Rare noise errors.** The original −10 dB baseline had 502 exact hits, zero median and P95, and a maximum error of 56. The new single-frame holdout had 494 hits. The two seed groups are distinct. The original 90% blackout reduced hits to 79 at −10 dB. [Noise and dropout](../output/figures/noise.png)
- **Periodic ambiguity.** A 4 kHz tone repeats every 12 samples at 48 kHz. Shifts one or two periods apart can align over the same active samples. In 336 of the 520 clean baseline trials the nearest-zero choice missed the reference. The guarded follow-up rule declined all 520 clean tones. [Tone example](../output/figures/tone.png)
- **Nearly equal paths.** At gain 1.0, the largest peak selected +6 in every clean sweep. The earlier copy retains more of the frame. At gains 1.005, 1.0075 and 1.01, +22 won 84, 247 and 401 times. [Switching curve](../output/figures/transition.png)
- **Weak first arrivals.** At −5 dB and gain 1.5, the strongest, half-height and guarded rules had 3, 485 and 513 hits. At −10 dB those counts changed to 97, 80 and 32 for the same single-frame seed group. The direct peak can fall below the floor. [Raw echo trials](../output/decisions/echo.csv)
- **Scope.** A window that excludes the true delay can still contain a plausible peak. Inverted polarity, large DC offsets, fractional delays and physical sensor responses are outside the studied model. No hardware or source-direction claims follow from these simulations.

## Timing and audit

The [benchmark](../delayscope/benchmark.py) uses identical arrays and compares each curve with the loop beforehand. Nine frame lengths at W = 32 and five windows at N = 2,048 share one case. Each backend gets eight warm-ups followed by 31 batches of ten calls, rotating order. The median and quartiles are computed over batch time divided by ten. Input validation, lag creation, padding and extraction are included. Generation, detector calibration, peak decisions, scoring and rendering are excluded.

At N = 2,048 and W = 32 the recorded [median times](../output/benchmark.csv) were 84.9 µs for the direct loop, 33.3 µs for vectorized direct and 87.0 µs for FFT (L = 4,096). At W = 512 those values were 1,245.5, 216.2 and 89.1 µs. Direct work scales with the requested window while FFT computes a padded full correlation before cropping. The Linux VM reported an Intel Xeon Platinum 8573C. Load, libraries and threading affect timing. Faster computation does not improve peak accuracy.

The [tests](../tests/) compare float64 lag sums against NumPy full correlation with `rtol=atol=1e-12` on small inputs, including non-powers of two. Larger raw benchmark sums use `rtol=1e-12` and `atol=1e-9`. Each follow-up observation requires identical statuses, selected samples and tied strongest lags, plus maximum normalized curve difference at most 10⁻¹².

The [audit](../delayscope/audit.py) reads the exported CSVs, rechecks seed coverage, recalculates scores, intervals, thresholds and timing statistics, and replays the first and last decision in every condition via FFT. It checks selected calibration maxima and all four saved example curves against full correlation. With `--full`, a [separate implementation](../delayscope/reference.py) computes full linear correlation, scans plateaus, and checks all 185,120 follow-up decisions from the regenerated arrays. This check shares the signal generator and calibrated cutoffs with the study. The [manifest](../output/checksums.sha256) covers generated files except itself and the still-open run log. It detects changes to the saved files. It cannot establish authorship or make timing deterministic.
