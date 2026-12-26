"""Failure modes, numerical invariants and independent checks of follow-up scoring."""

import inspect
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from delayscope import Calibration, Detector, calibrate, correlate_fast
from delayscope.calibration import BACKGROUNDS, CAL_SEEDS, QUANTILE, noise_peaks
from delayscope.core import fft_length
from delayscope.detection import POLICIES, local_maxima
from delayscope.evaluation import measure, summarize_policy, threshold_sweep, trial
from delayscope.scenarios import (BACKGROUND_SEEDS, BLOCK_SEEDS, BY_NAME, DENSE_SNR, FRAME_COUNTS, HOLDOUT,
                                  SCENARIOS, Scenario)
from delayscope.signals import independent_noise, recording, shift
from delayscope.study import SEEDS, SNR_LEVELS


def impulse(n=128, start=64):
    x = np.zeros(n)
    x[start] = 1.
    return x


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.meters = [Detector(Calibration(128, 32, .08), m)
                       for m in ("fast", "direct", "fft")]

    def test_public_signature_excludes_ground_truth(self):
        self.assertEqual(list(inspect.signature(self.meters[0]).parameters),
                         ["x", "y", "sample_rate", "max_lag"])

    def test_signed_impulse_and_swap_every_policy(self):
        x = impulse()
        for d in (-32, -12, 0, 12, 32):
            y = shift(x, d)
            a = measure(self.meters, x, y)
            b = measure(self.meters, y, x)
            for p in POLICIES:
                self.assertEqual(a.by_name(p).samples, d)
                self.assertEqual(b.by_name(p).samples, -d)
                self.assertAlmostEqual(a.by_name(p).milliseconds, d / 48)

    def test_local_peaks_edges_plateau_and_negative_bins(self):
        values = np.array([.4, 0, -.1, .8, .8, .8, 0, -.1, 0, .1])
        assert_array_equal(local_maxima(values), [0, 3, 9])
        assert_array_equal(local_maxima(np.array([-.1, -.2])), [])
        assert_array_equal(local_maxima(np.array([.3])), [0])

    def test_conflict_between_arrival_and_largest_peak(self):
        x = impulse()
        for gain in (1.5, 2.5):
            y = shift(x, -10) + gain * shift(x, 22)
            r = measure(self.meters, x, y)
            self.assertEqual(r.strongest.samples, 22)
            self.assertEqual(r.gated.samples, 22)
            self.assertEqual(r.half.samples, -10 if gain == 1.5 else 22)
            self.assertEqual(r.guarded.samples, -10)
            self.assertAlmostEqual(r.profile.peak, gain / np.hypot(1, gain))

    def test_relative_threshold_changes_early_decision(self):
        x = impulse()
        y = shift(x, 6) + 2.5 * shift(x, 22)
        a = Detector(self.meters[0].calibration, min_fraction=.25)
        b = Detector(self.meters[0].calibration, min_fraction=.5)
        self.assertEqual(a(x, y).guarded.samples, 6)
        self.assertEqual(b(x, y).guarded.samples, 22)

    def test_weak_peak_with_high_margin_is_rejected(self):
        x = impulse()
        y = .01 * shift(x, 2) + shift(x, 50)
        r = measure(self.meters, x, y)
        self.assertAlmostEqual(r.strongest.margin, 1)
        self.assertTrue(r.strongest.valid)
        for result in (r.gated, r.guarded):
            self.assertEqual(result.status, "weak_peak")
            self.assertIsNone(result.samples)
            self.assertIsNone(result.milliseconds)

    def test_ambiguity_and_ties(self):
        x = impulse()
        tied = measure(self.meters, x, shift(x, 8) + shift(x, -8))
        self.assertEqual(tied.strongest.tied_lags, (-8, 8))
        self.assertEqual(tied.guarded.status, "ambiguous")
        repeated = measure(self.meters, x, x + .99 * shift(x, 8) + .95 * shift(x, -8))
        self.assertEqual(repeated.strong_peaks, 3)
        self.assertEqual(repeated.guarded.status, "ambiguous")
        self.assertIsNone(repeated.guarded.samples)

    def test_invalid_data_never_becomes_a_decision(self):
        x = impulse()
        for bad in (x[:-1], np.full(128, np.nan), x * 0, x[:, None], x + 1j):
            result = measure(self.meters, x, bad)
            for p in POLICIES:
                self.assertIsNone(result.by_name(p).samples)
                self.assertFalse(result.by_name(p).valid)
        self.assertEqual(self.meters[0](x, x, sample_rate=0).guarded.status, "invalid_rate")

    def test_calibration_cannot_silently_move_to_another_window_or_length(self):
        x = impulse()
        for pair, w in (((x, x), 20), ((x[:-1], x[:-1]), 32)):
            result = self.meters[0](*pair, max_lag=w)
            self.assertEqual(result.gated.status, "uncalibrated")
            self.assertEqual(result.guarded.status, "uncalibrated")
            self.assertEqual(result.strongest.samples, 0)

    def test_validation(self):
        for spec in [(128, -1, .1), (10, 10, .1), (1.2, 1, .1), (128, 32, np.nan),
                     (12, 3, .2, 0), (12, 3, .2, False), (12, 3, None), (12, 3, "0.7")]:
            with self.assertRaises(ValueError):
                Calibration(*spec)
        with self.assertRaises(ValueError):
            Detector(self.meters[0].calibration, backend="unknown")
        for fraction in (0, -1, 1.001, np.inf, np.nan, True, None, "0.5", 10**400):
            with self.assertRaises(ValueError):
                Detector(self.meters[0].calibration, min_fraction=fraction)
        self.assertEqual(fft_length(np.int64(97)), 256)
        for invalid in (0, -1, True, 1.1):
            with self.assertRaises(ValueError):
                fft_length(invalid)

    def test_noncontiguous_inputs_and_one_bin(self):
        x, y = recording(111, 6, length=256)
        for a, b in ((x[::2], y[::2]), (x[::-2], y[::-2])):
            for w in (0, 5, 32, 127):
                k, r = correlate_fast(a, b, w)
                assert_allclose(r, np.correlate(b, a, "full")[len(a) - 1 + k],
                                rtol=1e-12, atol=1e-12)
        one = Detector(Calibration(128, 0, .2))
        self.assertEqual(one(x[:128], x[:128], max_lag=0).guarded.samples, 0)


class BlockTests(unittest.TestCase):
    def test_average_curves_before_peak_selection(self):
        x = np.stack([impulse(), 100 * impulse(), 3 * impulse()])
        y = np.stack([shift(x[0], 4), shift(x[1], -9), shift(x[2], 4)])
        meters = [Detector(Calibration(128, 32, .1, 3), method)
                  for method in ("fast", "direct", "fft")]
        d = measure(meters, x, y)
        self.assertEqual(d.strongest.samples, 4)
        self.assertAlmostEqual(d.profile.peak, 2 / 3)
        self.assertAlmostEqual(d.profile.scores[32 - 9], 1 / 3)

    def test_negative_curve_is_included_in_mean(self):
        meter = Detector(Calibration(128, 32, .2, 2))
        x = np.stack([impulse()] * 2)
        y = np.stack([impulse(), -impulse()])
        self.assertEqual(meter(x, y).guarded.status, "no_positive_peak")

    def test_incomplete_blocks(self):
        meter = Detector(Calibration(128, 32, .2, 4))
        x = np.stack([impulse()] * 4)
        self.assertEqual(meter(x[:2], x[:2]).guarded.status, "uncalibrated")
        self.assertEqual(meter(x[:2], x).guarded.status, "length_mismatch")
        self.assertEqual(meter(x[0], x[0]).guarded.status, "invalid_shape")
        x[1] = 0
        self.assertEqual(meter(x, x).guarded.status, "flat_channel")

    def test_shared_prefix_and_independent_new_frames(self):
        for kind in ("block_echo", "block_dropout", "block_noise", "block_unrelated", "block_colored"):
            cases = [s for s in SCENARIOS if s.scene == kind and s.gain != 0]
            self.assertEqual([c.frames for c in cases], list(FRAME_COUNTS))
            a, b, c = [s.pair(BLOCK_SEEDS.start) for s in cases]
            assert_array_equal(a, np.array(c)[:, 0])
            assert_array_equal(b, np.array(c)[:, :4])
            self.assertFalse(np.array_equal(c[0][0], c[0][1]))


class ProtocolTests(unittest.TestCase):
    def test_noise_calibration_against_independent_full_correlation(self):
        scores = noise_peaks(90, 7, 2)
        self.assertEqual(len(scores), len(CAL_SEEDS))
        for i in (0, 31, len(scores) - 1):
            curves = []
            for j in range(2):
                x, y = independent_noise(CAL_SEEDS[i] + j * 1_000_000, 90)
                curves.append(np.correlate(y, x, "full")[82:97] /
                              (np.linalg.norm(x) * np.linalg.norm(y)))
            self.assertAlmostEqual(scores[i], np.max(np.mean(curves, axis=0)))
        self.assertAlmostEqual(calibrate(90, 7, 2).cutoff, np.quantile(scores, QUANTILE))

    def test_disjoint_calibration_development_and_evaluation(self):
        groups = [range(32), range(2000, 2260), SEEDS, CAL_SEEDS, range(30000, 30520),
                  range(40000, 40520), HOLDOUT, BLOCK_SEEDS, BACKGROUND_SEEDS, BACKGROUNDS["colored"]]
        expanded = [{n + j * 1_000_000 for n in group for j in range(8)} for group in groups]
        self.assertEqual(sum(map(len, expanded)), len(set.union(*expanded)))
        self.assertGreaterEqual(len(HOLDOUT), 100)
        self.assertTrue(set(SNR_LEVELS).issubset(DENSE_SNR))
        self.assertTrue(set(range(-16, -4)).issubset(DENSE_SNR))
        self.assertEqual(len(BY_NAME), len(SCENARIOS))

    def test_no_reference_and_outside_window(self):
        meter = Detector(calibrate())
        for name in ["unrelated", "colored", "silence", "outside"]:
            case = BY_NAME[name]
            rows = [trial(case, i, [meter]) for i in HOLDOUT[:10]]
            summary = summarize_policy(case, rows, "guarded")
            self.assertEqual(summary["false_accept_rate"], summary["coverage"])
            if name == "outside":
                self.assertEqual({r["reference"] for r in rows}, {-42, 42})
                self.assertEqual(summary["exact_rate"], 0)
            else:
                self.assertIsNone(summary["exact_rate"])
                self.assertIsNone(summary["accuracy_if_accepted"])

    def test_policy_denominators_and_paired_differences(self):
        rows = []
        for baseline, chosen in ((6, 6), (6, None), (5, 6), (8, 7), (6, None)):
            rows.append(dict(reference=6, guarded=chosen, guarded_status="ok" if chosen else "weak_peak",
                             guarded_abs=abs(chosen - 6) if chosen else None, strongest=baseline,
                             strongest_abs=abs(baseline - 6), peak=.3 if chosen else .1))
        result = summarize_policy(Scenario("noise"), rows, "guarded")
        self.assertEqual(result["coverage"], 3 / 5)
        self.assertEqual(result["exact_rate"], 2 / 5)
        self.assertEqual(result["accuracy_if_accepted"], 2 / 3)
        self.assertEqual(result["within_one_rate"], 3 / 5)
        self.assertEqual(result["wins_vs_strongest"], 1)
        self.assertEqual(result["losses_vs_strongest"], 2)
        scores = list(threshold_sweep(Scenario("noise"), rows, [(.9, .1), (.99, .3)]))
        self.assertEqual(scores[0]["accepted"], 3)
        self.assertEqual(scores[1]["accepted"], 0)
        self.assertIsNone(scores[1]["accuracy_if_accepted"])


if __name__ == "__main__":
    unittest.main()
