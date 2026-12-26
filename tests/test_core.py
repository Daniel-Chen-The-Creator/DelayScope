import inspect
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from delayscope import (correlate_direct, correlate_fast, correlate_fft,
                        estimate_direct, estimate_fast, estimate_fft)
from delayscope.core import fft_length
from delayscope.signals import recording, shift

METHODS = (estimate_direct, estimate_fft, estimate_fast)
CORRELATIONS = (correlate_direct, correlate_fft, correlate_fast)


class DelayTests(unittest.TestCase):
    def test_impulses_and_swap(self):
        for d in (-32, -12, 0, 12, 32):
            x, y = np.zeros(2048), np.zeros(2048)
            x[300], y[300 + d] = 1, 1
            for method in METHODS:
                with self.subTest(delay=d, method=method.__name__):
                    est = method(x, y)
                    self.assertTrue(est.valid)
                    self.assertEqual(est.samples, d)
                    self.assertEqual(method(y, x).samples, -d)
                    self.assertAlmostEqual(est.margin, 1.0)
                    if d == 12:
                        self.assertEqual(est.milliseconds, 0.25)

    def test_no_truth_in_estimator_signatures(self):
        for method in METHODS:
            self.assertEqual(list(inspect.signature(method).parameters),
                             ["x", "y", "sample_rate", "max_lag"])

    def test_random_full_and_limited_correlations(self):
        rng = np.random.default_rng(21)
        for n in (2, 7, 16, 37, 64, 97, 129, 311):
            x, y = rng.standard_normal((2, n))
            self.assertGreaterEqual(fft_length(n), 2 * n - 1)
            for w in (0, min(n - 1, 32), n - 1):
                with self.subTest(n=n, window=w):
                    k, direct = correlate_direct(x, y, w)
                    k_fft, fft = correlate_fft(x, y, w)
                    k_fast, fast = correlate_fast(x, y, w)
                    expected = np.correlate(y, x, "full")[n - 1 - w:n + w]
                    assert_array_equal(k, np.arange(-w, w + 1))
                    assert_array_equal(k_fft, k)
                    assert_array_equal(k_fast, k)
                    assert_allclose(fast, expected, rtol=1e-12, atol=1e-12)
                    for a, b in ((direct, fft), (direct, expected), (fft, expected)):
                        assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_frame_edges(self):
        for start, stop in ((0, 32), (66, 98), (98, 66), (32, 0)):
            x, y = np.zeros(99), np.zeros(99)
            x[start] = y[stop] = 1.0
            for method in METHODS:
                self.assertEqual(method(x, y).samples, stop - start)

    def test_no_circular_peak(self):
        x, y = np.zeros(100), np.zeros(100)
        x[0] = y[-1] = 1
        for corr in CORRELATIONS:
            assert_allclose(corr(x, y)[1], 0, atol=1e-12)
        for method in METHODS:
            self.assertEqual(method(x, y).status, "no_positive_peak")
            self.assertEqual(method(x, y, max_lag=99).samples, 99)

    def test_outside_window(self):
        x = np.zeros(128)
        x[49] = 1
        for method in METHODS:
            for d in (-33, 33):
                self.assertFalse(method(x, shift(x, d)).valid)
                self.assertEqual(method(x, shift(x, d), max_lag=33).samples, d)
            # Broadband sidelobes can still give a perfectly valid, wrong peak.
            x_random, y_random = recording(3, 42)
            est = method(x_random, y_random)
            self.assertTrue(est.valid)
            self.assertLessEqual(abs(est.samples), 32)
            self.assertEqual(method(x_random, y_random, max_lag=42).samples, 42)

    def test_invalid_frames(self):
        x, z = np.arange(80.0), np.zeros(80)
        for a, b, status in [
            (z, z, "flat_channel"), (z, x, "flat_channel"), (x, z, "flat_channel"),
            (x, z + 1, "flat_channel"), (x[:-1], x, "length_mismatch"),
            (x, np.r_[x[:-1], np.nan], "nonfinite"),
            (np.r_[x[:-1], np.inf], x, "nonfinite"),
            ([], [], "empty"), (x[:, None], x, "invalid_shape"),
            (x, x + 1j, "invalid_data"), (x, ["bad"] * len(x), "invalid_data")
        ]:
            for method in METHODS:
                with self.subTest(method=method.__name__, status=status):
                    result = method(a, b)
                    self.assertFalse(result.valid)
                    self.assertEqual(result.status, status)
                    self.assertIsNone(result.samples)
                    self.assertIsNone(result.milliseconds)
                    self.assertIsNone(result.margin)

    def test_rate_and_window(self):
        x, y = recording(3, 12)
        for method in METHODS:
            self.assertEqual(method(x, y, 24_000).milliseconds, 0.5)
            for rate in (-1, 0, np.inf, np.nan, "bad", True, 5e-324, 10**400):
                self.assertEqual(method(x, y, rate).status, "invalid_rate")
            for w in (-1, 1.5, len(x), True):
                self.assertEqual(method(x, y, max_lag=w).status, "invalid_window")
            self.assertIsNone(method(x, x, max_lag=0).margin)

    def test_rate_conversion_uses_full_precision(self):
        x, y = recording(9, 14)
        for method in METHODS:
            ms = method(x, y, np.float32(48_000)).milliseconds
            self.assertIsInstance(ms, float)
            self.assertEqual(ms, 14 / 48)

    def test_tie_policy(self):
        x = np.zeros(77)
        x[33] = 1
        for offsets, expected in [((-12, 5), 5), ((-5, 5), -5), ((-5, 0, 5), 0)]:
            y = sum(shift(x, d) for d in offsets)
            for method in METHODS:
                est = method(x, y)
                self.assertEqual(est.samples, expected)
                self.assertEqual(est.tied_lags, offsets)
                self.assertEqual(est.margin, 0.0)

    def test_gain_and_scale_invariance(self):
        x, y = recording(5, -18)
        for method in METHODS:
            for a, b in ((1e-220, 1e-220), (1e200, 1e200), (1, 0.1)):
                est = method(x * a, y * b)
                self.assertEqual(est.samples, -18)
                self.assertAlmostEqual(est.margin, method(x, y).margin)

    def test_margin_and_echo(self):
        x = np.zeros(256)
        x[80] = 1
        y = shift(x, 6) + 2 * shift(x, 22)
        for method in METHODS:
            est = method(x, y)
            self.assertEqual(est.samples, 22)
            self.assertAlmostEqual(est.margin, 0.5)

    def test_no_positive_overlap(self):
        x = np.zeros(256)
        x[80] = 1
        for method in METHODS:
            self.assertFalse(method(x, -x).valid)


class GeneratorTests(unittest.TestCase):
    def test_linear_shift(self):
        for d, expected in ((2, [0, 0, 1, 2]), (-2, [3, 4, 0, 0]),
                            (0, [1, 2, 3, 4]), (4, [0] * 4), (-8, [0] * 4)):
            assert_array_equal(shift(np.arange(1, 5), d), expected)

    def test_noise_and_reproducibility(self):
        clean = recording(8, 6)
        for db in [-10, -5, 0, 5, 10, 20]:
            noisy = recording(8, 6, snr_db=db)
            assert_array_equal(noisy, recording(8, 6, snr_db=db))
            noises = np.subtract(noisy, clean)
            for signal, noise in zip(clean, noises, strict=True):
                measured = 10 * np.log10(np.mean(signal**2) / np.mean(noise**2))
                self.assertAlmostEqual(db, measured, places=10)
            self.assertLess(abs(np.corrcoef(noises)[0, 1]), 0.1)

    def test_dropout_and_tone(self):
        x, y = recording(10, 12, tone=True, dropout=True)
        assert_allclose(x[12:], x[:-12], atol=1e-12)
        assert_array_equal(y[102:-102], 0)
        self.assertGreater(np.linalg.norm(y), 0)
