import unittest
from collections import Counter

import numpy as np

from delayscope.study import (CONDITIONS, SEEDS, SNR_LEVELS, Condition, make_trial,
                              score, summarize)


class StudyTests(unittest.TestCase):
    def test_holdout_and_balance(self):
        self.assertGreaterEqual(len(SEEDS), 100)
        self.assertTrue(set(SEEDS).isdisjoint(range(32)))
        self.assertEqual(SNR_LEVELS, (-10, -5, 0, 5, 10, 20, None))
        delays = Counter(make_trial(Condition("noise"), seed)[2] for seed in SEEDS)
        self.assertEqual(set(delays), set(range(-32, 33)))
        self.assertEqual(len(set(delays.values())), 1)

    def test_pairs_across_scenes(self):
        for condition in CONDITIONS:
            with self.subTest(condition=condition):
                a, b = score(condition, 2)
                self.assertEqual((a["method"], b["method"]), ("direct", "fft"))
                for key in a:
                    if key == "margin":
                        if a[key] is not None:
                            self.assertAlmostEqual(a[key], b[key], places=11)
                    elif key != "method":
                        self.assertEqual(a[key], b[key])

    def test_invalid_denominator(self):
        rows = [dict(reference=6, status="ok", abs_error=i, margin=0.3)
                for i in (0, 1, 2)]
        rows.append(dict(reference=6, status="flat_channel", abs_error=None, margin=None))
        result = summarize(rows)
        self.assertEqual(result["valid_rate"], 0.75)
        self.assertEqual(result["exact_rate"], 0.25)
        self.assertEqual(result["within_one_rate"], 0.5)
        self.assertEqual(result["scored"], 3)
        self.assertEqual(result["median_abs"], 1)
        self.assertAlmostEqual(result["p95_abs"], 1.9)

    def test_unlabeled_silence(self):
        row, _ = score(Condition("silence"), 1)
        result = summarize([row])
        self.assertEqual(result["valid"], 0)
        for key in ("exact_rate", "within_one_rate", "median_abs", "p95_abs"):
            self.assertIsNone(result[key])

    def test_noiseless_echo_components(self):
        x, y, d = make_trial(Condition("echo", gain=1.5), 5)
        self.assertEqual(d, 6)
        np.testing.assert_array_equal(y[:6], 0)
        np.testing.assert_array_equal(y[6:22], x[:16])
        np.testing.assert_allclose(y[22:], x[16:-6] + 1.5 * x[:-22])

    def test_dropouts_match_control(self):
        x, y, d = make_trial(Condition("noise", -5), 1)
        a, b, k = make_trial(Condition("dropout", -5), 1)
        self.assertEqual(d, k)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y[:102], b[:102])
        np.testing.assert_array_equal(y[-102:], b[-102:])
        np.testing.assert_array_equal(b[102:-102], 0)
