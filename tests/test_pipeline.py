"""Calibration, CLI, exported comparisons and independent audit failure checks."""

import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from delayscope import Calibration, Detector, calibrate
from delayscope.__main__ import configure_plots, main
from delayscope.artifacts import generated_paths, verify_manifest, write_manifest
from delayscope.audit import check_interval, check_trial
from delayscope.calibration import BACKGROUNDS, noise_peaks
from delayscope.evaluation import trial, wilson
from delayscope.reference import reference_decisions
from delayscope.scenarios import BLOCK_SEEDS, BY_NAME, FRAME_COUNTS, SCENARIOS
from delayscope.signals import independent_noise, recording, recording_block, shift
from delayscope.study import COUNT, write_csv


class ExtendedDesignTests(unittest.TestCase):
    def test_matched_no_echo_controls(self):
        for k in FRAME_COUNTS:
            without, with_echo = [BY_NAME[f"block_echo_-10dB_g{gain}_d16_k{k}"]
                                  for gain in ("0", "1.5")]
            for seed in (BLOCK_SEEDS.start, BLOCK_SEEDS[-1]):
                a, b = without.paths(seed), with_echo.paths(seed)
                self.assertEqual(a, (b[0], None))
                self.assertEqual(b[1] - a[0], 16)
                x0, y0 = without.pair(seed)
                x1, y1 = with_echo.pair(seed)
                assert_array_equal(x0, x1)
                self.assertFalse(np.array_equal(y0, y1))

    def test_colored_noise_reproduces_the_filter_and_snr(self):
        x, y = independent_noise(11, 100, colored=True)
        draws = np.random.default_rng(11).standard_normal((2, 107))
        expected = np.stack([draws[:, j:j+8].mean(axis=1) for j in range(100)], axis=1)
        assert_allclose((x, y), expected, atol=1e-14)
        clean = recording(13, -27, echo_gain=1.5)
        noisy = recording(13, -27, echo_gain=1.5, snr_db=-10, colored=True)
        for a, b in zip(clean, noisy, strict=True):
            self.assertAlmostEqual(20 * np.log10(np.linalg.norm(a) / np.linalg.norm(b - a)), -10)
            self.assertGreater(np.corrcoef((b - a)[:-1], (b - a)[1:])[0, 1], .7)

    def test_colored_calibration_has_its_own_draws_and_window(self):
        expected = []
        for seed in BACKGROUNDS["colored"][:3]:
            x, y = independent_noise(seed, 128, colored=True)
            corr = np.correlate(y, x, "full")[121:134]
            expected.append(corr.max() / (np.linalg.norm(x) * np.linalg.norm(y)))
        actual = noise_peaks(128, 6, 1, "colored")
        assert_allclose(actual[:3], expected, atol=1e-12)
        self.assertAlmostEqual(calibrate(128, 6, background="colored").cutoff, np.quantile(actual, .99))
        with self.assertRaises(ValueError):
            calibrate(128, 6, background="unsupported")

    def test_drift_moves_both_paths_and_preserves_seed_prefix(self):
        for drift in (-1, 0, 2):
            x, y = recording_block(3, -1, frames=4, drift=drift, echo_delay=9, echo_gain=1.25)
            for i in range(4):
                expected = shift(x[i], -1 + i * drift) + 1.25 * shift(x[i], 9 + i * drift)
                assert_array_equal(y[i], expected)
                assert_array_equal(x[i], recording(3 + 1_000_000 * i, -1)[0])
        for kw in (dict(frames=0), dict(frames=True), dict(drift=.5)):
            with self.assertRaises(ValueError):
                recording_block(3, 0, **kw)

    def test_independent_reference_handles_ties_weak_peaks_and_flat_channels(self):
        x = np.zeros(96)
        x[40] = 1
        for y in (shift(x, 32), shift(x, -11) + shift(x, 11),
                  shift(x, -32) + shift(x, 8) + .94 * shift(x, 17),
                  .01 * x + shift(x, 45), -x, x * 0):
            actual = Detector(Calibration(96, 32, .1))(x, y)
            reference = reference_decisions(x, y, .1)
            for rule in ("strongest", "gated", "half", "guarded"):
                self.assertEqual(reference[rule], actual.by_name(rule).samples)
                self.assertEqual(reference[rule + "_status"], actual.by_name(rule).status)

    def test_reference_checks_a_block_with_different_amplitudes(self):
        x, y = recording_block(31, -7, frames=4, echo_gain=1.5)
        x[2] *= 50
        y[1] *= .0002
        expected = reference_decisions(x, y, .06)
        self.assertEqual(expected["strongest"], 22)
        self.assertEqual(expected["guarded"], -7)
        meter = Detector(Calibration(2048, 32, .06, frames=4))
        self.assertAlmostEqual(expected["peak"], meter(x, y).profile.peak)

    def test_wilson_zero_all_and_midpoint(self):
        self.assertEqual(wilson(0, 0), (None, None))
        self.assertEqual(wilson(0, 100)[0], 0)
        self.assertAlmostEqual(wilson(0, 100)[1], 0.0369934982)
        self.assertEqual(wilson(100, 100)[1], 1)
        assert_allclose(wilson(50, 100), [.40383153, .59616847], atol=1e-7)
        with self.assertRaises(ValueError):
            check_interval({"test_lo": ".4", "test_hi": ".6"}, "test", 50, 100)


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def invoke(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main([str(a) for a in args])
        return output.getvalue()

    def test_replay_prints_all_decisions_and_uses_the_case_seed_group(self):
        output = self.invoke("replay", "block_noise_-10dB_k1")
        self.assertIn("Seed " + str(BLOCK_SEEDS.start), output)
        for policy in ("strongest", "gated", "half", "guarded"):
            self.assertIn(policy, output)

    def test_sweep_preserves_the_two_lag_scores(self):
        self.invoke("sweep", "--out", self.path, "--seed", 19)
        with (self.path / "sweep.csv").open() as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            x, y = recording(19, 6, echo_gain=float(row["gain"]), echo_delay=22)
            corr = np.correlate(y, x, "full") / (np.linalg.norm(x) * np.linalg.norm(y))
            for k in (6, 22):
                self.assertAlmostEqual(float(row[f"score_{k}"]), corr[len(x)-1+k])
        self.assertLess(float(rows[0]["gain"]), 1)
        self.assertGreater(float(rows[-1]["gain"]), 1)

    def test_cli_invalid_combinations_stop_before_generating(self):
        commands = [["demo", "--frames", "0"], ["demo", "--null", "colored", "--tone"],
                    ["demo", "--snr", "nan"], ["demo", "--echo-gain", "inf"],
                    ["demo", "--min-fraction", "0"], ["demo", "--seed", "-1"],
                    ["demo", "--colored"], ["demo", "--drift", "1"],
                    ["replay", "noise_-10dB", "--seed", "20000"],
                    ["report", "--out", str(self.path / "wrong.png")]]
        for args in commands:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
        self.assertFalse(list(self.path.iterdir()))

    def test_demo_block_export_and_reference(self):
        log = self.invoke("demo", "--delay", "-3", "--frames", 4, "--drift", 1,
                          "--policy", "strongest", "--out", self.path)
        self.assertIn("Final reference +0", log)
        data = json.loads((self.path / "demo.json").read_text())
        self.assertEqual(data["reference"], 0)
        self.assertEqual(data["options"]["drift"], 1)
        self.assertEqual(data["calibration"]["frames"], 4)
        self.assertEqual(set(data["decisions"]), {"strongest", "gated", "half", "guarded"})
        xy = np.loadtxt(self.path / "demo_xy.csv", delimiter=",", skiprows=1)
        curves = np.loadtxt(self.path / "demo.csv", delimiter=",", skiprows=1)
        self.assertTrue((self.path / "demo.png").read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(xy.shape, (4 * 2048, 2))
        expected = []
        for x, y in xy.reshape(4, 2048, 2).transpose(0, 2, 1):
            r = np.correlate(y, x, "full")[2047-32:2047+33]
            expected.append(r / (np.linalg.norm(x) * np.linalg.norm(y)))
        assert_array_equal(curves[:, 0], np.arange(-32, 33))
        for col in curves[:, 1:].T:
            assert_allclose(col, np.mean(expected, axis=0), atol=1e-12)

    def test_demo_silence_exports_null_values(self):
        self.invoke("replay", "silence", "--out", self.path)
        data = json.loads((self.path / "demo.json").read_text())
        self.assertIsNone(data["reference"])
        self.assertIsNone(data["peak"])
        for choice in data["decisions"].values():
            self.assertIsNone(choice["samples"])
            self.assertIsNone(choice["milliseconds"])
            self.assertEqual(choice["status"], "flat_channel")

    def test_report_rejects_incomplete_duplicate_or_corrupted_records(self):
        configure_plots()
        from delayscope.report import load_report_data
        path = self.path / "test.csv"
        rows = []
        for case in SCENARIOS:
            if case.scene != "block_echo":
                continue
            for rule in ("strongest", "guarded"):
                bounds = wilson(10, COUNT)
                rows.append(dict(**case.fields(), policy=rule, accepted=20, total=COUNT, exact=10,
                                 echo_hits=6 if case.gain else None, exact_lo=bounds[0], exact_hi=bounds[1]))
        write_csv(path, rows)
        self.assertEqual(len(load_report_data(path)), len(rows))
        for broken in [rows[:-1], rows + [rows[0]], [dict(rows[0], accepted=0)] + rows[1:],
                       [dict(rows[0], exact_lo=-1)] + rows[1:]]:
            write_csv(path, broken)
            with self.assertRaises(ValueError):
                load_report_data(path)

    def test_audit_rejects_lag_or_reference_tampering_even_at_zero(self):
        case = BY_NAME["noise"]
        seed = case.seeds.start + 32
        meter = Detector(Calibration(2048, 32, .1))
        row = trial(case, seed, [meter])
        data = {k: str(v) if v is not None else "" for k, v in row.items()}
        self.assertEqual(data["strongest"], "0")
        check_trial(case, data, .1)
        for change in [dict(guarded_ms="1"), dict(guarded="33"), dict(reference="-1"),
                       dict(gated_status="weak_peak"), dict(ties="1")]:
            with self.assertRaises(ValueError):
                check_trial(case, dict(data, **change), .1)

    def test_manifest_checks_only_generated_artifacts(self):
        for name in generated_paths():
            path = self.path / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(name.encode())
        write_manifest(self.path)
        (self.path / "other.txt").write_bytes(b"local")
        with contextlib.redirect_stdout(io.StringIO()):
            verify_manifest(self.path)
        (self.path / "figures" / "echo.png").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "echo.png"):
            verify_manifest(self.path)
