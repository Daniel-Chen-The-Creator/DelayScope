"""Measure public correlation functions, including validation and lag selection."""

import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .core import MAX_LAG, correlate_direct, correlate_fast, correlate_fft, fft_length
from .signals import FRAME, recording
from .study import write_csv

LENGTHS = (128, 512, 1024, 2048, 3000, 4096, 8192, 16384, 32768)
WARMUP, REPEATS, BATCH = 8, 31, 10


def cpu_name():
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def machine():
    return dict(cpu=cpu_name(), platform=platform.platform(), arch=platform.machine(),
                system=platform.system(), python=platform.python_version(),
                numpy=np.__version__, thread_env={k: os.environ.get(k) for k in (
                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")})


WINDOWS = (8, MAX_LAG, 128, 512, 1024)
BACKENDS = {"direct": correlate_direct, "fft": correlate_fft, "fast": correlate_fast}
CASES = [(n, MAX_LAG) for n in LENGTHS] + [(FRAME, w) for w in WINDOWS if w != MAX_LAG]


def run_benchmark(out):
    """Compare all implementations with identical validation, input and lag selection."""
    out.mkdir(parents=True, exist_ok=True)
    timings, summary = [], []
    funcs = list(BACKENDS.items())
    for n, w in CASES:
        x, y = recording(27, min(12, w), length=n)
        expected = correlate_direct(x, y, w)[1]
        for _, fn in funcs:
            np.testing.assert_allclose(fn(x, y, w)[1], expected, atol=1e-9, rtol=1e-12)
            for _ in range(WARMUP):
                fn(x, y, w)
        values = {name: [] for name in BACKENDS}
        common = dict(length=n, max_lag=w, lag_count=2 * w + 1, fft_length=fft_length(n))
        for i in range(REPEATS):
            offset = i % len(funcs)
            for order, (name, fn) in enumerate(funcs[offset:] + funcs[:offset]):
                start = perf_counter_ns()
                for _ in range(BATCH):
                    fn(x, y, w)
                elapsed = perf_counter_ns() - start
                values[name].append(elapsed / (BATCH * 1000))
                timings.append(dict(**common, method=name, repeat=i, position=order,
                                    calls=BATCH, elapsed_ns=elapsed))
        row = dict(**common, warmup=WARMUP, batches=REPEATS, calls_per_batch=BATCH)
        for name, times in values.items():
            row[name + "_us"] = median(times)
            row[name + "_q25_us"], row[name + "_q75_us"] = np.percentile(times, [25, 75])
        summary.append(row)
    write_csv(out / "timings.csv", timings)
    write_csv(out / "benchmark.csv", summary)
    return summary
