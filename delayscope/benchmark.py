"""Measure public correlation functions, including validation and lag selection."""

import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .core import MAX_LAG, correlate_direct, correlate_fft, fft_length
from .signals import recording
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


def run_benchmark(out):
    out.mkdir(parents=True, exist_ok=True)
    timings, summary = [], []
    funcs = (("direct", correlate_direct), ("fft", correlate_fft))
    for n in LENGTHS:
        x, y = recording(27, 12, length=n)
        np.testing.assert_allclose(correlate_direct(x, y)[1], correlate_fft(x, y)[1],
                                   atol=1e-9, rtol=1e-12)
        for _, fn in funcs:
            for _ in range(WARMUP):
                fn(x, y)
        values = {name: [] for name, _ in funcs}
        common = dict(length=n, lag_count=2 * MAX_LAG + 1, fft_length=fft_length(n))
        for i in range(REPEATS):
            for name, fn in (funcs if i % 2 == 0 else funcs[::-1]):
                start = perf_counter_ns()
                for _ in range(BATCH):
                    fn(x, y)
                elapsed = perf_counter_ns() - start
                values[name].append(elapsed / (BATCH * 1000))
                timings.append(dict(**common, method=name, repeat=i, calls=BATCH,
                                    elapsed_ns=elapsed))
        summary.append(dict(**common, warmup=WARMUP, batches=REPEATS, calls_per_batch=BATCH,
                            direct_us=median(values["direct"]), fft_us=median(values["fft"])))
    write_csv(out / "timings.csv", timings)
    write_csv(out / "benchmark.csv", summary)
    return summary
