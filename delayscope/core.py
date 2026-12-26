"""Delay estimation. No simulation parameters or ground truth enter this module."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

SAMPLE_RATE = 48_000
MAX_LAG = 32
TIE_RTOL = 1e-12


@dataclass(frozen=True)
class Estimate:
    status: str
    samples: int | None = None
    milliseconds: float | None = None
    margin: float | None = None
    tied_lags: tuple[int, ...] = ()

    @property
    def valid(self):
        return self.status == "ok"


def fft_length(n):
    """Smallest power of two covering all 2*n-1 linear correlation samples."""
    return 1 << (2 * n - 2).bit_length()


def _prepare(x, y, max_lag):
    if not isinstance(max_lag, Integral) or isinstance(max_lag, bool) or max_lag < 0:
        raise ValueError("invalid_window")
    try:
        if np.iscomplexobj(x) or np.iscomplexobj(y):
            raise ValueError
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("invalid_data") from None
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("invalid_shape")
    if x.size != y.size:
        raise ValueError("length_mismatch")
    if not x.size:
        raise ValueError("empty")
    if max_lag >= x.size:
        raise ValueError("invalid_window")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite")
    return x, y, np.arange(-int(max_lag), int(max_lag) + 1)


def _direct(x, y, lags):
    # Only compute the requested lags. At k>0, x starts at 0 and y at k.
    n = x.size
    values = np.empty(lags.size)
    for i, k in enumerate(lags):
        if k < 0:
            values[i] = np.dot(x[-k:], y[:n + k])
        else:
            values[i] = np.dot(x[:n - k], y[k:])
    return values


def _fft(x, y, lags):
    size = fft_length(x.size)
    spectrum = np.conj(np.fft.rfft(x, size)) * np.fft.rfft(y, size)
    # Python's negative indices pick negative lags from the padded array's tail.
    return np.fft.irfft(spectrum, size)[lags]


def correlate_direct(x, y, max_lag=MAX_LAG):
    """Return lags and raw R[k] = sum_n x[n]*y[n+k] over overlapping samples."""
    x, y, lags = _prepare(x, y, max_lag)
    return lags, _direct(x, y, lags)


def correlate_fft(x, y, max_lag=MAX_LAG):
    """Same raw linear correlation via zero-padded real FFTs."""
    x, y, lags = _prepare(x, y, max_lag)
    return lags, _fft(x, y, lags)


def _estimate(kernel, x, y, sample_rate, max_lag):
    if (not isinstance(sample_rate, Real) or isinstance(sample_rate, bool)
            or not np.isfinite(sample_rate) or sample_rate <= 0):
        return Estimate("invalid_rate")
    try:
        x, y, lags = _prepare(x, y, max_lag)
    except ValueError as exc:
        return Estimate(str(exc))
    if np.all(x == x[0]) or np.all(y == y[0]):
        return Estimate("flat_channel")

    # One positive scale per channel prevents overflow and preserves peak order.
    x = x / np.max(np.abs(x))
    y = y / np.max(np.abs(y))
    values = kernel(x, y, lags)
    tol = TIE_RTOL * np.linalg.norm(x) * np.linalg.norm(y)
    peak = values.max()
    if peak <= tol:
        return Estimate("no_positive_peak")
    ties = tuple(int(k) for k in lags[peak - values <= tol])
    winner = min(ties, key=lambda k: (abs(k), k))
    margin = None
    if len(values) > 1:
        runner_up = max(0.0, np.partition(values, -2)[-2])
        margin = 0.0 if len(ties) > 1 else float((peak - runner_up) / peak)
    return Estimate("ok", winner, 1000.0 * winner / sample_rate, margin, ties)


def estimate_direct(x, y, sample_rate=SAMPLE_RATE, max_lag=MAX_LAG):
    """Estimate delay by searching a limited set of dot products."""
    return _estimate(_direct, x, y, sample_rate, max_lag)


def estimate_fft(x, y, sample_rate=SAMPLE_RATE, max_lag=MAX_LAG):
    """Estimate delay by searching the same lags in a linear FFT correlation."""
    return _estimate(_fft, x, y, sample_rate, max_lag)
