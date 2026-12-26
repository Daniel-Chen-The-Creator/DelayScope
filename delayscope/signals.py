"""Paired synthetic recordings, generated independently of the estimators."""

from numbers import Integral

import numpy as np

from .core import SAMPLE_RATE

FRAME = 2048
TONE_HZ = 4000


def shift(x, delay):
    """y[n] = x[n-delay], zero outside the frame, including for |delay| >= N."""
    if not isinstance(delay, Integral):
        raise ValueError("delay must be an integer")
    y = np.zeros_like(x)
    if abs(delay) < len(x):
        start = max(0, delay)
        stop = min(len(x), len(x) + delay)
        y[start:stop] = x[start - delay:stop - delay]
    return y


def add_noise(clean, snr_db, rng):
    """Scale an independent Gaussian draw to an exact finite-frame RMS ratio."""
    if snr_db is None:
        return clean.copy()
    noise = rng.standard_normal(len(clean))
    ratio = np.linalg.norm(clean) / np.linalg.norm(noise) * 10.0 ** (-snr_db / 20)
    return clean + ratio * noise


def recording(seed, delay, *, length=FRAME, snr_db=None, tone=False,
              echo_gain=0.0, echo_delay=22, dropout=False):
    """Generate a source, two independently noisy channels and optional y dropout."""
    source, nx, ny = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    if tone:
        phase = source.uniform(0, 2 * np.pi)
        x = np.sin(2 * np.pi * TONE_HZ * np.arange(length) / SAMPLE_RATE + phase)
    else:
        x = source.standard_normal(length)
    y = shift(x, delay)
    if echo_gain:
        y += echo_gain * shift(x, echo_delay)
    x, y = add_noise(x, snr_db, nx), add_noise(y, snr_db, ny)
    if dropout:
        # A centered 90% blackout, after the noise has entered the recording.
        keep = length // 20
        y[keep:length - keep] = 0.0
    return x, y
