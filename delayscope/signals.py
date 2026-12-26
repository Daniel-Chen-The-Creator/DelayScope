"""Paired synthetic recordings, generated independently of the estimators."""

from numbers import Integral

import numpy as np

from .core import SAMPLE_RATE

FRAME = 2048
SEED_STEP = 1_000_000
TONE_HZ = 4000


def shift(x, delay):
    """y[n] = x[n-delay], zero outside the frame, including for |delay| >= N."""
    if not isinstance(delay, Integral) or isinstance(delay, bool):
        raise ValueError("delay must be an integer")
    delay = int(delay)
    y = np.zeros_like(x)
    if abs(delay) < len(x):
        start = max(0, delay)
        stop = min(len(x), len(x) + delay)
        y[start:stop] = x[start - delay:stop - delay]
    return y


def _noise(rng, length, colored):
    if not colored:
        return rng.standard_normal(length)
    # Use extra samples to avoid zero-filled filter transients.
    return np.convolve(rng.standard_normal(length + 7), np.ones(8) / 8, mode="valid")


def add_noise(clean, snr_db, rng, *, colored=False):
    """Scale an independent Gaussian draw to an exact finite-frame RMS ratio."""
    if snr_db is None:
        return clean.copy()
    noise = _noise(rng, len(clean), colored)
    ratio = np.linalg.norm(clean) / np.linalg.norm(noise) * 10.0 ** (-snr_db / 20)
    return clean + ratio * noise


def recording(seed, delay, *, length=FRAME, snr_db=None, tone=False,
              echo_gain=0.0, echo_delay=22, dropout=False, colored=False):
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
    x = add_noise(x, snr_db, nx, colored=colored)
    y = add_noise(y, snr_db, ny, colored=colored)
    if dropout:
        # A centered 90% blackout, after the noise has entered the recording.
        keep = length // 20
        y[keep:length - keep] = 0.0
    return x, y


def independent_noise(seed, length=FRAME, *, colored=False):
    """Two independent Gaussian sources, optionally smoothed by an 8-point mean."""
    rng = np.random.default_rng(seed)
    return _noise(rng, length, colored), _noise(rng, length, colored)


def block(draw, seed, frames):
    """K=1 returns two vectors. Larger K uses matched prefixes of independent draws."""
    if not isinstance(frames, Integral) or isinstance(frames, bool) or frames < 1:
        raise ValueError("frames must be a positive integer")
    if frames == 1:
        return draw(seed, 0)
    pairs = [draw(seed + SEED_STEP * i, i) for i in range(frames)]
    return tuple(np.stack(channel) for channel in zip(*pairs, strict=True))


def recording_block(seed, delay, *, frames=1, drift=0, echo_delay=22, **options):
    """Move both paths in equal integer steps, keeping their separation fixed."""
    if not isinstance(drift, Integral) or isinstance(drift, bool):
        raise ValueError("drift must be an integer")

    def draw(frame_seed, i):
        delta = i * int(drift)
        return recording(frame_seed, delay + delta, echo_delay=echo_delay + delta, **options)

    return block(draw, seed, frames)
