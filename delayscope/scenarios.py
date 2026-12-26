"""Predefined follow-up scenarios, deliberately separate from the v1 controls."""

from dataclasses import dataclass

import numpy as np

from .core import MAX_LAG
from .signals import FRAME, block, independent_noise, recording_block
from .study import COUNT, SNR_LEVELS

# None means no added noise. Each signed lag receives eight samples per SNR.
START = 50_000
HOLDOUT = range(START, START + COUNT)
DENSE_SNR = tuple(range(-16, -5)) + SNR_LEVELS[1:]
ECHO_SNR = (None, 0, -5, -10)
ECHO_GAINS = (0., 0.5, 1., 1.5, 2.5)
SWEEP_GAINS = (0.95, 0.98, 0.99, 1., 1.0025, 1.005, 1.0075, 1.01,
               1.0125, 1.015, 1.02, 1.05)
GAPS = (4, 8, 16, 24)
NEGATIVES = ("unrelated", "colored", "silence", "outside")
BLOCK_SEEDS = range(60_000, 60_000 + COUNT)
BACKGROUND_SEEDS = range(70_000, 70_000 + COUNT)
FRAME_COUNTS = (1, 4, 8)


@dataclass(frozen=True)
class Scenario:
    scene: str
    db: int | None = None
    gain: float | None = None
    gap: int | None = None
    frames: int = 1

    @property
    def is_block(self):
        return self.scene.startswith("block_")

    @property
    def source(self):
        return self.scene.removeprefix("block_").removeprefix("background_")

    @property
    def seeds(self):
        if self.scene.startswith("background_"):
            return BACKGROUND_SEEDS
        return BLOCK_SEEDS if self.is_block else HOLDOUT

    @property
    def name(self):
        """Stable CLI label, also a unique grouping key for CSV files."""
        parts = [self.scene]
        if self.db is not None:
            parts.append(f"{self.db}dB")
        if self.gain is not None:
            parts.append(f"g{self.gain:g}")
        if self.gap is not None:
            parts.append(f"d{self.gap}")
        if self.is_block:
            parts.append(f"k{self.frames}")
        return "_".join(parts)

    def fields(self):
        return dict(case=self.name, scene=self.scene, snr_db="clean" if self.db is None else self.db,
                    echo_gain=self.gain, gap=self.gap, frames=self.frames)

    def paths(self, seed):
        """Return the reference and the second path, never passed to a detector."""
        i = seed - self.seeds.start
        if self.source in ("silence", "unrelated", "colored"):
            return None, None
        if self.scene == "outside":
            return (42 if i % 2 == 0 else -42), None
        if self.scene == "sweep":
            return 6, 22
        if self.source == "echo":
            first = i % 17
            return first, first + 16 if self.gain else None
        if self.scene == "spacing":
            first = i % 33 - 24
            return first, first + self.gap
        return i % (2 * MAX_LAG + 1) - MAX_LAG, None

    def pair(self, seed):
        if self.scene == "silence":
            return np.zeros(FRAME), np.zeros(FRAME)
        if self.source in ("unrelated", "colored"):
            return block(lambda s, _: independent_noise(s, colored=self.source == "colored"),
                         seed, self.frames)
        d, echo = self.paths(seed)
        return recording_block(seed, d, frames=self.frames, snr_db=self.db,
                               tone=self.source == "tone", echo_gain=self.gain or 0.,
                               echo_delay=echo if echo is not None else 0,
                               dropout=self.source == "dropout", colored=self.source == "signal")


SCENARIOS = (
    [Scenario("noise", db) for db in DENSE_SNR]
    + [Scenario("dropout", db) for db in SNR_LEVELS]
    + [Scenario("echo", db, gain, 16) for db in ECHO_SNR for gain in ECHO_GAINS]
    + [Scenario("sweep", None, gain, 16) for gain in SWEEP_GAINS]
    + [Scenario("spacing", -5, 1.5, gap) for gap in GAPS]
    + [Scenario("tone", db) for db in (None, 10)]
    + [Scenario(scene) for scene in NEGATIVES]
)
for count in FRAME_COUNTS:
    SCENARIOS.extend([
        Scenario("block_echo", -10, 0., 16, count),
        Scenario("block_echo", -10, 1.5, 16, count),
        Scenario("block_noise", -10, frames=count),
        Scenario("block_dropout", -10, frames=count),
        Scenario("block_unrelated", frames=count),
        Scenario("block_colored", frames=count),
    ])
# A fresh seed group quantifies the cost of a mismatched noise calibration.
SCENARIOS.extend([Scenario("background_unrelated"), Scenario("background_colored")])
SCENARIOS.extend(Scenario("background_signal", db) for db in (-10, -5, 0))
BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}
