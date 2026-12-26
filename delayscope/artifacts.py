"""Verify the exact files produced by a single run, excluding its open log."""

import hashlib
from pathlib import Path

from .scenarios import SCENARIOS

EXAMPLES = ("waveforms", "tone", "echo", "failure")
FIGURES = EXAMPLES + ("noise", "timing", "selection", "rejection", "averaging", "transition")
MANIFEST = "checksums.sha256"


def generated_paths():
    """An explicit allowlist keeps unrelated files out of a run's manifest."""
    paths = ["trials.csv", "summary.csv", "benchmark.csv", "timings.csv", "calibration.csv",
             "policies.csv", "thresholds.csv", "run.json", "pdf/DelayScope.pdf"]
    paths.extend(f"decisions/{name}.csv" for name in {case.scene for case in SCENARIOS})
    paths.extend(f"figures/{name}.png" for name in FIGURES)
    for name in EXAMPLES:
        paths.extend((f"figures/{name}.csv", f"figures/{name}_xy.csv"))
    return sorted(paths)


def checksums(out: Path):
    for name in generated_paths():
        digest = hashlib.sha256()
        with (out / name).open("rb") as file:
            for chunk in iter(lambda: file.read(256 * 1024), b""):
                digest.update(chunk)
        yield f"{digest.hexdigest()}  {name}"


def write_manifest(out: Path):
    (out / MANIFEST).write_text("\n".join(checksums(out)) + "\n", encoding="ascii", newline="\n")


def verify_manifest(out: Path):
    lines = (out / MANIFEST).read_text(encoding="ascii").splitlines()
    if len(lines) != len(generated_paths()):
        raise ValueError("Wrong number of files in checksum manifest")
    for saved, computed in zip(lines, checksums(out), strict=True):
        if saved != computed:
            raise ValueError("File checksum mismatch for " + computed.split("  ", 1)[1])
    print(f"Verified {len(lines)} file checksums.")
