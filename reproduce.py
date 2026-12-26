"""Run tests, experiments and an independent output check. Save subprocess status."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("scratch/replay"))
    parser.add_argument("--full", action="store_true",
                        help="also check every follow-up choice against a separate implementation")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    steps = [
        ["-m", "unittest", "discover", "-v"],
        ["-m", "delayscope", "run", "--out", str(out)],
        ["-m", "delayscope.audit", str(out)],
    ]
    if args.full:
        steps[-1].append("--full")
    with (out / "run.log").open("w", encoding="utf-8") as log:
        def record(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        record("Python " + sys.version.split()[0] + " | requesting one numerical thread")
        for step in steps:
            record("$ " + shlex.join(["python3"] + step))
            with subprocess.Popen([sys.executable] + step, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, env=env, text=True) as job:
                for line in job.stdout:
                    record(line.rstrip())
            record(f"exit={job.returncode}")
            if job.returncode:
                return job.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
