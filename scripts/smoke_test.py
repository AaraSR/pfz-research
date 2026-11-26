"""End-to-end CPU test on synthetic data (no real data needed).

Same as:  python -m pfz smoke-test [options]
Extra options are passed through, e.g. --set models.st_unet.training.epochs=2
"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["smoke-test", *sys.argv[1:]] if "smoke-test" != "" else sys.argv[1:])
