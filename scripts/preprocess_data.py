"""Raw files -> merged_dataset.nc -> merged_weekly.nc.

Same as:  python -m pfz preprocess [options]
Extra options are passed through, e.g. --set models.st_unet.training.epochs=2
"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["preprocess", *sys.argv[1:]] if "preprocess" != "" else sys.argv[1:])
