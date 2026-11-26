"""Download raw CMEMS + Global Fishing Watch data (credentials in .env).

Same as:  python -m pfz download [options]
Extra options are passed through, e.g. --set models.st_unet.training.epochs=2
"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["download", *sys.argv[1:]] if "download" != "" else sys.argv[1:])
