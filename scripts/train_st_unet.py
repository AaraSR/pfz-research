"""Train the 'st_unet' model.   Same as:  python -m pfz train --model st_unet [options]"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["train", "--model", "st_unet", *sys.argv[1:]])
