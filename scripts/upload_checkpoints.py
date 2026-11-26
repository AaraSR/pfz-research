"""Upload local checkpoints to your Hugging Face repo.

Same as:  python -m pfz upload-checkpoints [options]
Extra options are passed through, e.g. --set models.st_unet.training.epochs=2
"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["upload-checkpoints", *sys.argv[1:]] if "upload-checkpoints" != "" else sys.argv[1:])
