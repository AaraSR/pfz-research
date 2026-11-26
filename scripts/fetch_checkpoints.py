"""Download pretrained checkpoints from your Hugging Face repo.

Same as:  python -m pfz fetch-checkpoints [options]
Extra options are passed through, e.g. --set models.st_unet.training.epochs=2
"""
import sys

import _bootstrap  # noqa: F401
from pfz.cli import main

if __name__ == "__main__":
    main(["fetch-checkpoints", *sys.argv[1:]] if "fetch-checkpoints" != "" else sys.argv[1:])
