"""pfz: Potential Fishing Zone (PFZ) prediction in the North Indian Ocean.

Refactored pipeline for the ST-UNet research project (final model) and the
earlier BiLSTM / ConvLSTM experiments that led to it.

Importing ``pfz`` is cheap on purpose: TensorFlow is only imported inside the
model modules, so ``python -m pfz --help`` stays fast.
"""

__version__ = "0.1.0"
