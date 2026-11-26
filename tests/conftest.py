import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

from pfz.config import load_config


@pytest.fixture()
def tiny_cfg(tmp_path, monkeypatch):
    """Config pointing at a temp folder, so tests never touch real data/outputs."""
    monkeypatch.setenv("PFZ_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PFZ_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("PFZ_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    cfg = load_config(None, [f"huggingface.manifest={tmp_path / 'manifest.json'}",   # never touch the real one
                             "models.st_unet.training.epochs=2",
                             "models.st_unet.callbacks.wf1_patience=5"])
    return cfg
