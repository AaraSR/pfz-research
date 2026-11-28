"""Small helpers shared by all models: seeds, run folders, JSON/YAML saving."""
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from pfz.config import get_paths


def set_seed(seed):
    """Seed numpy / python / TensorFlow. ``None`` means 'do not seed' (what the notebooks did)."""
    if seed is None:
        return
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(int(seed))
    except ImportError:
        pass


def to_jsonable(obj):
    """Make numpy scalars / arrays JSON serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2)
    return path


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_jsonable(obj), f, sort_keys=False)
    return path


def history_to_dict(history):
    """Keras History -> {metric: [float, ...]} (same layout the notebooks saved as history*.json)."""
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


class RunDir:
    """One training/evaluation run: ``outputs/<model>/<run_name>/``.

    checkpoints/  trained weights (.keras)
    metrics/      CSV / JSON evaluation results
    predictions/  .npz / .npy prediction arrays
    figures/      PFZ maps and comparison plots
    history.json, config_snapshot.yaml, run_info.json at the top level
    """

    def __init__(self, path):
        self.path = Path(path)
        self.checkpoints = self.path / "checkpoints"
        self.metrics = self.path / "metrics"
        self.predictions = self.path / "predictions"
        self.figures = self.path / "figures"

    def create(self):
        for d in (self.checkpoints, self.metrics, self.predictions, self.figures):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def __str__(self):
        return str(self.path)


def make_run_dir(cfg, model, run_name=None):
    """Create ``outputs/<model>/<run_name>`` (default run name is a timestamp)."""
    run_name = run_name or time.strftime("run_%Y%m%d_%H%M%S")
    return RunDir(get_paths(cfg)["outputs"] / model / run_name).create()


def latest_run_dir(cfg, model):
    """Most recently modified run folder for a model, or None."""
    base = get_paths(cfg)["outputs"] / model
    if not base.exists():
        return None
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        return None
    return RunDir(max(runs, key=lambda p: p.stat().st_mtime))


def resolve_run_dir(cfg, model, run_dir=None):
    """Use an explicit run folder if given, otherwise the latest one for this model."""
    if run_dir:
        return RunDir(run_dir).create()
    latest = latest_run_dir(cfg, model)
    if latest is None:
        raise FileNotFoundError(f"No run folder for model '{model}' yet. Train first or pass --run-dir.")
    return latest


def write_run_info(run, cfg, model, extra=None):
    """Snapshot the config and environment next to the results so a run can be traced later."""
    snapshot = {k: v for k, v in cfg.items() if not k.startswith("_")}
    save_yaml(snapshot, run.path / "config_snapshot.yaml")
    info = {
        "model": model,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config_file": cfg.get("_config_file"),
    }
    try:
        import tensorflow as tf

        info["tensorflow"] = tf.__version__
        info["gpus"] = [g.name for g in tf.config.list_physical_devices("GPU")]
    except ImportError:
        pass
    if extra:
        info.update(extra)
    save_json(info, run.path / "run_info.json")
    return info


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def limit_tf_memory_growth():
    """Let TensorFlow grow GPU memory instead of grabbing it all (nice on shared Colab GPUs)."""
    try:
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:  # noqa: BLE001 - purely cosmetic
        pass


def env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
