"""Load config.yaml and resolve paths / credentials.

Everything configurable lives in one file, ``config.yaml`` at the repo root.
Three environment variables can redirect the big directories (handy on Colab
where you want data and outputs on Google Drive):

    PFZ_DATA_DIR        -> paths.data_dir
    PFZ_OUTPUT_DIR      -> paths.outputs_dir
    PFZ_CHECKPOINT_DIR  -> paths.checkpoints_dir
"""
import copy
import os
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # <repo>/src/pfz/config.py -> <repo>


def find_config_file(path=None):
    """Return the config.yaml to use: explicit path > $PFZ_CONFIG > ./config.yaml > repo root."""
    if path:
        return Path(path).expanduser().resolve()
    if os.environ.get("PFZ_CONFIG"):
        return Path(os.environ["PFZ_CONFIG"]).expanduser().resolve()
    for candidate in (Path.cwd() / "config.yaml", PACKAGE_ROOT / "config.yaml"):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("config.yaml not found. Run from the repository root or pass --config.")


def _set_dotted(cfg, dotted_key, value):
    parts = dotted_key.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def apply_overrides(cfg, overrides):
    """Apply ``["models.st_unet.training.epochs=2", ...]`` on top of the loaded config."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        _set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(path=None, overrides=None):
    """Read config.yaml into a plain nested dict and remember where the repo root is."""
    cfg_file = find_config_file(path)
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_file"] = str(cfg_file)
    cfg["_root"] = str(cfg_file.parent)
    apply_overrides(cfg, overrides)
    return cfg


def get_paths(cfg):
    """Resolve the directories from the config (env vars win over config.yaml)."""
    root = Path(cfg["_root"])

    def resolve(env_name, key):
        value = os.environ.get(env_name) or cfg["paths"][key]
        p = Path(value).expanduser()
        return p if p.is_absolute() else (root / p)

    data = resolve("PFZ_DATA_DIR", "data_dir")
    return {
        "root": root,
        "data": data,
        "raw": data / cfg["paths"].get("raw_subdir", "raw"),
        "processed": data / cfg["paths"].get("processed_subdir", "processed"),
        "outputs": resolve("PFZ_OUTPUT_DIR", "outputs_dir"),
        "checkpoints": resolve("PFZ_CHECKPOINT_DIR", "checkpoints_dir"),
    }


def model_cfg(cfg, name):
    """Return the ``models.<name>`` block (a deep copy, so callers may edit it)."""
    try:
        return copy.deepcopy(cfg["models"][name])
    except KeyError as exc:
        raise KeyError(f"No models.{name} section in config.yaml") from exc


# --------------------------------------------------------------------------
# Credentials (.env)
# --------------------------------------------------------------------------
def load_env(cfg=None):
    """Load ``.env`` from the repo root into os.environ (existing variables win)."""
    root = Path(cfg["_root"]) if cfg else PACKAGE_ROOT
    env_file = root / ".env"
    if not env_file.exists():
        return False
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
        return True
    except ImportError:
        pass
    # Tiny fallback parser so python-dotenv stays optional.
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    return True


def copernicus_credentials():
    """(username, password) for Copernicus Marine, or (None, None) to use the toolbox's own login."""
    user = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME") or os.environ.get("COPERNICUS_USERNAME")
    pwd = os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD") or os.environ.get("COPERNICUS_PASSWORD")
    return user, pwd


def gfw_api_key():
    key = os.environ.get("GFW_API_KEY")
    if not key:
        raise RuntimeError("GFW_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return key
