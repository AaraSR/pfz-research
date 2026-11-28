"""Pretrained checkpoints on the Hugging Face Hub.

Nothing is hosted for you: create your own model repository, upload your checkpoints
with ``python -m pfz upload-checkpoints`` and put its id into ``config.yaml``
(``huggingface.repo_id``) or pass ``--repo-id``. Until then ``repo_id`` stays empty and
``fetch-checkpoints`` tells you so instead of guessing.

Layout inside the Hub repo (and inside ``checkpoints/`` locally) follows the registry:

    st_unet/st_unet.keras
    weekly/pfz_lstm_weekly_c0.keras
    ...

``checkpoints/manifest.json`` lists the expected files per model. Size and SHA-256 are
filled in by ``python -m pfz manifest`` from the files you actually have.
"""
import hashlib
import json
import os
from pathlib import Path

from pfz.config import get_paths, load_env
from pfz.registry import MODELS, get_model_info, is_implemented

MANIFEST_NOTE = ("Expected checkpoint files per model. sha256 / size_bytes are null until you run "
                 "`python -m pfz manifest` on your own checkpoints. No file has been uploaded by this repository.")


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def manifest_path(cfg):
    p = Path(cfg["huggingface"]["manifest"])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def build_manifest(cfg, models=None, checkpoints_dir=None):
    """Manifest dict from the registry; hashes are filled for files found in ``checkpoints_dir``."""
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir else get_paths(cfg)["checkpoints"]
    names = models or list(MODELS)
    entries = []
    for name in names:
        info = get_model_info(name)
        for rel in info["checkpoints"]:
            f = ckpt_dir / rel
            found = f.exists()
            entries.append({
                "model": name, "status": info["status"], "implemented_in_repo": is_implemented(name), "file": rel,
                "sha256": sha256_of(f) if found else None,
                "size_bytes": f.stat().st_size if found else None,
            })
    return {"note": MANIFEST_NOTE, "repo_id": cfg["huggingface"].get("repo_id"),
            "revision": cfg["huggingface"].get("revision", "main"), "files": entries}


def write_manifest(cfg, models=None, checkpoints_dir=None):
    manifest = build_manifest(cfg, models, checkpoints_dir)
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    have = sum(e["sha256"] is not None for e in manifest["files"])
    print(f"Wrote {path}  ({have} of {len(manifest['files'])} listed files present locally)")
    return manifest


def _require_repo_id(cfg, repo_id):
    repo_id = repo_id or cfg["huggingface"].get("repo_id")
    if not repo_id:
        raise ValueError(
            "No Hugging Face repo id. Create a model repo on huggingface.co, then pass --repo-id "
            "user/name or set huggingface.repo_id in config.yaml. (No repo id is bundled on purpose.)")
    return repo_id


def _wanted_files(models):
    names = models or list(MODELS)
    return [(n, rel) for n in names for rel in get_model_info(n)["checkpoints"]]


def fetch_checkpoints(cfg, models=None, repo_id=None, revision=None, token=None):
    """Download the checkpoints of ``models`` into ``checkpoints/`` (skips files already present)."""
    load_env(cfg)
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    repo_id = _require_repo_id(cfg, repo_id)
    revision = revision or cfg["huggingface"].get("revision", "main")
    token = token or os.environ.get("HF_TOKEN") or None
    dest = get_paths(cfg)["checkpoints"]
    got, missing = [], []
    for name, rel in _wanted_files(models):
        target = dest / rel
        if target.exists():
            print(f"  have {rel}")
            got.append(target)
            continue
        try:
            local = hf_hub_download(repo_id=repo_id, filename=rel, revision=revision, token=token,
                                    repo_type=cfg["huggingface"].get("repo_type", "model"),
                                    local_dir=str(dest))
            print(f"  downloaded {rel}")
            got.append(Path(local))
        except EntryNotFoundError:
            print(f"  NOT in {repo_id}: {rel}")
            missing.append(rel)
    verify_against_manifest(cfg, dest)
    if missing:
        print(f"{len(missing)} file(s) not available in the repo (the registry lists every file the "
              "original experiments produced; you only need the ones you uploaded).")
    return got, missing


def upload_checkpoints(cfg, models=None, repo_id=None, checkpoints_dir=None, private=True, token=None,
                       dry_run=False):
    """Upload the checkpoints found locally (plus manifest.json and a README stub) to your Hub repo."""
    load_env(cfg)
    repo_id = _require_repo_id(cfg, repo_id)
    src = Path(checkpoints_dir) if checkpoints_dir else get_paths(cfg)["checkpoints"]
    files = [(rel, src / rel) for _, rel in _wanted_files(models) if (src / rel).exists()]
    if not files:
        raise FileNotFoundError(f"None of the expected checkpoint files were found in {src}. "
                                "See `python -m pfz list-models` for the file names.")
    manifest = write_manifest(cfg, models, src)
    print(f"Will upload {len(files)} checkpoint(s) from {src} to {repo_id}")
    for rel, _ in files:
        print(f"  {rel}")
    if dry_run:
        print("--dry-run: nothing uploaded.")
        return manifest
    from huggingface_hub import HfApi

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set (a write token from huggingface.co/settings/tokens).")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=cfg["huggingface"].get("repo_type", "model"), private=private,
                    exist_ok=True)
    for rel, path in files:
        api.upload_file(path_or_fileobj=str(path), path_in_repo=rel, repo_id=repo_id,
                        repo_type=cfg["huggingface"].get("repo_type", "model"))
        print(f"  uploaded {rel}")
    api.upload_file(path_or_fileobj=str(manifest_path(cfg)), path_in_repo="manifest.json", repo_id=repo_id,
                    repo_type=cfg["huggingface"].get("repo_type", "model"))
    print(f"Done. Repo: https://huggingface.co/{repo_id}  (private={private})")
    return manifest


def verify_against_manifest(cfg, checkpoints_dir=None):
    """Compare local files with the sha256 values in manifest.json (when they are filled in)."""
    path = manifest_path(cfg)
    if not path.exists():
        return []
    ckpt_dir = Path(checkpoints_dir) if checkpoints_dir else get_paths(cfg)["checkpoints"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    bad = []
    for e in manifest.get("files", []):
        f = ckpt_dir / e["file"]
        if e.get("sha256") and f.exists() and sha256_of(f) != e["sha256"]:
            bad.append(e["file"])
            print(f"  WARNING: sha256 mismatch for {e['file']}")
    return bad


def resolve_checkpoint(cfg, model, explicit=None):
    """Path of the checkpoint to use for inference: --checkpoint, else checkpoints/<registry file>."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    first = get_model_info(model)["checkpoints"][0]
    p = get_paths(cfg)["checkpoints"] / first
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Put your checkpoint there, pass --checkpoint, or run "
            f"`python -m pfz fetch-checkpoints --model {model} --repo-id <your/repo>`.")
    return p
