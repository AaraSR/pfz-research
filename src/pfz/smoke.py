"""CPU smoke test on synthetic data: raw files -> preprocess -> train -> evaluate -> predict.

This only proves that the code runs end to end. The data is random, so the metrics mean nothing.
"""
import os
import tempfile
from pathlib import Path

from pfz.config import get_paths, load_config
from pfz.data.download import raw_file_names
from pfz.data.synthetic import make_synthetic_raw
from pfz.registry import get_model_info, load_model_module
from pfz.utils import make_run_dir


def run(model="st_unet", config=None, workdir=None, epochs=2, keep=False):
    """Run the whole pipeline on a tiny synthetic grid in a temporary folder."""
    import shutil

    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="pfz_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    saved = {k: os.environ.get(k) for k in ("PFZ_DATA_DIR", "PFZ_OUTPUT_DIR", "PFZ_CHECKPOINT_DIR")}
    os.environ.update(PFZ_DATA_DIR=str(work / "data"), PFZ_OUTPUT_DIR=str(work / "outputs"),
                      PFZ_CHECKPOINT_DIR=str(work / "checkpoints"))
    try:
        get_model_info(model)
        overrides = []
        if model == "st_unet":
            overrides += [f"models.st_unet.training.epochs={epochs}", "models.st_unet.callbacks.wf1_patience=5"]
        cfg = load_config(config, overrides)
        paths, names = get_paths(cfg), raw_file_names(cfg)

        print("== 1/5 synthetic raw files (16 x 20 grid, 150 days) ==")
        make_synthetic_raw(paths["raw"], n_days=150, n_lat=16, n_lon=20, with_ph=True,
                           bgc_name=names["bgc"], chl_name=names["chl"], phy_name=names["phy"],
                           gfw_name=names["gfw"])
        print("== 2/5 preprocess ==")
        from pfz.data import preprocess
        preprocess.run(cfg)

        mod = load_model_module(model)
        print(f"== 3/5 prepare + train ({model}) ==")
        mod.prepare(cfg)
        run_dir = make_run_dir(cfg, model, "smoke_test")
        mod.train(cfg, run_dir)
        print("== 4/5 evaluate ==")
        mod.evaluate(cfg, run_dir)
        print("== 5/5 inference from the saved checkpoint ==")
        ckpt = next(iter(sorted(run_dir.checkpoints.glob("*.keras"))), None)
        infer_dir = make_run_dir(cfg, model, "smoke_test_infer")
        mod.predict(cfg, infer_dir, ckpt, "test")
        n_files = sum(1 for p in run_dir.path.rglob("*") if p.is_file())
        print(f"\nSMOKE TEST PASSED ({model}): {n_files} files written to {run_dir.path}")
        print("Synthetic data - metrics are meaningless.")
        return run_dir.path
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if not keep and not workdir:
            shutil.rmtree(work, ignore_errors=True)
