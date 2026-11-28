"""Command line interface:  python -m pfz <command> [options]

    list-models | download | preprocess | prepare | train | evaluate | predict
    fetch-checkpoints | upload-checkpoints | manifest | smoke-test

Every command reads config.yaml; single values can be overridden with
``--set models.st_unet.training.epochs=2`` (repeatable).
"""
import argparse
import sys
import time

from pfz import __version__
from pfz.config import load_config, load_env
from pfz.registry import STATUS_LABEL, get_model_info, list_models, load_model_module


def _common(p, model=False):
    p.add_argument("--config", help="path to config.yaml (default: ./config.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. models.st_unet.training.epochs=2 (repeatable)")
    if model:
        p.add_argument("--model", default="st_unet", help="model name (see list-models); default st_unet")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pfz", description="Potential Fishing Zone prediction, North Indian Ocean "
        "(reproducibility-oriented reimplementation of the ST-UNet research workflow).")
    parser.add_argument("--version", action="version", version=f"pfz {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    p = sub.add_parser("list-models", help="show the available models and their status")
    _common(p)

    p = sub.add_parser("download", help="download raw CMEMS and GFW data (needs credentials, see .env.example)")
    _common(p)
    p.add_argument("--source", choices=["all", "cmems", "gfw"], default="all")
    p.add_argument("--force", action="store_true", help="re-download files that already exist")

    p = sub.add_parser("preprocess", help="raw files -> merged_dataset.nc -> merged_weekly.nc")
    _common(p)
    p.add_argument("--force", action="store_true", help="rebuild even if the output files exist")

    p = sub.add_parser("prepare", help="build the model-specific arrays from merged_weekly.nc")
    _common(p, model=True)

    p = sub.add_parser("train", help="train a model from scratch")
    _common(p, model=True)
    p.add_argument("--run-name", help="name of the output folder (default: run_<timestamp>)")

    p = sub.add_parser("evaluate", help="metrics, tables and maps for a finished run (or a checkpoint)")
    _common(p, model=True)
    p.add_argument("--run-dir", help="run folder (default: latest run of the model)")
    p.add_argument("--checkpoint", help="evaluate this .keras file instead of the run's saved predictions")

    p = sub.add_parser("predict", help="inference with a trained or pretrained checkpoint")
    _common(p, model=True)
    p.add_argument("--checkpoint", help=".keras file (default: checkpoints/<registry file>)")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--run-dir", help="write into this folder (default: new outputs/<model>/infer_<timestamp>)")
    p.add_argument("--evaluate", action="store_true", help="also run the evaluation on the predictions")

    p = sub.add_parser("fetch-checkpoints", help="download pretrained checkpoints from the Hugging Face Hub")
    _common(p)
    p.add_argument("--model", action="append", help="model(s) to fetch (default: all in the registry)")
    p.add_argument("--repo-id", help="Hub repo, e.g. your-name/pfz-checkpoints (no default exists)")
    p.add_argument("--revision")

    p = sub.add_parser("upload-checkpoints", help="upload your local checkpoints to your Hugging Face repo")
    _common(p)
    p.add_argument("--model", action="append", help="model(s) to upload (default: all found)")
    p.add_argument("--repo-id", help="Hub repo to create/use, e.g. your-name/pfz-checkpoints")
    p.add_argument("--from-dir", help="folder holding the .keras files (default: checkpoints/)")
    p.add_argument("--public", action="store_true", help="create the repo as public (default private)")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("manifest", help="(re)write checkpoints/manifest.json from the checkpoints you have")
    _common(p)
    p.add_argument("--model", action="append")
    p.add_argument("--from-dir")

    p = sub.add_parser("smoke-test", help="synthetic-data end-to-end test on CPU (no real data needed)")
    _common(p, model=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--workdir", help="keep results here instead of a temporary folder")
    return parser


def _load(args):
    cfg = load_config(args.config, args.overrides)
    load_env(cfg)
    return cfg


def _model_module(name):
    info = get_model_info(name)
    try:
        return load_model_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == info["module"]:
            raise SystemExit(f"Model '{name}' is listed in the registry but its module "
                             f"({info['module']}) is not part of this repository version.")
        raise


def cmd_list_models(args):
    print(f"{'model':<24}{'status':<24}{'in this repo':<14}description")
    for name, status, summary, implemented in list_models():
        print(f"{name:<24}{STATUS_LABEL[status]:<24}{'yes' if implemented else 'NOT PORTED':<14}{summary}")
    print("\nOnly 'st_unet' is the final model of the paper; the others are preliminary experiments.")
    print("Models marked NOT PORTED are described in docs/legacy_models.md but have no code here yet.")


def cmd_download(args):
    from pfz.data import download

    cfg = _load(args)
    if args.source in ("all", "cmems"):
        download.download_cmems(cfg, force=args.force)
    if args.source in ("all", "gfw"):
        download.download_gfw(cfg, force=args.force)


def cmd_preprocess(args):
    from pfz.data import preprocess

    preprocess.run(_load(args), force=args.force)


def cmd_prepare(args):
    _model_module(args.model).prepare(_load(args))


def cmd_train(args):
    from pfz.utils import make_run_dir

    cfg = _load(args)
    mod = _model_module(args.model)
    run = make_run_dir(cfg, args.model, args.run_name)
    print(f"Run folder: {run}")
    mod.train(cfg, run)
    print(f"\nDone. Evaluate with:  python -m pfz evaluate --model {args.model} --run-dir {run}")


def cmd_evaluate(args):
    from pfz.utils import resolve_run_dir

    cfg = _load(args)
    mod = _model_module(args.model)
    run = resolve_run_dir(cfg, args.model, args.run_dir)
    print(f"Run folder: {run}")
    mod.evaluate(cfg, run, checkpoint=args.checkpoint)


def cmd_predict(args):
    from pfz.hub import resolve_checkpoint
    from pfz.utils import RunDir, make_run_dir, write_run_info

    cfg = _load(args)
    mod = _model_module(args.model)
    ckpt = resolve_checkpoint(cfg, args.model, args.checkpoint)
    run = RunDir(args.run_dir).create() if args.run_dir else make_run_dir(
        cfg, args.model, time.strftime("infer_%Y%m%d_%H%M%S"))
    mod.predict(cfg, run, ckpt, args.split)
    write_run_info(run, cfg, args.model, extra={"checkpoint": str(ckpt), "split": args.split})
    if args.evaluate:
        mod.evaluate(cfg, run)
    print(f"Run folder: {run}")


def cmd_fetch(args):
    from pfz import hub

    hub.fetch_checkpoints(_load(args), models=args.model, repo_id=args.repo_id, revision=args.revision)


def cmd_upload(args):
    from pfz import hub

    hub.upload_checkpoints(_load(args), models=args.model, repo_id=args.repo_id, checkpoints_dir=args.from_dir,
                           private=not args.public, dry_run=args.dry_run)


def cmd_manifest(args):
    from pfz import hub

    hub.write_manifest(_load(args), models=args.model, checkpoints_dir=args.from_dir)


def cmd_smoke(args):
    from pfz import smoke

    smoke.run(model=args.model, config=args.config, workdir=args.workdir, epochs=args.epochs,
              keep=bool(args.workdir))


COMMANDS = {
    "list-models": cmd_list_models, "download": cmd_download, "preprocess": cmd_preprocess,
    "prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate, "predict": cmd_predict,
    "fetch-checkpoints": cmd_fetch, "upload-checkpoints": cmd_upload, "manifest": cmd_manifest,
    "smoke-test": cmd_smoke,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        # Expected user errors (missing files / credentials / bad overrides): short message, no traceback
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
