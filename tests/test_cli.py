"""CLI commands run one by one (as a user would), plus the Hugging Face helpers with mocks."""
import json
import sys
import types

import pytest

from pfz import hub
from pfz.cli import main
from pfz.config import get_paths
from pfz.data.download import raw_file_names
from pfz.data.synthetic import make_synthetic_raw


def test_help_for_every_command(capsys):
    from pfz.cli import COMMANDS

    for cmd in COMMANDS:
        with pytest.raises(SystemExit) as e:
            main([cmd, "--help"])
        assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_list_models(capsys):
    main(["list-models"])
    out = capsys.readouterr().out
    assert "st_unet" in out and "FINAL" in out



def test_missing_data_is_a_clean_error(tiny_cfg, capsys):
    with pytest.raises(SystemExit) as e:
        main(["prepare", "--model", "st_unet"])
    assert e.value.code == 1
    assert "Run `python -m pfz preprocess` first" in capsys.readouterr().err


def test_cli_pipeline_step_by_step(tiny_cfg, capsys):
    paths, names = get_paths(tiny_cfg), raw_file_names(tiny_cfg)
    make_synthetic_raw(paths["raw"], n_days=150, with_ph=True, bgc_name=names["bgc"], chl_name=names["chl"],
                       phy_name=names["phy"], gfw_name=names["gfw"])
    sets = ["--set", "models.st_unet.training.epochs=1"]
    main(["preprocess"])
    assert (paths["processed"] / "merged_weekly.nc").exists()
    main(["prepare", "--model", "st_unet"])
    assert (paths["processed"] / "st_unet" / "sequences.npz").exists()
    main(["train", "--model", "st_unet", "--run-name", "cli_run", *sets])
    run = paths["outputs"] / "st_unet" / "cli_run"
    assert (run / "checkpoints" / "st_unet.keras").exists()
    main(["evaluate", "--model", "st_unet"])                       # latest run
    assert (run / "metrics" / "metrics_summary.json").exists()
    ckpt = run / "checkpoints" / "st_unet_evaluated.keras"
    main(["predict", "--model", "st_unet", "--checkpoint", str(ckpt), "--evaluate"])
    infer = [p for p in (paths["outputs"] / "st_unet").iterdir() if p.name.startswith("infer_")]
    assert len(infer) == 1 and (infer[0] / "metrics" / "metrics_summary.json").exists()
    assert (infer[0] / "run_info.json").exists()


def test_predict_without_any_checkpoint_explains_what_to_do(tiny_cfg, capsys):
    with pytest.raises(SystemExit):
        main(["predict", "--model", "st_unet"])
    assert "fetch-checkpoints" in capsys.readouterr().err


# ------------------------------------------------------------------ Hugging Face helpers
def test_manifest_has_no_invented_repo_and_no_hashes(tiny_cfg):
    m = hub.build_manifest(tiny_cfg)
    assert m["repo_id"] is "AaraSR/pfz-research"
    assert all(e["sha256"] is None for e in m["files"])
    assert any(e["file"] == "st_unet/st_unet.keras" for e in m["files"])


def test_manifest_hashes_local_files(tiny_cfg):
    ck = get_paths(tiny_cfg)["checkpoints"] / "st_unet"
    ck.mkdir(parents=True)
    (ck / "st_unet.keras").write_bytes(b"abc")
    m = hub.build_manifest(tiny_cfg, ["st_unet"])
    e = m["files"][0]
    assert e["size_bytes"] == 3 and e["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert hub.verify_against_manifest(tiny_cfg) == []


def test_fetch_and_upload_need_a_repo_id(tiny_cfg):
    with pytest.raises(ValueError, match="repo id"):
        hub.fetch_checkpoints(tiny_cfg, ["st_unet"])
    with pytest.raises(ValueError, match="repo id"):
        hub.upload_checkpoints(tiny_cfg, ["st_unet"])


def test_upload_dry_run_and_real_upload_with_mock(tiny_cfg, monkeypatch, tmp_path):
    ck = get_paths(tiny_cfg)["checkpoints"] / "st_unet"
    ck.mkdir(parents=True)
    (ck / "st_unet.keras").write_bytes(b"weights")
    hub.upload_checkpoints(tiny_cfg, ["st_unet"], repo_id="someone/pfz", dry_run=True)
    manifest = json.loads(hub.manifest_path(tiny_cfg).read_text())
    assert manifest["files"][0]["sha256"] is not None

    calls = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", token))

        def create_repo(self, repo_id, **kw):
            calls.append(("create", repo_id, kw["private"]))

        def upload_file(self, **kw):
            calls.append(("upload", kw["path_in_repo"]))

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "tok")
    hub.upload_checkpoints(tiny_cfg, ["st_unet"], repo_id="someone/pfz")
    assert ("create", "someone/pfz", True) in calls
    assert ("upload", "st_unet/st_unet.keras") in calls and ("upload", "manifest.json") in calls


def test_fetch_with_mocked_hub(tiny_cfg, monkeypatch):
    import huggingface_hub

    def fake_download(repo_id, filename, local_dir, **kw):
        p = __import__("pathlib").Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    got, missing = hub.fetch_checkpoints(tiny_cfg, ["st_unet"], repo_id="someone/pfz")
    assert len(got) == 2 and not missing   # st_unet.keras + st_unet_evaluated.keras
    assert hub.resolve_checkpoint(tiny_cfg, "st_unet").name == "st_unet.keras"
    with pytest.raises(FileNotFoundError):
        hub.resolve_checkpoint(tiny_cfg, "st_unet", "/no/such/file.keras")
