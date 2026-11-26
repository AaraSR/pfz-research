"""Config, metrics, preprocessing, zones and download (mocked) - all on synthetic data."""
import sys
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from pfz import metrics
from pfz.config import apply_overrides, get_paths, load_config, model_cfg
from pfz.data import download, preprocess, zones
from pfz.data.download import raw_file_names
from pfz.data.synthetic import make_synthetic_raw, make_synthetic_weekly


# ----------------------------------------------------------------------------- config
def test_config_loads_and_overrides(tiny_cfg):
    assert tiny_cfg["split"] == {"train": 0.70, "val": 0.15}
    assert model_cfg(tiny_cfg, "st_unet")["training"]["epochs"] == 2     # from the fixture override
    cfg = apply_overrides({"a": {"b": 1}}, ["a.b=3", "a.c.d=[1, 2]", "x=null"])
    assert cfg == {"a": {"b": 3, "c": {"d": [1, 2]}}, "x": None}
    with pytest.raises(ValueError):
        apply_overrides({}, ["no-equals-sign"])


def test_paths_follow_env(tiny_cfg, tmp_path):
    p = get_paths(tiny_cfg)
    assert p["raw"] == tmp_path / "data" / "raw"
    assert p["outputs"] == tmp_path / "outputs"


def test_unknown_model_block():
    cfg = load_config()
    with pytest.raises(KeyError):
        model_cfg(cfg, "does_not_exist")


# ---------------------------------------------------------------------------- metrics
def test_weighted_f1_hand_computed():
    y = np.array([1, 1, 0, 0, 0, 0], dtype=float)
    p = np.array([0.9, 0.1, 0.9, 0.1, 0.1, 0.1])
    wp, wr, wf = metrics.compute_weighted_f1(y, p, 0.5, pos_weight=2.0)
    # TP=1, FP=1, FN=1 -> wTP=2, wFN=2 -> precision 2/3, recall 1/2
    assert wp == pytest.approx(2 / 3, abs=1e-4) and wr == pytest.approx(0.5, abs=1e-4)
    assert wf == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5), abs=1e-4)


def test_confusion_is_always_2x2():
    assert metrics.confusion([0, 0, 0], [0, 0, 0]) == (3, 0, 0, 0)
    assert metrics.confusion([1, 1], [1, 1]) == (0, 0, 0, 2)


def test_skill_scores_perfect_and_random():
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    assert metrics.heidke_skill_score(y, y) == pytest.approx(1.0, abs=1e-6)
    assert metrics.equitable_threat_score(y, y) == pytest.approx(1.0, abs=1e-6)


def test_opening_removes_isolated_pixels():
    m = np.zeros((10, 10))
    m[2, 2] = 1                      # isolated pixel -> removed
    m[5:9, 5:9] = 1                  # 4x4 block -> kept
    out = metrics.apply_opening_map(m.flatten(), 0.5, 10, 10).reshape(10, 10)
    assert out[2, 2] == 0 and out[6, 6] == 1


def test_threshold_sweep_prefers_better_than_persistence():
    rng = np.random.default_rng(0)
    true = (rng.random((20, 200)) < 0.1).astype(np.float32)
    pers = np.roll(true, 1, axis=0)
    pred = np.clip(true * 0.6 + rng.random(true.shape) * 0.3, 0, 1)   # informative scores
    res = metrics.threshold_sweep(pred, true, pers, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert res["rows"] and res["best_wf"] > res["wf_pers"]
    # nothing beats persistence -> fallback t=0.10 with zeros (notebook behaviour)
    bad = metrics.threshold_sweep(rng.random(true.shape), true, true, [0.5])
    assert bad["best_t"] == 0.10 and bad["best_wf"] == 0.0


def test_rmse_skill_and_correlations():
    rng = np.random.default_rng(1)
    true = (rng.random((12, 100)) < 0.2).astype(np.float32)
    r = metrics.rmse_skill(true * 0.9, true, np.roll(true, 1, 0), [0.25, 0.5])
    assert r["rmse_model"] == pytest.approx(0.0, abs=1e-6) and r["skill_score"] > 0.99
    c = metrics.temporal_correlations(true, np.roll(true, 1, 0), true * 0.9, 0.5, true)
    assert c["r_raw"] == pytest.approx(1.0) and c["dr_eroded"] == pytest.approx(1.0)


# ------------------------------------------------------------------------ preprocess
def _raw_into(cfg, **kw):
    paths, names = get_paths(cfg), None
    names = raw_file_names(cfg)
    make_synthetic_raw(paths["raw"], bgc_name=names["bgc"], chl_name=names["chl"],
                       phy_name=names["phy"], gfw_name=names["gfw"], **kw)
    return paths


def test_nearest_index():
    grid = [0.0, 0.25, 0.5, 0.75]
    assert list(preprocess._nearest_index(grid, [0.0, 0.1, 0.13, 0.26, 0.9, -1])) == [0, 0, 1, 1, 3, 0]


def test_preprocess_raw_to_weekly(tiny_cfg):
    paths = _raw_into(tiny_cfg, n_days=70)
    weekly = preprocess.run(tiny_cfg)
    assert weekly.exists() and (paths["processed"] / "scalers.pkl").exists()
    ds = xr.open_dataset(weekly)
    for v in ["to", "chl", "ugo", "vgo", "mlotst", "so", "fishing_effort", "sin_seasonal", "cos_seasonal"]:
        assert v in ds.data_vars, v
    assert ds.sizes["latitude"] == 16 and ds.sizes["longitude"] == 20
    assert 9 <= ds.sizes["time"] <= 11                       # 70 days of weeks
    assert float(ds["fishing_effort"].max()) <= 1.0 + 1e-6 and float(ds["fishing_effort"].max()) > 0
    assert float(np.nanmin(ds["to"])) >= 0 and float(np.nanmax(ds["to"])) <= 1 + 1e-6
    assert np.isnan(ds["to"].values).any()                   # land stays NaN (not filled)
    # skipping when files exist
    assert preprocess.run(tiny_cfg) == weekly
    ds.close()


def test_preprocess_missing_raw_gives_clear_error(tiny_cfg):
    with pytest.raises(FileNotFoundError, match="python -m pfz download"):
        preprocess.build_daily(tiny_cfg)


def test_preprocess_accepts_legacy_hours_column(tiny_cfg):
    paths = _raw_into(tiny_cfg, n_days=30)
    csv = paths["raw"] / raw_file_names(tiny_cfg)["gfw"]
    df = pd.read_csv(csv).rename(columns={"fishing_hours": "hours"})
    df.to_csv(csv, index=False)
    assert preprocess.build_daily(tiny_cfg).exists()


# ---------------------------------------------------------------------------- zones
def test_zones_assignment_covers_all_active_pixels(tiny_cfg):
    paths = get_paths(tiny_cfg)
    make_synthetic_weekly(paths["processed"] / tiny_cfg["preprocess"]["weekly_file"], n_weeks=40)
    labels, active = zones.build_zones(tiny_cfg)
    assert len(labels) == len(active) > 0
    assert labels.min() >= 0 and labels.max() < zones.N_ZONES
    l2, a2 = zones.load_zones(tiny_cfg)
    assert np.array_equal(labels, l2) and np.array_equal(active, a2)


# -------------------------------------------------------------------------- download
def test_download_cmems_calls_toolbox_with_config_values(tiny_cfg, monkeypatch):
    calls = []
    fake = types.SimpleNamespace(subset=lambda **kw: calls.append(kw))
    monkeypatch.setitem(sys.modules, "copernicusmarine", fake)
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "u")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "p")
    download.download_cmems(tiny_cfg)
    assert [c["dataset_id"] for c in calls] == [
        "cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m", "cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m",
        "cmems_obs-mob_glo_phy_my_0.125deg_P1D-m"]
    assert calls[0]["variables"] == ["dissic", "talk"] and calls[0]["minimum_longitude"] == 55.300777
    assert calls[0]["username"] == "u" and calls[2]["minimum_depth"] == 0
    assert calls[0]["output_filename"] == "bgc_data_2019_2024.nc"


def test_download_gfw_with_mocked_api(tiny_cfg, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setenv("GFW_API_KEY", "dummy")
    seen = []

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"entries": [{"public-global-fishing-effort:v4.0": [
                {"date": "2022-01-01", "lat": 1.0, "lon": 60.0, "hours": 3.5, "geartype": "trawlers"}]}]}

    monkeypatch.setattr(requests, "post", lambda url, **kw: seen.append((url, kw)) or Resp())
    tiny_cfg["dates"] = {"start": "2022-01-01", "end": "2022-12-31"}
    out = download.download_gfw(tiny_cfg)
    assert len(seen) == 4 and seen[0][1]["headers"]["Authorization"] == "Bearer dummy"
    assert "date-range=2022-01-01,2022-03-31" in seen[0][0]
    assert len(pd.read_csv(out)) == 4


def test_download_gfw_without_key_fails_clearly(tiny_cfg, monkeypatch):
    monkeypatch.delenv("GFW_API_KEY", raising=False)
    monkeypatch.setattr("pfz.data.download.load_env", lambda cfg=None: False)
    with pytest.raises(RuntimeError, match="GFW_API_KEY"):
        download.download_gfw(tiny_cfg)
