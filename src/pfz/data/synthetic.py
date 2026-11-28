"""Synthetic data generators for smoke tests (no real CMEMS / GFW data needed).

These produce files with the same structure as the real ones, but random content.
They exist only to check that the code runs end to end. Any metric computed on
synthetic data is meaningless.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _grid(n_lat, n_lon, lat0=-16.0, lon0=55.5, step=0.25):
    lat = (lat0 + step * np.arange(n_lat)).astype("float32")
    lon = (lon0 + step * np.arange(n_lon)).astype("float32")
    return lat, lon


def _smooth_noise(rng, shape, passes=3):
    x = rng.standard_normal(shape).astype("float32")
    for _ in range(passes):
        x = (x + np.roll(x, 1, -1) + np.roll(x, -1, -1) + np.roll(x, 1, -2) + np.roll(x, -1, -2)) / 5.0
    x -= x.min()
    return x / (x.max() + 1e-8)


def make_synthetic_weekly(path, n_weeks=40, n_lat=24, n_lon=32, seed=0, with_ph=True,
                          start="2022-01-02"):
    """Write a small ``merged_weekly.nc`` look-alike (normalised variables + fishing effort).

    Fishing effort is sparse, concentrated in a few blobs and loosely linked to SST and a
    seasonal cycle, so models have something (weak) to learn from.
    """
    rng = np.random.default_rng(seed)
    lat, lon = _grid(n_lat, n_lon)
    time = pd.date_range(start, periods=n_weeks, freq="W")
    shape = (n_weeks, n_lat, n_lon)

    names = ["dissic", "chl", "talk", "mlotst", "so", "to", "ugo", "vgo", "zo"]
    if with_ph:
        names.insert(1, "ph")
    data = {n: _smooth_noise(rng, shape) for n in names}

    # land block in one corner: NaN for ocean variables (like the real data)
    land = np.zeros((n_lat, n_lon), dtype=bool)
    land[: max(n_lat // 6, 1), : max(n_lon // 6, 1)] = True
    for n in names:
        data[n][:, land] = np.nan

    # fishing: base blobs * seasonal factor * (SST-dependent) * sparsity
    yy, xx = np.meshgrid(np.linspace(0, 1, n_lat), np.linspace(0, 1, n_lon), indexing="ij")
    base = np.zeros((n_lat, n_lon), dtype="float32")
    for cy, cx in [(0.3, 0.3), (0.6, 0.75), (0.8, 0.4)]:
        base += np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 0.02)).astype("float32")
    season = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n_weeks) / 26.0)
    sst = np.nan_to_num(data["to"], nan=0.0)
    prob = np.clip(base[None] * (0.3 + 0.7 * season[:, None, None]) * (0.5 + sst), 0, 1)
    active = rng.random(shape) < prob * 0.5
    fishing = (active * rng.random(shape) * 0.25).astype("float32")
    fishing[:, land] = 0.0

    week_nums = pd.DatetimeIndex(time).isocalendar().week.values.astype("float32")
    sin_s = np.sin(2 * np.pi * week_nums / 52).astype("float32")
    cos_s = np.cos(2 * np.pi * week_nums / 52).astype("float32")

    ds = xr.Dataset(
        {n: (("time", "latitude", "longitude"), v.astype("float32")) for n, v in data.items()},
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    ds["fishing_effort"] = (("time", "latitude", "longitude"), fishing)
    ds["sin_seasonal"] = (("time", "latitude", "longitude"),
                          np.broadcast_to(sin_s[:, None, None], shape).copy())
    ds["cos_seasonal"] = (("time", "latitude", "longitude"),
                          np.broadcast_to(cos_s[:, None, None], shape).copy())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


def make_synthetic_raw(raw_dir, n_days=70, n_lat=16, n_lon=20, seed=0, with_ph=False,
                       start="2022-01-01", bgc_name="bgc_data.nc", chl_name="chl_data.nc",
                       phy_name="phy_data.nc", gfw_name="gfw_fishing.csv"):
    """Write raw-style files: BGC + CHL at 0.25 deg, PHY at 0.125 deg (offset grid), GFW CSV."""
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    time = pd.date_range(start, periods=n_days, freq="D")
    lat, lon = _grid(n_lat, n_lon)
    depth = np.array([0.494], dtype="float32")

    def field(t, la, lo, scale=1.0, offset=0.0):
        return (offset + scale * _smooth_noise(rng, (t, la, lo))).astype("float32")

    bgc_vars = {"dissic": field(n_days, n_lat, n_lon, 0.5, 2.0), "talk": field(n_days, n_lat, n_lon, 0.2, 2.3)}
    if with_ph:
        bgc_vars["ph"] = field(n_days, n_lat, n_lon, 0.4, 8.0)
    land = (slice(0, 2), slice(0, 3))
    for v in bgc_vars.values():
        v[(slice(None),) + land] = np.nan
    bgc = xr.Dataset(
        {k: (("time", "depth", "latitude", "longitude"), v[:, None]) for k, v in bgc_vars.items()},
        coords={"time": time, "depth": depth, "latitude": lat, "longitude": lon})
    bgc.to_netcdf(raw_dir / bgc_name)

    chl = field(n_days, n_lat, n_lon, 1.0, 0.1)
    chl[(slice(None),) + land] = np.nan
    xr.Dataset({"chl": (("time", "depth", "latitude", "longitude"), chl[:, None])},
               coords={"time": time, "depth": depth, "latitude": lat, "longitude": lon}
               ).to_netcdf(raw_dir / chl_name)

    # PHY on a 0.125 deg grid that is offset by half a cell, like the real ARMOR3D product
    plat = (-16.0625 + 0.125 * np.arange(2 * n_lat + 2)).astype("float32")
    plon = (55.3125 + 0.125 * np.arange(2 * n_lon + 2)).astype("float32")
    pshape = (n_days, len(plat), len(plon))
    phy_vars = {k: field(*pshape, 1.0, 0.0) for k in ["mlotst", "so", "to", "ugo", "vgo", "zo"]}
    for v in phy_vars.values():
        v[:, :4, :6] = np.nan
    phy_data = {}
    for k, v in phy_vars.items():
        if k == "mlotst":  # no depth dimension in the real product
            phy_data[k] = (("time", "latitude", "longitude"), v)
        else:
            phy_data[k] = (("time", "depth", "latitude", "longitude"), v[:, None])
    xr.Dataset(phy_data, coords={"time": time, "depth": np.array([0], dtype="int16"),
                                 "latitude": plat, "longitude": plon}).to_netcdf(raw_dir / phy_name)

    # GFW-like CSV (0.1 deg positions, daily)
    n_rows = 4000
    dates = rng.choice(time.strftime("%Y-%m-%d"), n_rows)
    gl = np.round(rng.uniform(lat[2], lat[-1], n_rows), 1)
    go = np.round(rng.uniform(lon[3], lon[-1], n_rows), 1)
    pd.DataFrame({
        "date": dates, "geartype": rng.choice(["trawlers", "drifting_longlines"], n_rows),
        "fishing_hours": rng.random(n_rows) * 20, "lat": gl, "lon": go,
        "vesselIDs": rng.integers(1, 5, n_rows),
    }).to_csv(raw_dir / gfw_name, index=False)
    return raw_dir
