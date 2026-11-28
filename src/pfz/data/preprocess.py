"""Raw CMEMS + GFW  ->  merged_dataset.nc (daily)  ->  merged_weekly.nc (weekly).

This is the preprocessing that produced ``merged_weekly.nc`` for notebook 14 (ST-UNet).
It follows ``notebooks/00b_debug_preprocess_5_year.ipynb`` (cells 2-14), NOT the older root
``preprocess.py`` (which uses block-averaging, nearest-neighbour NaN filling and no chlorophyll).

Steps
-----
1. Open BGC (0.25 deg), CHL (0.25 deg) and PHY (0.125 deg) files, squeeze the depth axis.
2. Regrid PHY and CHL onto the BGC grid with linear interpolation (xarray ``interp``).
3. Keep dates present in both BGC and PHY, merge everything into one daily cube.
4. Min-Max scale every ocean variable to [0, 1] (scaler fitted on the WHOLE period - see
   inconsistency.md, the paper says training period only).  NaNs (land) stay NaN.
5. Snap GFW points to the nearest grid cell, sum fishing hours per cell/day, divide by the
   global maximum (-> fishing_effort in [0, 1]).
6. Weekly mean (`resample("1W")`), add sin/cos of the ISO week number.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import MinMaxScaler

from pfz.config import get_paths
from pfz.data.download import raw_file_names

DEPTH_NAMES = ("depth", "level", "lev", "elevation")


def _squeeze_depth(ds, name):
    """Drop size-1 depth axes (00b cell 5). A depth axis of size > 1 -> surface level."""
    for dim in list(ds.dims):
        if dim in DEPTH_NAMES:
            size = ds.sizes[dim]
            if size == 1:
                ds = ds.squeeze(dim, drop=True)
            elif size > 1:
                print(f"  {name}: depth axis has {size} levels, using level 0")
                ds = ds.isel({dim: 0}, drop=True)
            else:
                raise ValueError(f"{name}: depth axis has size 0")
    if "lat" in ds.dims and "latitude" not in ds.dims:
        ds = ds.rename({"lat": "latitude", "lon": "longitude"})
    return ds


def _nearest_index(grid, values):
    """Index of the nearest grid point for each value (ties -> lower index, like np.argmin)."""
    grid = np.asarray(grid, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    right = np.clip(np.searchsorted(grid, values), 1, len(grid) - 1)
    left = right - 1
    pick_right = np.abs(grid[right] - values) < np.abs(grid[left] - values)
    return np.where(pick_right, right, left)


def _normalised_dates(ds):
    return pd.to_datetime(ds["time"].values).normalize()


def build_daily(cfg, force=False):
    """Steps 1-5: build merged_dataset.nc (daily, normalised). Returns its path."""
    paths = get_paths(cfg)
    pcfg = cfg["preprocess"]
    out_daily = paths["processed"] / pcfg["daily_file"]
    if out_daily.exists() and not force:
        print(f"{out_daily.name} exists - skipping daily build (use --force)")
        return out_daily
    paths["processed"].mkdir(parents=True, exist_ok=True)

    names = raw_file_names(cfg)
    for key in ("bgc", "chl", "phy", "gfw"):
        if not (paths["raw"] / names[key]).exists():
            raise FileNotFoundError(
                f"Missing raw file {paths['raw'] / names[key]}. Run `python -m pfz download` "
                "(or place your own CMEMS / GFW files there).")

    print("Opening raw files ...")
    bgc = _squeeze_depth(xr.open_dataset(paths["raw"] / names["bgc"]), "BGC")
    phy = _squeeze_depth(xr.open_dataset(paths["raw"] / names["phy"]), "PHY")
    chl = _squeeze_depth(xr.open_dataset(paths["raw"] / names["chl"]), "CHL")
    for label, ds in (("BGC", bgc), ("PHY", phy), ("CHL", chl)):
        print(f"  {label}: {dict(ds.sizes)}  {str(ds.time.values[0])[:10]} -> {str(ds.time.values[-1])[:10]}")

    target_lats, target_lons = bgc["latitude"].values, bgc["longitude"].values

    # Only dates present in BGC *and* PHY are used (00b cell 7).
    bgc_times, phy_times, chl_times = _normalised_dates(bgc), _normalised_dates(phy), _normalised_dates(chl)
    common_times = sorted(set(bgc_times) & set(phy_times))
    if not common_times:
        raise ValueError("No overlapping dates between BGC and PHY files.")
    print(f"  common dates: {len(common_times)}  ({common_times[0].date()} -> {common_times[-1].date()})")

    bgc = bgc.assign_coords(time=bgc_times)
    phy = phy.assign_coords(time=phy_times)
    chl = chl.assign_coords(time=chl_times)

    # Linear interpolation onto the BGC grid. 00b regridded all dates then selected the common
    # ones; interpolation is independent per day, so selecting first gives identical values but
    # needs far less memory (the raw PHY file is ~13 GB). One variable at a time for the same reason.
    def regrid(ds, variables):
        pieces = []
        for v in variables:
            piece = ds[[v]].sel(time=common_times).interp(
                latitude=target_lats, longitude=target_lons, method=pcfg["regrid_method"])
            pieces.append(piece)
        return xr.merge(pieces)

    phy_vars = [v for v in cfg["cmems"]["physical"]["variables"] if v in phy.data_vars]
    chl_vars = [v for v in cfg["cmems"]["bgc_chl"]["variables"] if v in chl.data_vars]
    print(f"Regridding PHY {phy_vars} and CHL {chl_vars} onto the {len(target_lats)}x{len(target_lons)} BGC grid ...")
    phy_common = regrid(phy, phy_vars)
    chl_common = regrid(chl, chl_vars)
    bgc_common = bgc.sel(time=common_times)

    merged = xr.merge([bgc_common, phy_common, chl_common])
    print(f"Merged: {dict(merged.sizes)}  variables={list(merged.data_vars)}")
    if merged.sizes.get("longitude", 0) == 0 or merged.sizes.get("latitude", 0) == 0:
        raise ValueError("Merged dataset has an empty spatial axis - coordinate alignment failed.")

    # ---- Min-Max normalisation (00b cell 8) -------------------------------------------
    ocean_vars = [v for v in pcfg["normalise_vars"] if v in merged.data_vars]
    scalers = {}
    for v in ocean_vars:
        arr = merged[v].values
        flat = arr.reshape(-1, 1).astype(np.float32)
        valid = flat[~np.isnan(flat)].reshape(-1, 1)
        scaler = MinMaxScaler()
        scaler.fit(valid)
        scalers[v] = scaler
        normed = scaler.transform(flat).reshape(arr.shape).astype(np.float32)
        merged[v] = xr.DataArray(normed, dims=merged[v].dims, coords=merged[v].coords)
        print(f"  normalised {v:8s} raw range [{scaler.data_min_[0]:.4g}, {scaler.data_max_[0]:.4g}]")
    with open(paths["processed"] / pcfg["scalers_file"], "wb") as f:
        pickle.dump(scalers, f)

    # ---- GFW -> fishing_effort (00b cells 9-11) ------------------------------------------
    print("Gridding GFW fishing effort ...")
    gfw = pd.read_csv(paths["raw"] / names["gfw"])
    hours_col = pcfg["gfw_hours_column"]
    if hours_col not in gfw.columns:
        alt = "hours" if "hours" in gfw.columns else None
        if alt is None:
            raise KeyError(f"GFW CSV has no '{hours_col}' column (columns: {list(gfw.columns)})")
        hours_col = alt
    date_strs = pd.to_datetime(gfw["date"]).dt.strftime("%Y-%m-%d")
    ocean_date_strs = pd.to_datetime(merged["time"].values).strftime("%Y-%m-%d")
    date_to_idx = {d: i for i, d in enumerate(ocean_date_strs)}
    t_idx = date_strs.map(date_to_idx)
    keep = t_idx.notna().values
    print(f"  GFW rows: {len(gfw):,}   on dates covered by the ocean data: {int(keep.sum()):,}")

    lat_vals, lon_vals = merged["latitude"].values, merged["longitude"].values
    fishing_arr = np.zeros((len(merged.time), len(lat_vals), len(lon_vals)), dtype=np.float32)
    la_idx = _nearest_index(lat_vals, gfw["lat"].values[keep])
    lo_idx = _nearest_index(lon_vals, gfw["lon"].values[keep])
    np.add.at(fishing_arr, (t_idx.values[keep].astype(int), la_idx, lo_idx),
              gfw[hours_col].values[keep].astype(np.float32))

    fe_max = fishing_arr.max()
    if fe_max <= 0:
        raise ValueError("fishing_effort is all zero - check GFW dates / columns against the ocean dates.")
    fishing_norm = (fishing_arr / fe_max).astype(np.float32)
    merged["fishing_effort"] = xr.DataArray(
        fishing_norm, dims=["time", "latitude", "longitude"],
        coords={"time": merged["time"].values, "latitude": lat_vals, "longitude": lon_vals},
        name="fishing_effort")
    print(f"  fishing hours max (before scaling): {fe_max:.2f}   non-zero cells: {(fishing_arr > 0).sum():,}")

    for dim in list(merged.dims):
        if merged.sizes[dim] == 1 and dim not in ("time", "latitude", "longitude"):
            merged = merged.squeeze(dim, drop=True)
    merged.to_netcdf(out_daily)
    merged.close()
    print(f"Saved daily dataset -> {out_daily}")
    return out_daily


def build_weekly(cfg, force=False):
    """Step 6: weekly mean + sin/cos season -> merged_weekly.nc. Returns its path."""
    paths = get_paths(cfg)
    pcfg = cfg["preprocess"]
    daily = paths["processed"] / pcfg["daily_file"]
    out_weekly = paths["processed"] / pcfg["weekly_file"]
    if out_weekly.exists() and not force:
        print(f"{out_weekly.name} exists - skipping weekly build (use --force)")
        return out_weekly
    if not daily.exists():
        raise FileNotFoundError(f"{daily} not found - run the daily build first.")

    merged = xr.open_dataset(daily)
    ds_weekly = merged.resample(time=pcfg["weekly_rule"]).mean()
    merged.close()
    n_t, n_lat, n_lon = len(ds_weekly.time), len(ds_weekly.latitude), len(ds_weekly.longitude)
    print(f"Weekly: {n_t} weeks x {n_lat} x {n_lon}  "
          f"({str(ds_weekly.time.values[0])[:10]} -> {str(ds_weekly.time.values[-1])[:10]})")

    week_nums = pd.DatetimeIndex(ds_weekly.time.values).isocalendar().week.values.astype("float32")
    period = pcfg["season_period_weeks"]
    sin_s = np.sin(2 * np.pi * week_nums / period).astype("float32")
    cos_s = np.cos(2 * np.pi * week_nums / period).astype("float32")

    def broadcast_time(arr_1d):
        return xr.DataArray(
            np.broadcast_to(arr_1d[:, None, None], (n_t, n_lat, n_lon)).copy(),
            dims=["time", "latitude", "longitude"], coords=ds_weekly.coords)

    ds_weekly["sin_seasonal"] = broadcast_time(sin_s)
    ds_weekly["cos_seasonal"] = broadcast_time(cos_s)

    if float(ds_weekly["fishing_effort"].max()) <= 0:
        raise ValueError("weekly fishing_effort is all zero")
    ds_weekly.to_netcdf(out_weekly)
    ds_weekly.close()
    print(f"Saved weekly dataset -> {out_weekly}")
    return out_weekly


def run(cfg, force=False):
    """Full preprocessing: raw files -> merged_dataset.nc -> merged_weekly.nc."""
    build_daily(cfg, force=force)
    return build_weekly(cfg, force=force)
