"""Download raw data: Copernicus Marine (CMEMS) fields and Global Fishing Watch (GFW) effort.

Port of ``download_data.py``. Datasets are NOT bundled with this repository; every
researcher downloads them with their own accounts:

* CMEMS: free account at https://data.marine.copernicus.eu  (see .env.example)
* GFW:   free API token at https://globalfishingwatch.org/our-apis/tokens

Credentials come from environment variables / a git-ignored ``.env`` file, never from code.
"""
import itertools
import time
from pathlib import Path

import pandas as pd

from pfz.config import copernicus_credentials, get_paths, gfw_api_key, load_env


def raw_file_names(cfg):
    """File names inside data/raw/ for the CMEMS downloads and the GFW CSV."""
    y0, y1 = cfg["dates"]["start"][:4], cfg["dates"]["end"][:4]
    names = {k: v.format(start_year=y0, end_year=y1) for k, v in cfg["cmems"]["raw_files"].items()}
    names["gfw"] = cfg["gfw"]["raw_file"]
    return names


def _subset(cfg, dataset_cfg, depth, out_name, force=False):
    import copernicusmarine  # imported lazily: heavy and only needed for downloads

    paths = get_paths(cfg)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    target = paths["raw"] / out_name
    if target.exists() and not force:
        print(f"  {target.name} already exists - skipping (use --force to re-download)")
        return target
    region, dates = cfg["region"], cfg["dates"]
    kwargs = dict(
        dataset_id=dataset_cfg["dataset_id"],
        variables=list(dataset_cfg["variables"]),
        minimum_longitude=region["lon_min"], maximum_longitude=region["lon_max"],
        minimum_latitude=region["lat_min"], maximum_latitude=region["lat_max"],
        start_datetime=f"{dates['start']}T00:00:00",
        end_datetime=f"{dates['end']}T00:00:00",
        minimum_depth=depth, maximum_depth=depth,
        output_filename=out_name,
        output_directory=str(paths["raw"]),
    )
    user, pwd = copernicus_credentials()
    if user and pwd:  # otherwise the toolbox falls back to `copernicusmarine login` credentials
        kwargs.update(username=user, password=pwd)
    copernicusmarine.subset(**kwargs)
    return target


def download_cmems(cfg, force=False):
    """BGC carbonate (dissic, talk), BGC chlorophyll (chl) and physical (mlotst, so, to, ugo, vgo, zo)."""
    load_env(cfg)
    names = raw_file_names(cfg)
    c = cfg["cmems"]
    print("Downloading BGC carbonate ...")
    _subset(cfg, c["bgc_carbonate"], c["bgc_depth"], names["bgc"], force)
    print("Downloading BGC chlorophyll-a ...")
    _subset(cfg, c["bgc_chl"], c["bgc_depth"], names["chl"], force)
    print("Downloading physical fields ...")
    _subset(cfg, c["physical"], c["phy_depth"], names["phy"], force)
    print("CMEMS downloads done.")


# GFW reports are requested one quarter at a time (as in download_data.py)
QUARTERS = [("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")]


def download_gfw(cfg, force=False, pause=0.0):
    """Daily fishing effort per 0.1 degree cell and gear type for the study area."""
    import requests

    load_env(cfg)
    paths = get_paths(cfg)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    out = paths["raw"] / raw_file_names(cfg)["gfw"]
    if out.exists() and not force:
        print(f"  {out.name} already exists - skipping (use --force to re-download)")
        return out

    g = cfg["gfw"]
    years = range(int(cfg["dates"]["start"][:4]), int(cfg["dates"]["end"][:4]) + 1)
    headers = {"Authorization": f"Bearer {gfw_api_key()}", "Content-Type": "application/json"}
    payload = {"geojson": {"type": "Polygon", "coordinates": [g["aoi_polygon"]]}}

    all_entries = []
    for year, (q_start, q_end) in itertools.product(years, QUARTERS):
        date_range = f"{year}-{q_start},{year}-{q_end}"
        url = ("https://gateway.api.globalfishingwatch.org/v3/4wings/report"
               f"?datasets[0]={g['dataset']}"
               f"&date-range={date_range}"
               f"&spatial-resolution={g['spatial_resolution']}"
               f"&temporal-resolution={g['temporal_resolution']}"
               f"&group-by={g['group_by']}"
               "&format=JSON")
        print(f"  Fetching {date_range} ...", end=" ")
        resp = requests.post(url, headers=headers, json=payload, timeout=300)
        if resp.status_code == 200:
            entries = resp.json()["entries"][0].get("public-global-fishing-effort:v4.0", [])
            all_entries.extend(entries)
            print(f"{len(entries)} rows")
        else:
            print(f"error {resp.status_code}: {resp.text[:200]}")
        if pause:
            time.sleep(pause)

    if not all_entries:
        raise RuntimeError("No GFW data collected - check GFW_API_KEY and the date range.")
    df = pd.DataFrame(all_entries)
    df.to_csv(out, index=False)
    print(f"GFW data saved -> {out}  ({len(df):,} rows, {df['date'].min()} -> {df['date'].max()})")
    return out
