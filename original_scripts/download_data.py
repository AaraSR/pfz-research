from original_scripts.config import *
import copernicusmarine

# ── Download Biogeochemical Dataset (0.25° resolution) ─────────
print("Downloading BGC carbonate (dissic, talk) ...")
copernicusmarine.subset(
    dataset_id        = "cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m",
    variables         = ["dissic", "talk"],      # ph REMOVED
    minimum_longitude = LON_MIN, maximum_longitude = LON_MAX,
    minimum_latitude  = LAT_MIN, maximum_latitude  = LAT_MAX,
    start_datetime    = f"{START_DATE}T00:00:00",
    end_datetime      = f"{END_DATE}T00:00:00",
    minimum_depth     = 0.4940253794193268,
    maximum_depth     = 0.4940253794193268,
    username          = COPERNICUS_USERNAME,
    password          = COPERNICUS_PASSWORD,
    output_filename   = BGC_FILE,
)
print("BGC carbonate downloaded.")

print("Downloading BGC chlorophyll-a (chl) ...")
copernicusmarine.subset(
    dataset_id        = "cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m",
    variables         = ["chl"],
    minimum_longitude = LON_MIN, maximum_longitude = LON_MAX,
    minimum_latitude  = LAT_MIN, maximum_latitude  = LAT_MAX,
    start_datetime    = f"{START_DATE}T00:00:00"    ,
    end_datetime      = f"{END_DATE}T00:00:00",
    minimum_depth     = 0.4940253794193268,
    maximum_depth     = 0.4940253794193268,
    username          = COPERNICUS_USERNAME,
    password          = COPERNICUS_PASSWORD,
    output_filename   = CHL_FILE,
)
print("CHL data downloaded.")

# ── Download Physical Dataset (0.125° resolution) ───────────────
print("⬇️  Downloading Physical data...")
copernicusmarine.subset(
    dataset_id         = "cmems_obs-mob_glo_phy_my_0.125deg_P1D-m",
    variables          = ["mlotst", "so", "to", "ugo", "vgo", "zo"],
    minimum_longitude  = LON_MIN,
    maximum_longitude  = LON_MAX,
    minimum_latitude   = LAT_MIN,
    maximum_latitude   = LAT_MAX,
    start_datetime     = f"{START_DATE}T00:00:00",
    end_datetime       = f"{END_DATE}T00:00:00",
    minimum_depth      = 0,
    maximum_depth      = 0,
    username           = COPERNICUS_USERNAME,
    password           = COPERNICUS_PASSWORD,
    output_filename    = PHY_FILE,
)
print("✅ PHY data downloaded.")

import requests, itertools
import pandas as pd

print(f"⬇️  Downloading GFW fishing data ({START_DATE[:4]}-{END_DATE[:4]})...")

YEARS    = [2019, 2020, 2021, 2022, 2023, 2024]
QUARTERS = [
    ("01-01", "03-31"),
    ("04-01", "06-30"),
    ("07-01", "09-30"),
    ("10-01", "12-31"),
]

AOI_POLYGON = [[
    [55.0, -16.0], [103.0, -16.0],
    [103.0, 25.0], [55.0,   25.0],
    [55.0, -16.0]
]]

headers = {
    "Authorization": f"Bearer {GFW_API_KEY}",
    "Content-Type": "application/json"
}
payload = {"geojson": {"type": "Polygon", "coordinates": AOI_POLYGON}}

all_entries = []

for year, (q_start, q_end) in itertools.product(YEARS, QUARTERS):
    date_range = f"{year}-{q_start},{year}-{q_end}"
    url = (
        "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
        f"?datasets[0]=public-global-fishing-effort:latest"
        f"&date-range={date_range}"
        f"&spatial-resolution=LOW"
        f"&temporal-resolution=DAILY"
        f"&group-by=GEARTYPE"
        f"&format=JSON"
    )
    print(f"  Fetching {date_range} ...", end=" ")
    resp = requests.post(url, headers=headers, json=payload)

    if resp.status_code == 200:
        entries = resp.json()["entries"][0].get(
            "public-global-fishing-effort:v4.0", [])
        all_entries.extend(entries)
        print(f"✅ {len(entries)} rows")
    else:
        print(f"❌ Error {resp.status_code}: {resp.text}")

if all_entries:
    df = pd.DataFrame(all_entries)
    df.to_csv(GFW_FILE, index=False)
    print(f"\n✅ GFW 3-year data saved → {GFW_FILE}")
    print(f"   Total rows : {len(df):,}")
    print(f"   Date range : {df['date'].min()} → {df['date'].max()}")
    print(df.head(3))
else:
    print("❌ No data collected.")