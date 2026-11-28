from original_scripts.config import *
# step 3
# ── Open datasets ──────────────────────────────────────────────
bgc = xr.open_dataset(BGC_FILE)
phy = xr.open_dataset(PHY_FILE)

print("=" * 60)
print("📊 BIOGEOCHEMICAL DATASET (BGC)")
print("=" * 60)
print(f"  Variables : {list(bgc.data_vars)}")
print(f"  Dimensions: {dict(bgc.dims)}")
print(f"  Latitude  : {float(bgc.latitude.min()):.3f} → {float(bgc.latitude.max()):.3f}")
print(f"  Longitude : {float(bgc.longitude.min()):.3f} → {float(bgc.longitude.max()):.3f}")
print(f"  Time      : {str(bgc.time.values[0])[:10]} → {str(bgc.time.values[-1])[:10]}")
print(f"  Resolution: ~0.25°")

print()
print("=" * 60)
print("📊 PHYSICAL DATASET (PHY)")
print("=" * 60)
print(f"  Variables : {list(phy.data_vars)}")
print(f"  Dimensions: {dict(phy.dims)}")
print(f"  Latitude  : {float(phy.latitude.min()):.3f} → {float(phy.latitude.max()):.3f}")
print(f"  Longitude : {float(phy.longitude.min()):.3f} → {float(phy.longitude.max()):.3f}")
print(f"  Time      : {str(phy.time.values[0])[:10]} → {str(phy.time.values[-1])[:10]}")
print(f"  Resolution: ~0.125°")

# ── NaN count before processing ────────────────────────────────
print("\n📊 NaN counts BEFORE filling:")
for var in bgc.data_vars:
    n = int(np.isnan(bgc[var].values).sum())
    print(f"  BGC [{var}]: {n:,} NaNs")
for var in phy.data_vars:
    n = int(np.isnan(phy[var].values).sum())
    print(f"  PHY [{var}]: {n:,} NaNs")

############################################################################################################
# step 4
# ── Land Mask Strategy ─────────────────────────────────────────
# A pixel is LAND if it is NaN for ALL time steps in SST (to).
# We use the physical dataset's 'to' (temperature) variable.

print("🗺️  Creating land mask from SST (to) variable...")

# Count how many timesteps have valid (non-NaN) data per pixel
sst = phy["to"]  # shape: (time, latitude, longitude)

# valid_count[i,j] = number of days with real SST at pixel (i,j)
valid_count = (~np.isnan(sst.values)).sum(axis=0)  # shape: (lat, lon)

# Land = pixel that NEVER had valid SST data
# Ocean = pixel that had at least 1 valid SST reading
land_mask  = (valid_count == 0)   # True  = LAND  (bad, NaN always)
ocean_mask = (valid_count  > 0)   # True  = OCEAN (good, has data)

print(f"  Total pixels : {land_mask.size:,}")
print(f"  Land pixels  : {land_mask.sum():,}")
print(f"  Ocean pixels : {ocean_mask.sum():,}")
print(f"  Land fraction: {land_mask.mean()*100:.1f}%")

# ── Save the mask as a numpy array for later use ───────────────
np.save(f"{OUTPUT_DIR}/land_mask.npy", land_mask)
print("✅ Land mask created and saved → land_mask.npy")

###########################################################################################################
# step 5
# ──────────────────────────────────────────────────────────────
# The Physical dataset is at 0.125° (finer resolution).
# The BGC dataset is at 0.25° (coarser resolution).
# To merge them, we must coarsen (average) PHY to 0.25°.
#
# coarsen(latitude=2, longitude=2).mean()
#   → takes every 2x2 block of pixels and averages them into 1 pixel
#   → 0.125° × 2 = 0.25°  ✓
# ──────────────────────────────────────────────────────────────

print("📐 Resampling Physical dataset: 0.125° → 0.25°...")

phy_025 = phy.coarsen(
    latitude  = 2,
    longitude = 2,
    boundary  = "trim"     # trims edges if not divisible by 2
).mean()

print(f"  PHY original shape : lat={phy.dims['latitude']}, lon={phy.dims['longitude']}")
print(f"  PHY resampled shape: lat={phy_025.dims['latitude']}, lon={phy_025.dims['longitude']}")
print(f"  BGC shape          : lat={bgc.dims['latitude']}, lon={bgc.dims['longitude']}")

# ── Free original PHY from memory ─────────────────────────────
del phy
gc.collect()
print("✅ Physical data resampled to 0.25°")

###########################################################################################################
# step 6
# ──────────────────────────────────────────────────────────────
# Two methods provided:
#
#  Method 1: Nearest Neighbor (fast, good for land-sea boundaries)
#    → Find the closest pixel that has valid data and copy its value
#
#  Method 2: IDW — Inverse Distance Weighting (smoother, slower)
#    → Weighted average of nearby pixels — closer pixels get more weight
#    → weight = 1 / distance^2
#
# RECOMMENDATION: Use Nearest Neighbor (faster, 8GB RAM safe)
# ──────────────────────────────────────────────────────────────

def fill_nans_nearest(arr_2d):
    """
    Fill NaN values in a 2D array using Nearest Neighbor interpolation.

    Parameters:
        arr_2d : np.ndarray of shape (lat, lon)
    Returns:
        Filled array of same shape (no NaNs)
    """
    nan_mask = np.isnan(arr_2d)

    # If no NaNs, return as-is
    if not nan_mask.any():
        return arr_2d

    # If ALL NaN (e.g., a purely land timestep), return zeros
    if nan_mask.all():
        return np.zeros_like(arr_2d)

    # Coordinates of valid (non-NaN) pixels
    valid_coords = np.array(np.where(~nan_mask)).T  # shape: (n_valid, 2)
    valid_values = arr_2d[~nan_mask]  # shape: (n_valid,)

    # Coordinates of NaN pixels
    nan_coords = np.array(np.where(nan_mask)).T  # shape: (n_nan, 2)

    # griddata nearest neighbor: fills each NaN with the value of closest valid pixel
    filled_values = griddata(
        points=valid_coords,
        values=valid_values,
        xi=nan_coords,
        method="nearest"
    )

    result = arr_2d.copy()
    result[nan_mask] = filled_values
    return result


def fill_nans_idw(arr_2d, power=2, max_neighbors=8):
    """
    Fill NaN values using Inverse Distance Weighting (IDW).
    Smoother than nearest neighbor but slower.

    Parameters:
        arr_2d        : np.ndarray of shape (lat, lon)
        power         : IDW power (2 = standard inverse square)
        max_neighbors : how many nearby valid pixels to use
    Returns:
        Filled array of same shape
    """
    nan_mask = np.isnan(arr_2d)

    if not nan_mask.any():
        return arr_2d
    if nan_mask.all():
        return np.zeros_like(arr_2d)

    result = arr_2d.copy()

    valid_rows, valid_cols = np.where(~nan_mask)
    valid_vals = arr_2d[valid_rows, valid_cols]

    nan_rows, nan_cols = np.where(nan_mask)

    for r, c in zip(nan_rows, nan_cols):
        # Distance from this NaN pixel to every valid pixel
        distances = np.sqrt((valid_rows - r) ** 2 + (valid_cols - c) ** 2)

        # Use only the closest max_neighbors pixels
        nearest_idx = np.argsort(distances)[:max_neighbors]
        near_dist = distances[nearest_idx]
        near_vals = valid_vals[nearest_idx]

        # Avoid division by zero (pixel exactly on a valid one)
        if near_dist[0] == 0:
            result[r, c] = near_vals[0]
        else:
            weights = 1.0 / (near_dist ** power)
            result[r, c] = np.sum(weights * near_vals) / np.sum(weights)

    return result


# ── Apply NaN filling to all variables in both datasets ────────
def fill_dataset_nans(ds, method="nearest", label="dataset"):
    """
    Fill NaNs in all variables of an xarray Dataset, timestep by timestep.

    Parameters:
        ds     : xarray.Dataset
        method : "nearest" (fast) or "idw" (smooth)
        label  : name for progress printing
    Returns:
        xarray.Dataset with NaNs filled
    """
    ds_filled = ds.copy(deep=True)
    n_times = len(ds.time)

    for var in ds.data_vars:
        data = ds_filled[var].values.copy()  # shape: (time, lat, lon)

        # Handle depth dimension if present
        if data.ndim == 4:
            data = data[:, 0, :, :]  # take surface layer only

        nan_before = int(np.isnan(data).sum())

        for t in range(n_times):
            if method == "nearest":
                data[t] = fill_nans_nearest(data[t])
            elif method == "idw":
                data[t] = fill_nans_idw(data[t])

        nan_after = int(np.isnan(data).sum())

        # Write back — handle shape carefully
        if ds_filled[var].values.ndim == 4:
            ds_filled[var].values[:, 0, :, :] = data
        else:
            ds_filled[var].values = data

        print(f"  [{label}] {var}: {nan_before:,} NaNs → {nan_after:,} NaNs")

    return ds_filled


print("🔧 Filling NaNs in BGC dataset (Nearest Neighbor)...")
bgc_filled = fill_dataset_nans(bgc, method="nearest", label="BGC")
print()
print("🔧 Filling NaNs in PHY dataset (Nearest Neighbor)...")
phy_filled = fill_dataset_nans(phy_025, method="nearest", label="PHY")

print("\n✅ NaN filling complete!")

# Free memory
del bgc, phy_025
gc.collect()

############################################################################################################
# step 7
# ──────────────────────────────────────────────────────────────
# GFW gives fishing effort at arbitrary GPS lat/lon points.
# We must assign each point to the nearest 0.25° grid pixel.
# This is called "snapping to grid".
# ──────────────────────────────────────────────────────────────

print("🎣 Loading GFW fishing data...")

gfw = pd.read_csv(GFW_FILE)

# Print what columns GFW data has
print(f"  GFW shape    : {gfw.shape}")
print(f"  GFW columns  : {list(gfw.columns)}")
print(gfw.head(3))

# ── Adjust column names if different in your file ──────────────
# Common GFW column names: 'lat', 'lon', 'date', 'fishing_hours'
# If yours differ, rename them here:
# gfw = gfw.rename(columns={"Lat": "lat", "Lon": "lon", "Date": "date", "Hours": "fishing_hours"})

gfw["date"] = pd.to_datetime(gfw["date"])

# ── Define the 0.25° reference grid (from BGC dataset) ─────────
lat_grid = bgc_filled.latitude.values  # 1D array of 0.25° latitudes
lon_grid = bgc_filled.longitude.values  # 1D array of 0.25° longitudes

print(f"\n  Grid shape: lat={len(lat_grid)}, lon={len(lon_grid)}")
print(f"  Lat range : {lat_grid.min():.3f} → {lat_grid.max():.3f}")
print(f"  Lon range : {lon_grid.min():.3f} → {lon_grid.max():.3f}")


def snap_to_grid(lat_val, lon_val, lat_grid, lon_grid):
    """
    Find the nearest 0.25° grid cell center for a given lat/lon.

    Parameters:
        lat_val  : float, latitude of the point
        lon_val  : float, longitude of the point
        lat_grid : 1D array of grid latitudes
        lon_grid : 1D array of grid longitudes
    Returns:
        (grid_lat, grid_lon) — coordinates of the nearest grid cell
    """
    lat_idx = np.argmin(np.abs(lat_grid - lat_val))
    lon_idx = np.argmin(np.abs(lon_grid - lon_val))
    return lat_grid[lat_idx], lon_grid[lon_idx]


# ── Apply snapping (may take 1–2 min for large files) ──────────
print("\n📍 Snapping fishing points to nearest 0.25° grid cell...")
snapped = gfw.apply(
    lambda row: snap_to_grid(row["lat"], row["lon"], lat_grid, lon_grid),
    axis=1,
    result_type="expand"
)
gfw["grid_lat"] = snapped[0]
gfw["grid_lon"] = snapped[1]

# ── Aggregate: sum fishing hours per grid cell per day ─────────
fishing_agg = (
    gfw
    .groupby(["date", "grid_lat", "grid_lon"])["fishing_hours"]
    .sum()
    .reset_index()
    .rename(columns={"fishing_hours": "fishing_effort"})
)

print(f"  Unique dates     : {fishing_agg['date'].nunique()}")
print(f"  Unique pixels    : {fishing_agg[['grid_lat', 'grid_lon']].drop_duplicates().shape[0]}")
print(f"  Total records    : {len(fishing_agg):,}")
fishing_agg.to_csv(f"{OUTPUT_DIR}/gfw_snapped.csv", index=False)
print("✅ GFW data snapped and saved → gfw_snapped.csv")

########################################################################################################
# step 8
# ──────────────────────────────────────────────────────────────
# Goal: Single xarray Dataset with shape (time, lat, lon)
# containing ALL variables: BGC + PHY + Fishing effort
# ──────────────────────────────────────────────────────────────

print("🔀 Merging BGC + PHY datasets...")

# ── Align time dimension (use only common dates) ───────────────
bgc_times = pd.DatetimeIndex(bgc_filled.time.values)
phy_times = pd.DatetimeIndex(phy_filled.time.values)
common_times = bgc_times.intersection(phy_times)

print(f"  BGC dates : {len(bgc_times)}")
print(f"  PHY dates : {len(phy_times)}")
print(f"  Common dates: {len(common_times)}")

bgc_aligned = bgc_filled.sel(time=common_times)
phy_aligned = phy_filled.sel(time=common_times)

# ── Rename conflicting coordinates if needed ───────────────────
# Both datasets should share (time, latitude, longitude)

# Merge the two xarray datasets
merged = xr.merge([bgc_aligned, phy_aligned], join="inner")

print(f"\n  Merged variables : {list(merged.data_vars)}")
print(f"  Merged shape     : time={merged.dims['time']}, "
      f"lat={merged.dims['latitude']}, lon={merged.dims['longitude']}")

# ── Add fishing effort as a new variable ───────────────────────
print("\n🎣 Adding fishing effort to merged dataset...")

# Create an empty fishing effort array: shape (time, lat, lon)
fishing_arr = np.zeros(
    (len(merged.time), len(merged.latitude), len(merged.longitude)),
    dtype=np.float32
)

# Build lookup dictionaries for fast indexing
lat_to_idx = {float(round(v, 6)): i for i, v in enumerate(merged.latitude.values)}
lon_to_idx = {float(round(v, 6)): i for i, v in enumerate(merged.longitude.values)}
time_to_idx = {pd.Timestamp(v).normalize(): i for i, v in enumerate(merged.time.values)}

# Fill the fishing array from the aggregated GFW data
missing_dates = 0
for _, row in fishing_agg.iterrows():
    t_key = pd.Timestamp(row["date"]).normalize()
    lat_key = float(round(row["grid_lat"], 6))
    lon_key = float(round(row["grid_lon"], 6))

    if t_key not in time_to_idx:
        missing_dates += 1
        continue

    t_idx = time_to_idx[t_key]
    lat_idx = lat_to_idx.get(lat_key)
    lon_idx = lon_to_idx.get(lon_key)

    if lat_idx is not None and lon_idx is not None:
        fishing_arr[t_idx, lat_idx, lon_idx] += row["fishing_effort"]

print(f"  Skipped records (date not in ocean data): {missing_dates}")

# Add fishing effort to merged dataset
merged["fishing_effort"] = xr.DataArray(
    fishing_arr,
    dims=["time", "latitude", "longitude"],
    coords={
        "time": merged.time,
        "latitude": merged.latitude,
        "longitude": merged.longitude,
    }
)

print(f"\n  Final variables: {list(merged.data_vars)}")
fishing_vals = merged["fishing_effort"].values
fishing_vals = fishing_vals[fishing_vals > 0]
if len(fishing_vals) > 0:
    print(f"  Fishing effort range: {fishing_vals.min():.2f} → {fishing_vals.max():.2f} hours")
    print(f"  Non-zero pixels: {len(fishing_vals):,}")
else:
    print("  ⚠️  Warning: all fishing effort values are zero — check GFW date range matches ocean data dates")

print("GFW dates sample:", fishing_agg["date"].head(3).tolist())
print("Ocean dates sample:", [str(t)[:10] for t in merged.time.values[:3]])

# ── Save merged (unnormalized) ─────────────────────────────────
# Remove depth completely regardless of size
drop_coords = [c for c in ["depth", "depth_2"] if c in merged.coords]
merged_save = merged.drop_vars(drop_coords) if drop_coords else merged

# Remove depth from dims if present
for dim in list(merged_save.dims):
    if "depth" in dim:
        merged_save = merged_save.squeeze(dim, drop=True)

merged_save.to_netcdf(f"{OUTPUT_DIR}/merged_raw.nc")
print("✅ Merged dataset saved → merged_raw.nc")

del bgc_filled, phy_filled, bgc_aligned, phy_aligned
gc.collect()

######################################################################################################
# step 9
# ──────────────────────────────────────────────────────────────
# Normalize every variable to [0, 1] range using MinMaxScaler.
# LSTM trains much better when all inputs are on the same scale.
# We save scalers so we can inverse-transform predictions later.
# ──────────────────────────────────────────────────────────────

import pickle

print("📏 Normalizing all variables to [0, 1]...")

merged_norm = merged.copy(deep=True)
scalers = {}

for var in merged.data_vars:
    raw = merged[var].values  # (time, lat, lon)
    shape = raw.shape
    flat = raw.flatten().reshape(-1, 1)  # flatten to (N, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    normalized = scaler.fit_transform(flat)  # scale to [0,1]

    merged_norm[var].values = normalized.reshape(shape).astype(np.float32)
    scalers[var] = scaler

    orig_min = float(np.nanmin(raw))
    orig_max = float(np.nanmax(raw))
    print(f"  {var:15s}: [{orig_min:.4f}, {orig_max:.4f}] → [0.000, 1.000]")

# ── Save normalized dataset and scalers ───────────────────────
merged_norm.to_netcdf(MERGED_FILE)
print(f"\n✅ Normalized dataset saved → {MERGED_FILE}")

with open(f"{OUTPUT_DIR}/scalers.pkl", "wb") as f:
    pickle.dump(scalers, f)
print("✅ Scalers saved → scalers.pkl  (needed to inverse-transform predictions)")

# ════════════════════════════════════════════════════════════════
# WEEKLY PIPELINE EXTENSION — appended after existing merge logic
# ════════════════════════════════════════════════════════════════

print("\n📅 Aggregating daily → weekly...")

merged = xr.open_dataset(MERGED_FILE)

# ── BLOCK A: Weekly aggregation ──────────────────────────────
# Ocean vars and fishing: weekly mean (preserves normalized scale)
ds_weekly = merged.resample(time="1W").mean()
merged.close()
n_t   = len(ds_weekly.time)
n_lat = len(ds_weekly.latitude)
n_lon = len(ds_weekly.longitude)
print(f"  Daily timesteps  : {len(xr.open_dataset(MERGED_FILE).time)}")
print(f"  Weekly timesteps : {n_t}  ({n_lat}×{n_lon} grid)")

# ── BLOCK B: Seasonal embedding ──────────────────────────────
import pandas as _pd
week_nums = _pd.DatetimeIndex(
    ds_weekly.time.values).isocalendar().week.values.astype("float32")

sin_s = np.sin(2 * np.pi * week_nums / 52).astype("float32")
cos_s = np.cos(2 * np.pi * week_nums / 52).astype("float32")

# Broadcast scalar-per-week → (n_t, n_lat, n_lon)
def _broadcast(arr_1d, dims, coords):
    return xr.DataArray(
        np.broadcast_to(
            arr_1d[:, None, None], (len(arr_1d), n_lat, n_lon)
        ).copy(),
        dims=dims, coords=coords
    )

ds_weekly["sin_seasonal"] = _broadcast(
    sin_s, ["time","latitude","longitude"], ds_weekly.coords)
ds_weekly["cos_seasonal"] = _broadcast(
    cos_s, ["time","latitude","longitude"], ds_weekly.coords)
print("  Seasonal sin/cos embeddings added.")

# ── BLOCK C: Save weekly dataset ─────────────────────────────
ds_weekly.to_netcdf(WEEKLY_FILE)
ds_weekly.close()
print(f"✅ Saved → {WEEKLY_FILE}")
print(f"   Variables: {list(xr.open_dataset(WEEKLY_FILE).data_vars)}")