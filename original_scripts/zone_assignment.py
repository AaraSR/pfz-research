from original_scripts.config import *
import xarray as xr
import numpy as np

# ── Professor-defined fixed fishing zones ─────────────────────────
ZONES = {
    0: {"name": "Arabian Sea",        "lon": (55,  77),  "lat": ( 5,  25)},
    1: {"name": "Bay of Bengal",      "lon": (77, 100),  "lat": ( 5,  25)},
    2: {"name": "Equatorial IO",      "lon": (55, 100),  "lat": (-5,   5)},
    3: {"name": "Western IO Somali",  "lon": (55,  65),  "lat": (-5,  15)},
    4: {"name": "Southern IO West",   "lon": (55,  75),  "lat": (-16, -5)},
    5: {"name": "Southern IO East",   "lon": (75, 100),  "lat": (-16, -5)},
}
N_ZONES = len(ZONES)

print("Loading weekly dataset...")
ds = xr.open_dataset(WEEKLY_FILE)
n_t   = len(ds.time)
n_lat = len(ds.latitude)
n_lon = len(ds.longitude)
N_LON = n_lon

lat_vals = ds.latitude.values    # (167,)
lon_vals = ds.longitude.values   # (189,)

# ── Strict mask: pixels active in >5% of training weeks ──────────
n_train_weeks = int(n_t * 0.70)
fishing_vals  = ds['fishing_effort'].values          # (n_t, n_lat, n_lon)
ds.close()

fishing_flat = fishing_vals.reshape(n_t, -1)         # (n_t, n_pix)
MIN_ACTIVE   = max(int(0.05 * n_train_weeks), 1)
active_mask  = (fishing_flat > 0).sum(axis=0) >= MIN_ACTIVE
active_idx   = np.where(active_mask)[0]              # global pixel indices

print(f"Active pixels (>{MIN_ACTIVE} weeks): {len(active_idx):,}")

# ── Assign each active pixel to a zone ────────────────────────────
lat_idx_all = active_idx // N_LON
lon_idx_all = active_idx % N_LON
pix_lats    = lat_vals[lat_idx_all]
pix_lons    = lon_vals[lon_idx_all]

zone_labels = np.full(len(active_idx), -1, dtype=np.int32)

# Priority assignment: Zone 3/4 overlap → Zone 3 wins (listed first)
# for z_id, z in ZONES.items():
ASSIGNMENT_ORDER = [3, 4, 5, 2, 0, 1]
for z_id in ASSIGNMENT_ORDER:
    z = ZONES[z_id]
    lon_lo, lon_hi = z["lon"]
    lat_lo, lat_hi = z["lat"]
    in_zone = (
        (pix_lons >= lon_lo) & (pix_lons <= lon_hi) &
        (pix_lats >= lat_lo) & (pix_lats <= lat_hi)
    )
    # Only assign if not already assigned
    unassigned = zone_labels == -1
    zone_labels[in_zone & unassigned] = z_id

# Fallback: assign unassigned pixels to nearest zone centroid
unassigned_mask = zone_labels == -1
if unassigned_mask.sum() > 0:
    print(f"  {unassigned_mask.sum()} pixels outside all zones → assigning to nearest")
    centroids = np.array([
        [(z["lat"][0]+z["lat"][1])/2, (z["lon"][0]+z["lon"][1])/2]
        for z in ZONES.values()
    ])
    for idx in np.where(unassigned_mask)[0]:
        dists = np.sqrt(
            (centroids[:,0] - pix_lats[idx])**2 +
            (centroids[:,1] - pix_lons[idx])**2
        )
        zone_labels[idx] = int(np.argmin(dists))

assert (zone_labels == -1).sum() == 0, "Some pixels still unassigned!"

# ── Print zone summary ────────────────────────────────────────────
print(f"\n{'Zone':>4} {'Name':<22} {'Pixels':>8} {'Lat':>15} {'Lon':>15}")
print("-" * 67)
for z_id, z in ZONES.items():
    count = (zone_labels == z_id).sum()
    print(f"{z_id:>4} {z['name']:<22} {count:>8,} "
          f"  {z['lat'][0]:>4}–{z['lat'][1]:>3}°N "
          f"  {z['lon'][0]:>4}–{z['lon'][1]:>3}°E")

# ── Save ──────────────────────────────────────────────────────────
np.save(CLUSTER_TEMPORAL_LABELS, zone_labels)    # reuses same config path
np.save(CLUSTER_TEMPORAL_IDX,    active_idx)
print(f"\n✅ zone_labels saved    → {CLUSTER_TEMPORAL_LABELS}")
print(f"✅ active_idx saved     → {CLUSTER_TEMPORAL_IDX}")