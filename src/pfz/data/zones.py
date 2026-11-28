"""Fixed fishing-zone assignment for the earlier (zone-based) models.

Port of ``zone_assignment.py``. The final ST-UNet does *not* use zones; this is only
needed by the zone / per-pixel experiments (notebooks 07-13).

Active pixels = pixels with fishing effort in more than 5 % of the training weeks.
Each active pixel is assigned to one of six fixed boxes (priority order 3, 4, 5, 2, 0, 1);
pixels outside every box go to the nearest box centre.
"""
import numpy as np
import xarray as xr

from pfz.config import get_paths

ZONES = {
    0: {"name": "Arabian Sea",       "lon": (55, 77),  "lat": (5, 25)},
    1: {"name": "Bay of Bengal",     "lon": (77, 100), "lat": (5, 25)},
    2: {"name": "Equatorial IO",     "lon": (55, 100), "lat": (-5, 5)},
    3: {"name": "Western IO Somali", "lon": (55, 65),  "lat": (-5, 15)},
    4: {"name": "Southern IO West",  "lon": (55, 75),  "lat": (-16, -5)},
    5: {"name": "Southern IO East",  "lon": (75, 100), "lat": (-16, -5)},
}
N_ZONES = len(ZONES)
ZONE_NAMES = [ZONES[i]["name"] for i in range(N_ZONES)]
ASSIGNMENT_ORDER = [3, 4, 5, 2, 0, 1]  # zone 3/4 overlap -> zone 3 wins

# File names kept from the original project (they are confusingly called "temporal_cluster_*"
# but are written by zone_assignment.py).
LABELS_FILE = "temporal_cluster_labels.npy"
ACTIVE_IDX_FILE = "temporal_cluster_active_idx.npy"


def assign_zones(weekly_nc, train_frac=0.70, min_active_frac=0.05, verbose=True):
    """Return (zone_labels, active_idx) for the weekly dataset."""
    ds = xr.open_dataset(weekly_nc)
    n_t = len(ds.time)
    n_lon = len(ds.longitude)
    lat_vals = ds.latitude.values
    lon_vals = ds.longitude.values
    fishing_vals = ds["fishing_effort"].values
    ds.close()

    n_train_weeks = int(n_t * train_frac)
    fishing_flat = fishing_vals.reshape(n_t, -1)
    min_active = max(int(min_active_frac * n_train_weeks), 1)
    active_mask = (fishing_flat > 0).sum(axis=0) >= min_active
    active_idx = np.where(active_mask)[0]
    if verbose:
        print(f"Active pixels (>{min_active} weeks): {len(active_idx):,}")

    pix_lats = lat_vals[active_idx // n_lon]
    pix_lons = lon_vals[active_idx % n_lon]
    zone_labels = np.full(len(active_idx), -1, dtype=np.int32)

    for z_id in ASSIGNMENT_ORDER:
        z = ZONES[z_id]
        in_zone = ((pix_lons >= z["lon"][0]) & (pix_lons <= z["lon"][1]) &
                   (pix_lats >= z["lat"][0]) & (pix_lats <= z["lat"][1]))
        zone_labels[in_zone & (zone_labels == -1)] = z_id

    unassigned = zone_labels == -1
    if unassigned.sum() > 0:
        if verbose:
            print(f"  {unassigned.sum()} pixels outside all zones -> assigning to nearest")
        centroids = np.array([[(z["lat"][0] + z["lat"][1]) / 2, (z["lon"][0] + z["lon"][1]) / 2]
                              for z in ZONES.values()])
        for idx in np.where(unassigned)[0]:
            d = np.sqrt((centroids[:, 0] - pix_lats[idx]) ** 2 + (centroids[:, 1] - pix_lons[idx]) ** 2)
            zone_labels[idx] = int(np.argmin(d))
    assert (zone_labels == -1).sum() == 0, "Some pixels still unassigned!"

    if verbose:
        print(f"{'Zone':>4} {'Name':<22} {'Pixels':>8}")
        for z_id, z in ZONES.items():
            print(f"{z_id:>4} {z['name']:<22} {(zone_labels == z_id).sum():>8,}")
    return zone_labels, active_idx


def build_zones(cfg):
    """Compute zones from merged_weekly.nc and save them in the processed folder."""
    p = get_paths(cfg)["processed"]
    weekly_nc = p / cfg["preprocess"]["weekly_file"]
    labels, active = assign_zones(weekly_nc, train_frac=cfg["split"]["train"])
    np.save(p / LABELS_FILE, labels)
    np.save(p / ACTIVE_IDX_FILE, active)
    print(f"Saved {p / LABELS_FILE} and {p / ACTIVE_IDX_FILE}")
    return labels, active


def load_zones(cfg):
    """Load (zone_labels, active_idx); build them first if they do not exist yet."""
    p = get_paths(cfg)["processed"]
    if not (p / LABELS_FILE).exists() or not (p / ACTIVE_IDX_FILE).exists():
        build_zones(cfg)
    return np.load(p / LABELS_FILE), np.load(p / ACTIVE_IDX_FILE)
