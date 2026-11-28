"""
Replaces prepare_sequences.py for the weekly pipeline. Save outputs to data/processed/weekly/.
"""

from original_scripts.config import *
N_ZONES = 6

FEATURE_VARS_W = ["dissic", "chl", "talk", "mlotst", "so",
                  "to", "ugo", "vgo", "sin_seasonal", "cos_seasonal"]
TARGET_VAR   = "fishing_effort"
TIME_STEPS   = 4   # 4 weeks lookback

OUTPUT_DIR_W = os.path.join(OUTPUT_DIR, "weekly")
os.makedirs(OUTPUT_DIR_W, exist_ok=True)

ds        = xr.open_dataset(WEEKLY_FILE)
n_t       = len(ds.time)
n_lat     = len(ds.latitude)
n_lon     = len(ds.longitude)
N_LON     = n_lon
n_pix     = n_lat * n_lon

# Load temporal cluster info
t_labels = np.load(CLUSTER_TEMPORAL_LABELS)   # (n_active,)
a_idx    = np.load(CLUSTER_TEMPORAL_IDX)      # (n_active,) global pixel indices

# Load and stack features: (n_t, n_lat, n_lon, 10) → (n_t, n_pix, 10)
feat_4d  = np.stack(
    [ds[v].values for v in FEATURE_VARS_W], axis=-1
).astype(np.float32)   # (n_t, n_lat, n_lon, 10)
feat_flat = feat_4d.reshape(n_t, n_pix, len(FEATURE_VARS_W))

# Regional embedding: append cluster centroid lat/lon (normalized) per pixel
lat_vals  = ds.latitude.values
lon_vals  = ds.longitude.values
ds.close()

# ── Load fishing separately after closing ds ─────────────────
import xarray as _xr
_ds_f = _xr.open_dataset(WEEKLY_FILE)
ds_fishing_flat = _ds_f['fishing_effort'].values\
                   .reshape(n_t, n_pix)          # (n_t, n_pix)
_ds_f.close()

lat_flat  = np.repeat(lat_vals, n_lon)   # (n_pix,)
lon_flat  = np.tile(lon_vals, n_lat)     # (n_pix,)

# Build per-cluster sequences
for c in range(N_ZONES):
    g_idx_c  = a_idx[t_labels == c]
    lat_idx_c = g_idx_c // N_LON
    lon_idx_c = g_idx_c % N_LON
    n_pix_c  = len(g_idx_c)

    # Cluster centroid embedding (normalized 0-1)
    c_lat = (lat_vals[lat_idx_c].mean() - lat_vals.min()) \
            / (lat_vals.max() - lat_vals.min())
    c_lon = (lon_vals[lon_idx_c].mean() - lon_vals.min()) \
            / (lon_vals.max() - lon_vals.min())

    # Regional features: cluster spatial avg + seasonal embedding
    # feat_flat[:, g_idx_c, :] shape: (n_t, n_pix_c, 10)
    # cluster avg over pixels → (n_t, 10)
    # feat_c_avg = feat_flat[:, g_idx_c, :].mean(axis=1)   # (n_t, 10)      # replacing this line for debugging
    feat_cluster = np.nanmean(feat_flat[:, g_idx_c, :], axis=1)
    feat_cluster = np.nan_to_num(feat_cluster, nan=0.0)  # kill any remaining NaN

    # Append regional embedding as constant features
    reg_embed  = np.full((n_t, 2), [c_lat, c_lon], dtype=np.float32)
    feat_c     = np.concatenate([feat_cluster, reg_embed], axis=1)  # (n_t, 12)

    # Target: weekly fishing per cluster pixel
    # target_c = ds_fishing_flat[:, g_idx_c]   # need fishing flat         # debugging reasons
    target_cluster = ds_fishing_flat[:, g_idx_c]
    target_cluster = np.nan_to_num(target_cluster, nan=0.0)

    # changes told by Claude for cell 15, 16 & 17 of '08_weekly_regional_lstm.ipynb'

    # 75th percentile threshold on training weeks only
    n_train_w = int(n_t * 0.70)
    train_vals = target_cluster[:n_train_w, :]
    nonzero_vals = train_vals[train_vals > 0]
    thresh_75 = float(np.percentile(nonzero_vals, 75)) if len(nonzero_vals) > 0 else 0.0
    print(f"  Zone {c}: 75th pct={thresh_75:.6f} | "
          f"pos before={(train_vals > 0).mean() * 100:.1f}% | "
          f"pos after={(train_vals > thresh_75).mean() * 100:.1f}%")

    # Sliding window sequences
    X_list, y_list = [], []
    for i in range(n_t - TIME_STEPS):
        X_list.append(feat_c[i: i + TIME_STEPS])         # (4, 12)
        # y_list.append(target_cluster[i + TIME_STEPS])           # (n_pix_c,)
        y_list.append((target_cluster[i + TIME_STEPS] > thresh_75).astype(np.float32))


    X_c = np.array(X_list, dtype=np.float32)
    y_c = np.array(y_list, dtype=np.float32)

    n_samp  = len(X_c)
    n_train = int(n_samp * 0.70)
    n_val   = int(n_samp * 0.15)

    np.save(f"{OUTPUT_DIR_W}/X_train_c{c}.npy", X_c[:n_train])
    np.save(f"{OUTPUT_DIR_W}/y_train_c{c}.npy", y_c[:n_train])
    np.save(f"{OUTPUT_DIR_W}/X_val_c{c}.npy",   X_c[n_train: n_train+n_val])
    np.save(f"{OUTPUT_DIR_W}/y_val_c{c}.npy",   y_c[n_train: n_train+n_val])
    np.save(f"{OUTPUT_DIR_W}/X_test_c{c}.npy",  X_c[n_train+n_val:])
    np.save(f"{OUTPUT_DIR_W}/y_test_c{c}.npy",  y_c[n_train+n_val:])

    print(f"Cluster {c}: {n_pix_c:,} px | "
          f"train={n_train} val={n_val} test={n_samp-n_train-n_val}")

np.save(f"{OUTPUT_DIR_W}/lat_grid.npy", lat_vals)
np.save(f"{OUTPUT_DIR_W}/lon_grid.npy", lon_vals)
print("✅ Weekly sequences saved to data/processed/weekly/")