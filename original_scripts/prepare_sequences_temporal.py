"""
prepare_sequences_temporal.py
Builds 20-feature temporal sequences for 09_weekly_temporal_lstm.ipynb
Features: 8 ocean (current) + 8 delta_1w (week-over-week change)
          + 2 seasonal + 2 regional = 20 total
Target: anomaly-based binarization (above rolling 4-week mean AND above training 75th pct)
"""

from original_scripts.config import *

N_ZONES  = 6
N_FEATS  = 20    # matches N_FEATURES_TEMPORAL

print("Loading weekly dataset...")
ds = xr.open_dataset(WEEKLY_FILE)
n_t   = len(ds.time)
n_lat = len(ds.latitude)
n_lon = len(ds.longitude)
N_PIX = n_lat * n_lon
N_LON = n_lon

lat_vals = ds.latitude.values
lon_vals = ds.longitude.values

FEATURE_VARS = ["dissic", "ph", "talk", "mlotst", "so", "to", "ugo", "vgo"]
FEATURE_VARS = [v for v in FEATURE_VARS if v in ds.data_vars]

# Stack ocean features: (n_t, n_lat, n_lon, 8) → (n_t, N_PIX, 8)
features_4d = np.stack([ds[v].values for v in FEATURE_VARS], axis=-1)
features    = features_4d.reshape(n_t, N_PIX, len(FEATURE_VARS)).astype(np.float32)

# Fishing flat: (n_t, N_PIX)
fishing_flat = ds['fishing_effort'].values.reshape(n_t, N_PIX).astype(np.float32)

# Seasonal embeddings: (n_t,)
sin_s = ds['sin_seasonal'].values[:, 0, 0].astype(np.float32)
cos_s = ds['cos_seasonal'].values[:, 0, 0].astype(np.float32)
ds.close()

# Load zone assignments
zone_labels = np.load(CLUSTER_TEMPORAL_LABELS)    # (n_active,)
active_idx  = np.load(CLUSTER_TEMPORAL_IDX)       # (n_active,)

n_train_weeks = int(n_t * 0.70)
n_val_weeks   = int(n_t * 0.15)
n_test_weeks  = n_t - n_train_weeks - n_val_weeks

print(f"Dataset: {n_t} weeks | train={n_train_weeks} val={n_val_weeks} test={n_test_weeks}")
print(f"Features per timestep: {N_FEATS}")

ZONE_NAMES = [
    "Arabian Sea", "Bay of Bengal", "Equatorial IO",
    "Western IO Somali", "Southern IO West", "Southern IO East"
]

os.makedirs(TEMPORAL_SEQ_DIR, exist_ok=True)

for c in range(N_ZONES):
    g_idx_c = active_idx[zone_labels == c]
    n_pix_c = len(g_idx_c)

    # ── Zone-averaged ocean features: (n_t, 8) ────────────────────
    feat_ocean = np.nanmean(features[:, g_idx_c, :], axis=1)   # (n_t, 8)
    feat_ocean = np.nan_to_num(feat_ocean, nan=0.0)

    # ── Regional embedding ─────────────────────────────────────────
    lat_idx_c   = g_idx_c // N_LON
    lon_idx_c   = g_idx_c %  N_LON
    lat_centroid = lat_vals[lat_idx_c].mean()
    lon_centroid = lon_vals[lon_idx_c].mean()
    lat_arr     = np.full(n_t, lat_centroid, dtype=np.float32)
    lon_arr     = np.full(n_t, lon_centroid, dtype=np.float32)

    # ── Anomaly from 4-week rolling mean (8 features) ────────────
    # rolling_mean[t] = mean of feat_ocean[t-4:t], no leakage
    rolling_mean_4w = np.zeros_like(feat_ocean)  # (n_t, 8)
    for t in range(n_t):
        start = max(0, t - 4)
        if t > 0:
            rolling_mean_4w[t] = feat_ocean[start:t].mean(axis=0)
        else:
            rolling_mean_4w[t] = feat_ocean[t]
    ocean_anomaly_4w = feat_ocean - rolling_mean_4w
    ocean_anomaly_4w = np.nan_to_num(ocean_anomaly_4w, nan=0.0)

    # Normalise anomaly to zero-mean, unit variance per feature
    anm_std = ocean_anomaly_4w[1:].std(axis=0, keepdims=True) + 1e-8
    ocean_anomaly_4w[1:] = ocean_anomaly_4w[1:] / anm_std

    # ── Linear slope over last 4 weeks (8 features) ────────────────
    # slope[t] = linear regression slope of feat_ocean[t-4:t] vs time
    from numpy.polynomial.polynomial import polyfit as polyfit1d

    ocean_slope_4w = np.zeros_like(feat_ocean)  # (n_t, 8)
    for t in range(4, n_t):
        window_vals = feat_ocean[t - 4:t]  # (4, 8)
        for f in range(window_vals.shape[1]):
            coefs = np.polyfit(np.arange(4), window_vals[:, f], 1)
            ocean_slope_4w[t, f] = coefs[0]  # slope only

    # Normalise slopes
    slope_std = ocean_slope_4w[4:].std(axis=0, keepdims=True) + 1e-8
    ocean_slope_4w[4:] = ocean_slope_4w[4:] / slope_std

    # ── Zone-level fishing lag features (2 features) ───────────────
    # fishing_zone_avg[t] = mean fishing effort over zone pixels at time t
    fishing_zone_avg = np.nanmean(
        np.nan_to_num(fishing_flat[:, g_idx_c], nan=0.0),
        axis=1)  # (n_t,)

    # Normalise by training max to keep in [0, 1]
    fishing_train_max = fishing_zone_avg[:n_train_weeks].max() + 1e-8
    fishing_zone_norm = (fishing_zone_avg / fishing_train_max).astype(np.float32)

    # Lag-1: fishing from previous week (direct temporal signal)
    fishing_lag1 = np.zeros(n_t, dtype=np.float32)
    fishing_lag1[1:] = fishing_zone_norm[:-1]

    # 4-week rolling mean of fishing
    fishing_rolling4 = np.zeros(n_t, dtype=np.float32)
    for t in range(n_t):
        start = max(0, t - 4)
        fishing_rolling4[t] = fishing_zone_norm[start:t].mean() if t > 0 else 0.0

    print(f"  Zone {c}: fishing_lag1 std={fishing_lag1.std():.4f} "
          f"(>0.01 = temporally varying ✅)")

    # ── Stack all 30 features: (n_t, 30) ─────────────────────────
    feat_c = np.column_stack([
        feat_ocean,  # 8  ocean current state
        ocean_anomaly_4w,  # 8  deviation from 4w rolling mean
        ocean_slope_4w,  # 8  4-week linear trend per ocean var
        fishing_lag1,  # 1  zone fishing 1 week ago
        fishing_rolling4,  # 1  zone fishing 4-week average
        # feat_sin,  # 1  seasonal sin
        sin_s,
        # feat_cos,  # 1  seasonal cos
        cos_s,
        lat_arr,  # 1  zone centroid lat
        lon_arr,  # 1  zone centroid lon
    ]).astype(np.float32)  # (n_t, 30)

    assert feat_c.shape == (n_t, 30), f"Shape mismatch: {feat_c.shape}"

    # ── Target: anomaly-based binarization ────────────────────────
    target_c = np.nan_to_num(fishing_flat[:, g_idx_c], nan=0.0)  # (n_t, n_pix_c)

    # 75th pct threshold from training period
    train_vals   = target_c[:n_train_weeks]
    nonzero_vals = train_vals[train_vals > 0]
    thresh_75    = float(np.percentile(nonzero_vals, 75)) if len(nonzero_vals) > 0 else 0.0

    # 4-week rolling mean per pixel (computed in-sequence, no future leakage)
    rolling_mean = np.zeros_like(target_c)                      # (n_t, n_pix_c)
    for t in range(n_t):
        start = max(0, t - 4)
        rolling_mean[t] = target_c[start:t].mean(axis=0) if t > 0 else 0.0

    # Positive = above 75th pct OR above rolling mean (OR logic: broader signal)
    y_thresh75 = (target_c > thresh_75).astype(np.float32)
    y_anomaly  = (target_c > rolling_mean + 1e-8).astype(np.float32)
    # Use OR: positive if EITHER condition is met → richer temporal signal
    y_bin_c    = np.clip(y_thresh75 + y_anomaly, 0, 1).astype(np.float32)

    pos_rate = float(y_bin_c[:n_train_weeks].mean())
    print(f"  Zone {c} ({ZONE_NAMES[c]}): pos_rate={pos_rate*100:.2f}% "
          f"thresh_75={thresh_75:.5f} n_pix={n_pix_c:,}")

    # ── Build sliding window sequences ────────────────────────────
    X_list, y_list = [], []
    for i in range(n_t - TIME_STEPS_WEEKLY):
        X_list.append(feat_c[i: i + TIME_STEPS_WEEKLY])       # (4, 20)
        y_list.append(y_bin_c[i + TIME_STEPS_WEEKLY])         # (n_pix_c,)

    X_all = np.array(X_list, dtype=np.float32)                # (n_samples, 4, 20)
    y_all = np.array(y_list, dtype=np.float32)                # (n_samples, n_pix_c)
    n_samples = len(X_all)

    # Chronological split
    n_tr = int(n_samples * 0.70)
    n_vl = int(n_samples * 0.15)

    X_train, y_train = X_all[:n_tr],            y_all[:n_tr]
    X_val,   y_val   = X_all[n_tr:n_tr+n_vl],  y_all[n_tr:n_tr+n_vl]
    X_test,  y_test  = X_all[n_tr+n_vl:],      y_all[n_tr+n_vl:]

    np.save(f"{TEMPORAL_SEQ_DIR}/X_train_c{c}.npy", X_train)
    np.save(f"{TEMPORAL_SEQ_DIR}/y_train_c{c}.npy", y_train)
    np.save(f"{TEMPORAL_SEQ_DIR}/X_val_c{c}.npy",   X_val)
    np.save(f"{TEMPORAL_SEQ_DIR}/y_val_c{c}.npy",   y_val)
    np.save(f"{TEMPORAL_SEQ_DIR}/X_test_c{c}.npy",  X_test)
    np.save(f"{TEMPORAL_SEQ_DIR}/y_test_c{c}.npy",  y_test)

np.save(f"{TEMPORAL_SEQ_DIR}/lat_grid.npy", lat_vals)
np.save(f"{TEMPORAL_SEQ_DIR}/lon_grid.npy", lon_vals)
print(f"\n✅ Temporal sequences saved → {TEMPORAL_SEQ_DIR}")
print(f"   Shape: ({n_tr}, {TIME_STEPS_WEEKLY}, {N_FEATS}) per zone")