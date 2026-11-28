# prepare_sequences_perpixel.py — FINAL VERSION
# ─────────────────────────────────────────────────────────────────
# Changes from previous version:
#   CHANGED-1: TIME_STEPS = 8 (was 4)
#   CHANGED-2: fishing_lag is now truly per-pixel, not zone-averaged
#   CHANGED-3: feature layout: fishing_lag at ch [24:25], seasonal at [26:27]
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # CHANGED-4: N_FEATS = 34 (was 33)
#   CHANGED-4: N_FEATS = 35 (was 34) — added fish_freq as Channel 34
#   CHANGED-5: saves to PERPIXEL_FINAL_SEQ_DIR (was PERPIXEL_SEQ_DIR)
#   CHANGED-6: ever_active mask filters training/val to non-zero pixels
#   CHANGED-7: loop-based sequence builder (safer memory than vectorised)
#
# Feature layout (34 total):
#   [0:8]   per-pixel ocean current state
#   [8:16]  per-pixel 4w rolling anomaly (deviation from 4w mean)
#   [16:24] per-pixel 4w linear slope
#   [24]    per-pixel fishing_lag_1w  (previous week's fishing at this pixel)
#   [25]    per-pixel fishing_rolling_4w (4-week fishing rolling mean)
#   [26]    sin_seasonal
#   [27]    cos_seasonal
#   [28]    SST seasonal anomaly vs pixel-local climatology
#   [29]    pH seasonal anomaly vs pixel-local climatology (CHL proxy)
#            UNCERTAINTY: no direct CHL in dataset; 'ph' used as proxy.
#            Alternatives considered: 'dissic', 'talk'.
#   [30]    SST (to) Sobel gradient magnitude, normalised
#   [31]    SST (to) Sobel gradient direction, normalised to [-1,1]
#   [32]    per-pixel normalised latitude
#   [33]    per-pixel normalised longitude
#   [34]    per-pixel fishing frequency (fraction of training weeks with any fishing)
#            Range: [0, 1]. Constant across timesteps — same value every week.
#            Provides a hard historical prior: suppresses open-ocean pixels
#            that look oceanographically active but never historically fish.
# ─────────────────────────────────────────────────────────────────

# SOURCE NOTE: features are extracted from merged_weekly.nc using each
# pixel's exact (lat_i, lon_j) grid index — NOT zone-averaged.
# fishing_effort in merged_weekly.nc is normalised [0,1]; log1p is applied
# to this normalised value, which still gives continuous magnitude ordering.
# Raw un-normalised hours are in data/raw/gfw_fishing.csv but re-reading
# them here would break the minimal-change constraint.

from original_scripts.config import *
from scipy.ndimage import sobel as scipy_sobel
import pandas as pd

N_ZONES    = 6
TIME_STEPS = TIME_STEPS_PERPIXEL    # = 8 — CHANGED-1
N_FEATS    = N_FEATURES_PERPIXEL    # = 34 — CHANGED-4

# UNCERTAINTY: ocean variable names match the keys in merged_weekly.nc.
# These were confirmed present in preprocess.py.
# Alternative name for 'to': 'thetao', 'sst', 'temperature'.
OCEAN_VARS    = ["dissic", "ph", "talk", "mlotst", "so", "to", "ugo", "vgo"]
SST_VAR       = "to"      # surface temperature proxy for SST
CHL_PROXY_VAR = "ph"      # CHL proxy (pH rises in productive waters)

ZONE_NAMES = [
    "Arabian Sea", "Bay of Bengal", "Equatorial IO",
    "Western IO Somali", "Southern IO West", "Southern IO East"
]

# ── Load weekly NetCDF ────────────────────────────────────────────
# UNCERTAINTY: WEEKLY_FILE is defined in config.py as
# os.path.join(OUTPUT_DIR, "merged_weekly.nc").
# Alternative: MERGED_WEEKLY_FILE if config uses that name.
print("=" * 60)
print(f"Loading {WEEKLY_FILE} ...")
ds         = xr.open_dataset(WEEKLY_FILE)
n_t        = len(ds.time)
n_lat      = len(ds.latitude)
n_lon      = len(ds.longitude)
N_PIX      = n_lat * n_lon
N_LON      = n_lon   # used for pixel→(lat_i, lon_j) unpacking

lat_vals   = ds.latitude.values    # (n_lat,)
lon_vals   = ds.longitude.values   # (n_lon,)

OCEAN_VARS = [v for v in OCEAN_VARS if v in ds.data_vars]
print(f"Ocean variables confirmed in dataset: {OCEAN_VARS}")
assert SST_VAR in OCEAN_VARS,       f"SST variable '{SST_VAR}' not in dataset"
assert CHL_PROXY_VAR in OCEAN_VARS, f"CHL proxy '{CHL_PROXY_VAR}' not in dataset"

# Ocean feature 4D cube: (n_t, n_lat, n_lon, 8)
feat_4d    = np.stack(
    [ds[v].values for v in OCEAN_VARS], axis=-1
).astype(np.float32)

# SST and CHL maps for Sobel and seasonal anomaly
sst_idx    = OCEAN_VARS.index(SST_VAR)
chl_idx    = OCEAN_VARS.index(CHL_PROXY_VAR)
sst_maps   = feat_4d[:, :, :, sst_idx]   # (n_t, n_lat, n_lon)
chl_maps   = feat_4d[:, :, :, chl_idx]

# Fishing effort: (n_t, N_PIX)
fishing_flat = ds['fishing_effort'].values.reshape(n_t, N_PIX).astype(np.float32)

# Seasonal encoding: (n_t,)
week_nums  = pd.DatetimeIndex(
    ds.time.values).isocalendar().week.values.astype('float32')
sin_s      = np.sin(2 * np.pi * week_nums / 52).astype('float32')
cos_s      = np.cos(2 * np.pi * week_nums / 52).astype('float32')

ds.close()
print(f"Dataset shape: {n_t} weeks × {n_lat} lat × {n_lon} lon")
print(f"TIME_STEPS={TIME_STEPS}  N_FEATS={N_FEATS}")

# Chronological split sizes (weeks, not pixel-weeks)
n_train_weeks = int((n_t - TIME_STEPS) * 0.70)
n_val_weeks   = int((n_t - TIME_STEPS) * 0.15)
n_test_weeks  = (n_t - TIME_STEPS) - n_train_weeks - n_val_weeks

print(f"Sequence windows: train={n_train_weeks}  "
      f"val={n_val_weeks}  test={n_test_weeks}")

# ── Pre-compute SST Sobel gradients (full grid, all timesteps) ────
print("Computing SST Sobel gradients ...")
sst_grad_mag = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)
sst_grad_dir = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)
for t in range(n_t):
    gx = scipy_sobel(sst_maps[t], axis=1).astype(np.float32)
    gy = scipy_sobel(sst_maps[t], axis=0).astype(np.float32)
    sst_grad_mag[t] = np.sqrt(gx**2 + gy**2)
    sst_grad_dir[t] = np.arctan2(gy, gx)

gm_max         = sst_grad_mag[:n_train_weeks].max() + 1e-8
sst_grad_mag  /= gm_max           # normalise to [0,1] using training max
sst_grad_dir  /= np.pi            # normalise to [-1,1]
print("  Sobel done.")

# ── Grid normalised coordinates ───────────────────────────────────
lat_flat   = np.tile(lat_vals[:, np.newaxis], (1, n_lon)).flatten()
lon_flat   = np.tile(lon_vals[np.newaxis, :], (n_lat, 1)).flatten()
# lat_norm_g = ((lat_flat - lat_flat.min()) /
#                (lat_flat.ptp() + 1e-8)).astype(np.float32)  # (N_PIX,)
# lon_norm_g = ((lon_flat - lon_flat.min()) /
#                (lon_flat.ptp() + 1e-8)).astype(np.float32)  # (N_PIX,)

lat_norm_g = ((lat_flat - lat_flat.min()) /
               (lat_flat.max() - lat_flat.min() + 1e-8)).astype(np.float32)
lon_norm_g = ((lon_flat - lon_flat.min()) /
               (lon_flat.max() - lon_flat.min() + 1e-8)).astype(np.float32)

# ── Load zone assignments ─────────────────────────────────────────
# UNCERTAINTY: these are saved by zone_assignment.py under the config
# paths CLUSTER_TEMPORAL_LABELS / CLUSTER_TEMPORAL_IDX.
# The file names on disk are temporal_cluster_labels.npy and
# temporal_cluster_active_idx.npy — confusing names since these
# were actually written by zone_assignment.py, not temporal K-means.
zone_labels = np.load(CLUSTER_TEMPORAL_LABELS)   # (n_active,)
active_idx  = np.load(CLUSTER_TEMPORAL_IDX)      # (n_active,)

# ── 4-week slope kernel (vectorised over pixels and features) ─────
x_vec    = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
x_sq_sum = float(np.dot(x_vec, x_vec))   # = 5.0

# os.makedirs(PERPIXEL_FINAL_SEQ_DIR, exist_ok=True)
os.makedirs(PERPIXEL_V2_SEQ_DIR, exist_ok=True)
# UNCERTAINTY: PERPIXEL_V2_SEQ_DIR is defined in config.py as
# os.path.join(OUTPUT_DIR, "weekly_perpixel_v2").
# The old PERPIXEL_FINAL_SEQ_DIR is intentionally left untouched.

# ─────────────────────────────────────────────────────────────────
# Main per-zone loop
# ─────────────────────────────────────────────────────────────────
for c in range(N_ZONES):
    g_idx_c  = active_idx[zone_labels == c]   # global pixel indices
    n_pix_c  = len(g_idx_c)
    lat_idx_c = g_idx_c // N_LON              # row index into (n_lat, n_lon)
    lon_idx_c = g_idx_c %  N_LON              # col index

    print(f"\n{'='*62}")
    print(f"Zone {c} — {ZONE_NAMES[c]} | {n_pix_c:,} pixels")

    # ── True per-pixel ocean values: (n_t, n_pix_c, 8) ──────────
    # CHANGED-2: This was np.nanmean(..., axis=1) before (zone avg).
    # Now each pixel gets its own value from the 2D grid.
    ocean_px = feat_4d[:, lat_idx_c, lon_idx_c, :]   # (n_t, n_pix_c, 8)
    ocean_px = np.nan_to_num(ocean_px, nan=0.0)

    # ── Per-pixel 4w rolling anomaly: (n_t, n_pix_c, 8) ─────────
    roll4_mean = np.zeros_like(ocean_px)
    for t in range(n_t):
        start          = max(0, t - 4)
        roll4_mean[t]  = (ocean_px[start:t].mean(axis=0)
                          if t > 0 else ocean_px[t])
    ocean_anom = ocean_px - roll4_mean
    # anom_std   = ocean_anom[:n_train_weeks].std(axis=(0, 1), keepdims=True) + 1e-8
    # ocean_anom = (ocean_anom / anom_std).astype(np.float32)
    anom_std = ocean_anom[:n_train_weeks].std(axis=(0, 1), keepdims=True) + 1e-8
    ocean_anom = np.clip(ocean_anom / anom_std, -5.0, 5.0).astype(np.float32)

    # ── Per-pixel 4w linear slope: (n_t, n_pix_c, 8) ────────────
    ocean_slope = np.zeros_like(ocean_px)
    for t in range(4, n_t):
        window = ocean_px[t-4:t]                         # (4, n_pix_c, 8)
        ocean_slope[t] = (
            np.einsum('t,tpf->pf', x_vec, window) / x_sq_sum)
    # sl_std      = ocean_slope[4:n_train_weeks].std(
    #                 axis=(0, 1), keepdims=True) + 1e-8
    # ocean_slope = (ocean_slope / sl_std).astype(np.float32)
    sl_std = ocean_slope[4:n_train_weeks].std(axis=(0, 1), keepdims=True) + 1e-8
    ocean_slope = np.clip(ocean_slope / sl_std, -5.0, 5.0).astype(np.float32)

    # # ── Per-pixel fishing lag: (n_t, n_pix_c) ───────────────────
    # # CHANGED-2: was zone-average (scalar per timestep);
    # # now each pixel has its own fishing history.
    # fish_raw    = np.nan_to_num(
    #                 fishing_flat[:, g_idx_c], nan=0.0)    # (n_t, n_pix_c)
    # fish_max    = fish_raw[:n_train_weeks].max() + 1e-8
    # fish_norm   = (fish_raw / fish_max).astype(np.float32)
    #
    # fish_lag1   = np.zeros_like(fish_norm)
    # fish_lag1[1:] = fish_norm[:-1]                        # lag-1 per pixel
    #
    # fish_roll4  = np.zeros_like(fish_norm)
    # for t in range(n_t):
    #     start           = max(0, t - 4)
    #     fish_roll4[t]   = (fish_norm[start:t].mean(axis=0)
    #                        if t > 0 else 0.0)

    # ── Per-pixel CONTINUOUS fishing features: (n_t, n_pix_c) ───
    # Changed: log1p magnitude instead of normalised linear (avoids
    # binary-like saturation; preserves zero-vs-nonzero contrast).
    fish_raw = np.nan_to_num(
        fishing_flat[:, g_idx_c], nan=0.0)  # (n_t, n_pix_c)
    # log1p: preserves 0-pixels as 0, compresses large outliers
    fish_log1p = np.log1p(fish_raw).astype(np.float32)  # (n_t, n_pix_c)
    # Normalise by training max so values stay near [0, 1]
    # fish_log_max = fish_log1p[:n_train_weeks].max() + 1e-8
    # fish_log_norm = (fish_log1p / fish_log_max).astype(np.float32)

    # FIX: 99th percentile of nonzero training values replaces the global max.
    # The global max is dominated by 1 outlier pixel-week and squashes all other
    # active pixels to near-zero, killing regression gradients.
    # p99 normalization spreads the true active-pixel distribution across [0,1];
    # the 1% of extreme pixels are clipped to 1.0 — intentional and correct.
    # This fix also rescales Channels 24-25 (fish_lag1, fish_roll4) which share
    # this normalization, giving the LSTM a meaningful historical signal.
    _tr_flat = fish_log1p[:n_train_weeks].flatten()
    _tr_nz = _tr_flat[_tr_flat > 1e-6]
    fish_log_p99 = (float(np.percentile(_tr_nz, 99))
                    if len(_tr_nz) >= 100
                    else float(_tr_flat.max()))
    fish_log_p99 = max(fish_log_p99, 1e-8)
    fish_log_norm = np.clip(fish_log1p / fish_log_p99, 0.0, 1.0).astype(np.float32)
    # Save constant — needed for reverse-transform at inference if you want real hours
    np.save(f"{PERPIXEL_V2_SEQ_DIR}/fish_log_p99_c{c}.npy",
            np.array([fish_log_p99], dtype=np.float32))
    print(f"  p99={fish_log_p99:.5f} | "
          f"nz_median_before={float(np.median(_tr_nz)):.4f} | "
          f"nz_median_after={float(np.median(np.clip(_tr_nz / fish_log_p99, 0, 1))):.3f}")


    # Channel [24]: lag-1 — last week's log1p fishing magnitude per pixel
    fish_lag1 = np.zeros_like(fish_log_norm)
    fish_lag1[1:] = fish_log_norm[:-1]

    # Channel [25]: 4-week rolling mean of log1p magnitude per pixel
    fish_roll4 = np.zeros_like(fish_log_norm)
    for t in range(n_t):
        start = max(0, t - 4)
        fish_roll4[t] = (fish_log_norm[start:t].mean(axis=0)
                         if t > 0 else 0.0)
    # fish_log_norm kept for regression target construction below

    # ── SST seasonal anomaly per pixel: (n_t, n_pix_c) ──────────
    sst_px     = sst_maps[:, lat_idx_c, lon_idx_c]        # (n_t, n_pix_c)
    sst_clim   = np.zeros_like(sst_px)
    for w in range(1, 53):
        tr_mask = week_nums[:n_train_weeks] == w
        if tr_mask.sum() > 0:
            wk_mean = sst_px[:n_train_weeks][tr_mask].mean(axis=0)
            sst_clim[week_nums == w] = wk_mean
    # sst_sa  = (sst_px - sst_clim).astype(np.float32)
    # sst_sa /= (sst_sa[:n_train_weeks].std() + 1e-8)
    sst_sa = (sst_px - sst_clim).astype(np.float32)
    sst_std = sst_sa[:n_train_weeks].std(axis=0, keepdims=True) + 1e-8
    sst_sa = np.clip(sst_sa / sst_std, -5.0, 5.0).astype(np.float32)

    # ── CHL/pH seasonal anomaly per pixel: (n_t, n_pix_c) ───────
    chl_px     = chl_maps[:, lat_idx_c, lon_idx_c]
    chl_clim   = np.zeros_like(chl_px)
    for w in range(1, 53):
        tr_mask = week_nums[:n_train_weeks] == w
        if tr_mask.sum() > 0:
            chl_clim[week_nums == w] = \
                chl_px[:n_train_weeks][tr_mask].mean(axis=0)
    # chl_sa  = (chl_px - chl_clim).astype(np.float32)
    # chl_sa /= (chl_sa[:n_train_weeks].std() + 1e-8)
    chl_sa = (chl_px - chl_clim).astype(np.float32)
    chl_std = chl_sa[:n_train_weeks].std(axis=0, keepdims=True) + 1e-8
    chl_sa = np.clip(chl_sa / chl_std, -5.0, 5.0).astype(np.float32)

    # ── Sobel values at zone pixels: (n_t, n_pix_c) ─────────────
    grad_mag_px = sst_grad_mag[:, lat_idx_c, lon_idx_c].astype(np.float32)
    grad_dir_px = sst_grad_dir[:, lat_idx_c, lon_idx_c].astype(np.float32)

    # ── Per-pixel lat/lon: (n_pix_c,) broadcast to (n_t, n_pix_c)
    px_lat = lat_norm_g[g_idx_c]   # (n_pix_c,)
    px_lon = lon_norm_g[g_idx_c]
    px_lat_t = np.tile(px_lat[np.newaxis, :], (n_t, 1))   # (n_t, n_pix_c)
    px_lon_t = np.tile(px_lon[np.newaxis, :], (n_t, 1))

    # ── Binarised fishing target: (n_t, n_pix_c) ────────────────
    train_nz   = fish_raw[:n_train_weeks][fish_raw[:n_train_weeks] > 0]
    thresh_75  = float(np.percentile(train_nz, 75)) \
                 if len(train_nz) > 0 else 0.0
    y_bin_c    = (fish_raw > thresh_75).astype(np.float32)  # (n_t, n_pix_c)

    # ── Regression target: log1p fishing magnitude ───────────────
    # y_cont_c[t, p] = normalised log1p fishing hours at pixel p, week t
    # Used by the regression head of the dual-head model.
    # Shape: (n_t, n_pix_c) — same layout as y_bin_c.
    # UNCERTAINTY: fish_log_norm was computed in Edit C above.
    # If fishing_flat units differ from expected, check merged_weekly.nc
    # variable 'fishing_effort' normalisation in preprocess.py.
    y_cont_c = fish_log_norm  # (n_t, n_pix_c), dtype float32, range [0,1]

    # ── Ever-active mask — CHANGED-6 ────────────────────────────
    # Keep only pixels that had at least one fishing event in training.
    # NEVER filter test pixels — full map reconstruction needs all of them.
    ever_active = (fish_raw[:n_train_weeks] > 0).any(axis=0)  # (n_pix_c,)
    n_active    = ever_active.sum()

    # NEW: per-pixel fraction of training weeks with any fishing activity
    # Gives the LSTM a constant "historical prior" for each pixel.
    # A pixel that fished in 3% of training weeks will have fish_freq=0.03.
    # Used at inference to suppress rarely-fished pixels even when SST looks good.
    fish_freq = (fish_raw[:n_train_weeks] > 0).mean(axis=0).astype(np.float32)  # (n_pix_c,)
    np.save(f"{PERPIXEL_V2_SEQ_DIR}/fish_freq_c{c}.npy", fish_freq)
    print(f"  fish_freq: min={fish_freq.min():.4f} "
          f"median={float(np.median(fish_freq)):.4f} "
          f"max={fish_freq.max():.4f}")

    eff_pos     = float(y_bin_c[:n_train_weeks, ever_active].mean())
    print(f"  ever_active: {n_active:,}/{n_pix_c:,} "
          f"({n_active/n_pix_c*100:.1f}%) | "
          f"effective pos_rate={eff_pos*100:.2f}%")

    # ── Build sequences (week-by-week loop, memory-safe) ─────────
    # Training and val: ever_active pixels only
    # Test: ALL pixels (for map reconstruction)
    # X_train_list, y_train_list = [], []
    # X_val_list,   y_val_list   = [], []
    # X_test_list,  y_test_list  = [], []
    # (new updated for v2!)
    X_train_list, y_train_list, y_cont_train_list = [], [], []
    X_val_list, y_val_list, y_cont_val_list = [], [], []
    X_test_list, y_test_list, y_cont_test_list = [], [], []


    def extract_week_features(i, pix_mask=None):
        """
        Extract feature tensor for sequence window starting at week i.
        pix_mask: boolean (n_pix_c,) or None (= all pixels)
        Returns: (n_selected_pix, TIME_STEPS, 34)
        """
        sl = slice(i, i + TIME_STEPS)
        if pix_mask is None:
            idx = np.arange(n_pix_c)
        else:
            idx = np.where(pix_mask)[0]
        n_sel = len(idx)

        def px2d(arr2d):
            # arr2d: (TIME_STEPS, n_pix_c) → (n_sel, TIME_STEPS, 1)
            return arr2d[:, idx].T[:, :, np.newaxis]

        def px3d(arr3d):
            # arr3d: (TIME_STEPS, n_pix_c, 8) → (n_sel, TIME_STEPS, 8)
            return arr3d[:, idx, :].transpose(1, 0, 2)

        op    = px3d(ocean_px[sl])           # (n_sel, 8, 8)
        oa    = px3d(ocean_anom[sl])         # (n_sel, 8, 8)
        os_   = px3d(ocean_slope[sl])        # (n_sel, 8, 8)
        fl1   = px2d(fish_lag1[sl])          # (n_sel, 8, 1)
        fr4   = px2d(fish_roll4[sl])         # (n_sel, 8, 1)

        sin_b = np.broadcast_to(
            sin_s[sl][np.newaxis, :, np.newaxis],
            (n_sel, TIME_STEPS, 1)).copy()
        cos_b = np.broadcast_to(
            cos_s[sl][np.newaxis, :, np.newaxis],
            (n_sel, TIME_STEPS, 1)).copy()

        ssa   = px2d(sst_sa[sl])
        csa   = px2d(chl_sa[sl])
        gm    = px2d(grad_mag_px[sl])
        gd    = px2d(grad_dir_px[sl])

        la    = np.broadcast_to(
            px_lat[idx, np.newaxis, np.newaxis],
            (n_sel, TIME_STEPS, 1)).copy()
        lo    = np.broadcast_to(
            px_lon[idx, np.newaxis, np.newaxis],
            (n_sel, TIME_STEPS, 1)).copy()

        # Channel 34: per-pixel fishing frequency (constant across timesteps)
        freq_b = np.broadcast_to(
            fish_freq[idx, np.newaxis, np.newaxis],
            (n_sel, TIME_STEPS, 1)).copy()

        feat = np.concatenate(
            [op, oa, os_, fl1, fr4, sin_b, cos_b,
             ssa, csa, gm, gd, la, lo, freq_b], axis=-1)   # (n_sel, TIME_STEPS, 34)
        assert feat.shape[-1] == N_FEATS, \
            f"Feature count {feat.shape[-1]} != {N_FEATS}"
        return feat.astype(np.float32)

    for i in range(n_t - TIME_STEPS):
        tgt_week = i + TIME_STEPS   # target = the week AFTER the window

        # if i < n_train_weeks:
        #     X_train_list.append(extract_week_features(i, ever_active))
        #     y_train_list.append(
        #         y_bin_c[tgt_week, ever_active][:, np.newaxis])
        # elif i < n_train_weeks + n_val_weeks:
        #     X_val_list.append(extract_week_features(i, ever_active))
        #     y_val_list.append(
        #         y_bin_c[tgt_week, ever_active][:, np.newaxis])
        # else:
        #     X_test_list.append(extract_week_features(i, None))   # all pixels
        #     y_test_list.append(
        #         y_bin_c[tgt_week, :][:, np.newaxis])

        if i < n_train_weeks:
            X_train_list.append(extract_week_features(i, ever_active))
            y_train_list.append(
                y_bin_c[tgt_week, ever_active][:, np.newaxis])
            y_cont_train_list.append(
                y_cont_c[tgt_week, ever_active][:, np.newaxis])
        elif i < n_train_weeks + n_val_weeks:
            X_val_list.append(extract_week_features(i, ever_active))
            y_val_list.append(
                y_bin_c[tgt_week, ever_active][:, np.newaxis])
            y_cont_val_list.append(
                y_cont_c[tgt_week, ever_active][:, np.newaxis])
        else:
            X_test_list.append(extract_week_features(i, None))
            y_test_list.append(
                y_bin_c[tgt_week, :][:, np.newaxis])
            y_cont_test_list.append(
                y_cont_c[tgt_week, :][:, np.newaxis])

    # X_train = np.concatenate(X_train_list, axis=0)  # (n_tr * n_active, 8, 34)
    # y_train = np.concatenate(y_train_list, axis=0)
    # X_val   = np.concatenate(X_val_list,   axis=0)
    # y_val   = np.concatenate(y_val_list,   axis=0)
    # X_test  = np.concatenate(X_test_list,  axis=0)  # (n_test * n_pix_c, 8, 34)
    # y_test  = np.concatenate(y_test_list,  axis=0)
    #
    # print(f"  X_train: {X_train.shape}  pos={y_train.mean()*100:.2f}%")
    # print(f"  X_val  : {X_val.shape}")
    # print(f"  X_test : {X_test.shape}  (all {n_pix_c:,} pixels)")
    #
    # # ── Save ─────────────────────────────────────────────────────
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/X_train_c{c}.npy", X_train)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/y_train_c{c}.npy", y_train)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/X_val_c{c}.npy",   X_val)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/y_val_c{c}.npy",   y_val)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/X_test_c{c}.npy",  X_test)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/y_test_c{c}.npy",  y_test)
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/train_active_mask_c{c}.npy",
    #         ever_active)
    # # meta: [n_pix_c, n_active, n_tr_weeks, n_vl_weeks, n_test_weeks]
    # np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/meta_c{c}.npy",
    #         np.array([n_pix_c, n_active,
    #                   n_train_weeks, n_val_weeks, n_test_weeks],
    #                  dtype=np.int32))

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    y_c_train = np.concatenate(y_cont_train_list, axis=0)
    X_val = np.concatenate(X_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)
    y_c_val = np.concatenate(y_cont_val_list, axis=0)
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)
    y_c_test = np.concatenate(y_cont_test_list, axis=0)

    print(f"  X_train:  {X_train.shape}  "
          f"bin_pos={y_train.mean() * 100:.2f}%  "
          f"cont_mean={y_c_train.mean():.4f}")
    print(f"  X_val:    {X_val.shape}")
    print(f"  X_test:   {X_test.shape}  (all {n_pix_c:,} pixels)")

    # ── Save to PERPIXEL_V2_SEQ_DIR ───────────────────────────────
    # Old PERPIXEL_FINAL_SEQ_DIR is NOT touched.
    D = PERPIXEL_V2_SEQ_DIR
    np.save(f"{D}/X_train_c{c}.npy", X_train)
    np.save(f"{D}/y_train_c{c}.npy", y_train)  # binary
    np.save(f"{D}/y_cont_train_c{c}.npy", y_c_train)  # continuous
    np.save(f"{D}/X_val_c{c}.npy", X_val)
    np.save(f"{D}/y_val_c{c}.npy", y_val)  # binary
    np.save(f"{D}/y_cont_val_c{c}.npy", y_c_val)  # continuous
    np.save(f"{D}/X_test_c{c}.npy", X_test)
    np.save(f"{D}/y_test_c{c}.npy", y_test)  # binary (all px)
    np.save(f"{D}/y_cont_test_c{c}.npy", y_c_test)  # continuous (all px)
    np.save(f"{D}/train_active_mask_c{c}.npy", ever_active)
    np.save(f"{D}/meta_c{c}.npy",
            np.array([n_pix_c, n_active,
                      n_train_weeks, n_val_weeks, n_test_weeks],
                     dtype=np.int32))

# np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/lat_grid.npy", lat_vals)
# np.save(f"{PERPIXEL_FINAL_SEQ_DIR}/lon_grid.npy", lon_vals)
#
# print(f"\n{'='*62}")
# print(f"✅ Saved → {PERPIXEL_FINAL_SEQ_DIR}")
# print(f"   TIME_STEPS={TIME_STEPS} | N_FEATS={N_FEATS}")
# print(f"   Upload this folder to Google Drive before running notebook.")

np.save(f"{PERPIXEL_V2_SEQ_DIR}/lat_grid.npy", lat_vals)
np.save(f"{PERPIXEL_V2_SEQ_DIR}/lon_grid.npy", lon_vals)
print(f"\n{'='*62}")
print(f"✅ Saved → {PERPIXEL_V2_SEQ_DIR}")
print(f"   Files per zone: X_train, y_train, y_cont_train, X_val, y_val,")
print(f"   y_cont_val, X_test, y_test, y_cont_test, mask, meta")
print(f"   Upload weekly_perpixel_v2/ to Drive before running notebook.")