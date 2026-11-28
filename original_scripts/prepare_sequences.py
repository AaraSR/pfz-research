from original_scripts.config import *

# step 10
# ──────────────────────────────────────────────────────────────
# LSTM Input Format: X of shape (samples, time_steps, features)
#
# Sliding window approach:
#   Given 7 days of ocean data → Predict fishing effort on day 8
#
#   Day 1  Day 2  Day 3  Day 4  Day 5  Day 6  Day 7  | Day 8 (TARGET)
#   [f1]   [f1]   [f1]   [f1]   [f1]   [f1]   [f1]  | [effort]
#
# We flatten the spatial dimensions (lat × lon) into pixels.
# Each pixel gets its own time series.
# ──────────────────────────────────────────────────────────────

print("⏱️  Creating LSTM time-series sequences...")

# ── Load normalized merged dataset ────────────────────────────
ds = xr.open_dataset(MERGED_FILE)

# ── Choose feature variables (input to LSTM) ───────────────────
FEATURE_VARS = ["dissic", "ph", "talk", "mlotst", "so", "to", "ugo", "vgo"]

# # For TRACK B:
# FEATURE_VARS = ["dissic", "ph", "talk", "mlotst", "so", "to", "ugo", "vgo", "zo"]

TARGET_VAR = "fishing_effort"
TIME_STEPS = 7  # use 7 days of history to predict next day

# Ensure all variables exist
FEATURE_VARS = [v for v in FEATURE_VARS if v in ds.data_vars]
print(f"  Feature variables : {FEATURE_VARS}")
print(f"  Target variable   : {TARGET_VAR}")
print(f"  Time steps (window): {TIME_STEPS} days")

n_time = len(ds.time)
n_lat = len(ds.latitude)
n_lon = len(ds.longitude)
n_feat = len(FEATURE_VARS)
n_pix = n_lat * n_lon

print(f"\n  Dataset dimensions: time={n_time}, lat={n_lat}, lon={n_lon}")
print(f"  Spatial pixels    : {n_pix:,}")
print(f"  Feature count     : {n_feat}")

# ── Stack features: shape (time, lat, lon, n_features) → (time, n_pixels, n_features)
print("\n  Stacking feature arrays...")
features_4d = np.stack(
    [ds[v].values for v in FEATURE_VARS],
    axis=-1
)  # shape: (time, lat, lon, n_features)

features = features_4d.reshape(n_time, n_pix, n_feat).astype(np.float32)
# shape: (time, n_pixels, n_features)

# ── Stack target: shape (time, lat, lon) → (time, n_pixels)
target = ds[TARGET_VAR].values.reshape(n_time, n_pix).astype(np.float32)
# shape: (time, n_pixels)

print(f"  Features array : {features.shape}")
print(f"  Target array   : {target.shape}")


def create_sequences(features, target, time_steps=7):
    """
    Build sliding-window sequences for LSTM training.

    For each position i:
        X[i] = features[i : i+time_steps]      shape: (time_steps, n_pixels, n_features)
        y[i] = target[i + time_steps]           shape: (n_pixels,)

    Parameters:
        features   : np.ndarray (n_time, n_pixels, n_features)
        target     : np.ndarray (n_time, n_pixels)
        time_steps : int, length of the lookback window

    Returns:
        X : np.ndarray (n_samples, time_steps, n_features)  — per-pixel averaged
        y : np.ndarray (n_samples, n_pixels)
    """
    X_list, y_list = [], []

    for i in range(n_time - time_steps):
        window = features[i: i + time_steps]  # (time_steps, n_pix, n_feat)
        # Average over pixels → (time_steps, n_features)
        # Gives one global feature vector per day
        # Alternative: train per-pixel (much more RAM — avoid on 8GB)
        X_list.append(window.mean(axis=1))  # (time_steps, n_features)
        y_list.append(target[i + time_steps])  # (n_pixels,)

    X = np.array(X_list, dtype=np.float32)  # (samples, time_steps, n_features)
    y = np.array(y_list, dtype=np.float32)  # (samples, n_pixels)
    return X, y

# # Retraining for better LSTM model
# def create_sequences(features, target, time_steps=7):
#     X_list, y_list = [], []
#
#     lon_m, lat_m = np.meshgrid(ds.longitude.values, ds.latitude.values)
#     lat_f = (lat_m.flatten() - float(ds.latitude.min())) / \
#             float(ds.latitude.max() - ds.latitude.min())   # normalize 0-1
#     lon_f = (lon_m.flatten() - float(ds.longitude.min())) / \
#             float(ds.longitude.max() - ds.longitude.min()) # normalize 0-1
#
#     for i in range(n_time - time_steps):
#         window = features[i: i + time_steps]       # (T, n_pix, n_feat)
#         ocean_vec = window.mean(axis=1)            # (T, n_feat)
#
#         # Spatial proxy: center of mass of fishing in lookback window
#         fishing_lookback = target[i: i + time_steps].mean(axis=0)  # (n_pix,)
#         fishing_mask = fishing_lookback > 0
#
#         if fishing_mask.sum() > 0:
#             weights  = fishing_lookback[fishing_mask]
#             sp_lat   = float(np.average(lat_f[fishing_mask], weights=weights))
#             sp_lon   = float(np.average(lon_f[fishing_mask], weights=weights))
#         else:
#             sp_lat, sp_lon = 0.5, 0.5   # center of AOI as default
#
#         sp_vec = np.full((time_steps, 2), [sp_lat, sp_lon], dtype=np.float32)
#         X_list.append(np.concatenate([ocean_vec, sp_vec], axis=1))  # (T, 10)
#         y_list.append(target[i + time_steps])
#
#     return (np.array(X_list, dtype=np.float32),
#             np.array(y_list, dtype=np.float32))


print("\n  Building sliding window sequences...")
X, y = create_sequences(features, target, time_steps=TIME_STEPS)

print(f"\n  ✅ Sequences created!")
print(f"  X shape: {X.shape}  → (samples, {TIME_STEPS} days, {n_feat} features)")
print(f"  y shape: {y.shape}  → (samples, {n_pix} pixels)")

##########################################################################################################
# step 11
# ──────────────────────────────────────────────────────────────
# IMPORTANT: Split chronologically — do NOT shuffle!
# If you shuffle, future data leaks into training → fake accuracy.
#
#   |─── 70% Train ───|── 15% Val ──|── 15% Test ──|
#   Jan              Sep           Oct            Dec
# ──────────────────────────────────────────────────────────────

n_samples = len(X)
n_train   = int(n_samples * 0.70)
n_val     = int(n_samples * 0.15)
n_test    = n_samples - n_train - n_val

X_train = X[:n_train]
y_train = y[:n_train]

X_val   = X[n_train : n_train + n_val]
y_val   = y[n_train : n_train + n_val]

X_test  = X[n_train + n_val :]
y_test  = y[n_train + n_val :]

print("✂️  Chronological train/val/test split:")
print(f"  Total samples : {n_samples}")
print(f"  Train samples : {n_train}  ({n_train/n_samples*100:.1f}%)")
print(f"  Val samples   : {n_val}    ({n_val/n_samples*100:.1f}%)")
print(f"  Test samples  : {n_test}   ({n_test/n_samples*100:.1f}%)")
print()
print(f"  X_train : {X_train.shape}  |  y_train : {y_train.shape}")
print(f"  X_val   : {X_val.shape}    |  y_val   : {y_val.shape}")
print(f"  X_test  : {X_test.shape}   |  y_test  : {y_test.shape}")

# # ── Save all arrays ────────────────────────────────────────────
# np.save(f"{OUTPUT_DIR}/X_train.npy", X_train)
# np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
# np.save(f"{OUTPUT_DIR}/X_val.npy",   X_val)
# np.save(f"{OUTPUT_DIR}/y_val.npy",   y_val)
# np.save(f"{OUTPUT_DIR}/X_test.npy",  X_test)
# np.save(f"{OUTPUT_DIR}/y_test.npy",  y_test)
#
# # Save grid info for map reconstruction later
# np.save(f"{OUTPUT_DIR}/lat_grid.npy", ds.latitude.values)
# np.save(f"{OUTPUT_DIR}/lon_grid.npy", ds.longitude.values)
#
# print("\n✅ All arrays saved to data/processed/")
# print("   X_train.npy  y_train.npy")
# print("   X_val.npy    y_val.npy")
# print("   X_test.npy   y_test.npy")
# print("   lat_grid.npy lon_grid.npy")

##################################################################################################
# # For TRACK B, with 'zo' feature
# # ── Save all arrays ────────────────────────────────────────────
# # ADD this line before the np.save calls:
# OUTPUT_DIR_ZO = OUTPUT_DIR.replace("processed", "processed/zo_features")
# os.makedirs(OUTPUT_DIR_ZO, exist_ok=True)
#
# np.save(f"{OUTPUT_DIR_ZO}/X_train_zo.npy", X_train)
# np.save(f"{OUTPUT_DIR_ZO}/y_train_zo.npy", y_train)
# np.save(f"{OUTPUT_DIR_ZO}/X_val_zo.npy",   X_val)
# np.save(f"{OUTPUT_DIR_ZO}/y_val_zo.npy",   y_val)
# np.save(f"{OUTPUT_DIR_ZO}/X_test_zo.npy",  X_test)
# np.save(f"{OUTPUT_DIR_ZO}/y_test_zo.npy",  y_test)
# np.save(f"{OUTPUT_DIR_ZO}/lat_grid.npy",   ds.latitude.values)
# np.save(f"{OUTPUT_DIR_ZO}/lon_grid.npy",   ds.longitude.values)
#
# print(f"\n✅ zo-feature arrays saved to data/processed/zo_features/")


##################################################################################################
# # For TRACK B, without 'zo' feature (total 8 features now)
#
# OUTPUT_DIR_SP = OUTPUT_DIR.replace("processed", "processed/spatial_features")
# os.makedirs(OUTPUT_DIR_SP, exist_ok=True)
#
# np.save(f"{OUTPUT_DIR_SP}/X_train_sp.npy", X_train)
# np.save(f"{OUTPUT_DIR_SP}/y_train_sp.npy", y_train)
# np.save(f"{OUTPUT_DIR_SP}/X_val_sp.npy",   X_val)
# np.save(f"{OUTPUT_DIR_SP}/y_val_sp.npy",   y_val)
# np.save(f"{OUTPUT_DIR_SP}/X_test_sp.npy",  X_test)
# np.save(f"{OUTPUT_DIR_SP}/y_test_sp.npy",  y_test)
# np.save(f"{OUTPUT_DIR_SP}/lat_grid.npy",   ds.latitude.values)
# np.save(f"{OUTPUT_DIR_SP}/lon_grid.npy",   ds.longitude.values)
#
# print(f"✅ Saved to data/processed/spatial_features/")
# print(f"   X_train shape: {X_train.shape}  ← must be (251, 7, 10)")