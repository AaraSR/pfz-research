# extract_monthly_climatology.py
# Run in PyCharm locally. No GPU needed. ~1-2 min on 8GB RAM.
# Output: two .npy files to upload to Google Drive.

import numpy as np
import xarray as xr
import pandas as pd
import os

# ── Update these two paths ────────────────────────────────────────
NC_PATH   = r'data/raw/merged_dataset.nc'   # your local path to the .nc file
OUT_DIR   = r'output_npy'                   # where to save the .npy files
# ─────────────────────────────────────────────────────────────────

# These must match your notebook — change if your split differs
N_LAT, N_LON = 167, 189
TIME_STEPS   = 8

# n_tr_w: load from your meta file OR hardcode from Cell 2 output
# Run Cell 2 in the notebook first, check the printed n_tr_w value, paste here.
# Example: if Cell 2 prints "split: train=105  val=23  test=23" → n_tr_w=105
n_tr_w = 105   # ← REPLACE with your actual value before running

assert n_tr_w is not None, "Set n_tr_w from your Cell 2 output before running"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Opening {NC_PATH} ...")
ds = xr.open_dataset(NC_PATH)
time_coord    = pd.DatetimeIndex(ds.time.values)
n_t           = len(time_coord)
months_array  = np.array([t.month for t in time_coord], dtype=np.int32)
fishing_full  = ds['fishing_effort'].values.astype(np.float32)   # (n_t, H, W)
ds.close()

print(f"Dataset: n_t={n_t}  shape={fishing_full.shape}  months={np.unique(months_array)}")

# Training period only (no data leakage)
train_end             = min(n_tr_w + TIME_STEPS, n_t)
fish_freq_monthly     = np.zeros((12, N_LAT, N_LON), dtype=np.float32)
month_counts          = np.zeros(12, dtype=np.int32)

for w in range(train_end):
    m = months_array[w] - 1   # 0-indexed
    fish_freq_monthly[m] += fishing_full[w]
    month_counts[m] += 1

fish_freq_global = fish_freq_monthly.sum(axis=0) / np.maximum(month_counts.sum(), 1)
for m in range(12):
    if month_counts[m] > 0:
        fish_freq_monthly[m] /= month_counts[m]
    else:
        print(f"  Month {m+1}: no training weeks — using global fallback")
        fish_freq_monthly[m] = fish_freq_global

out_clim    = os.path.join(OUT_DIR, 'fish_freq_monthly.npy')
out_months  = os.path.join(OUT_DIR, 'months_array.npy')
np.save(out_clim,   fish_freq_monthly)
np.save(out_months, months_array)

print(f"\nfish_freq_monthly.npy: {fish_freq_monthly.shape}  "
      f"range=[{fish_freq_monthly.min():.4f},{fish_freq_monthly.max():.4f}]")
print(f"months_array.npy:      {months_array.shape}  "
      f"unique={np.unique(months_array)}")
print(f"\nSaved to: {OUT_DIR}")
print("Upload both .npy files to your Drive under:")
print("  PFZ_Research/data/processed/v2_convlstm/")