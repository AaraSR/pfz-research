import xarray as xr
import numpy as np
import pandas as pd
import gc, os, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from dotenv import load_dotenv
from scipy.interpolate import griddata
from sklearn.preprocessing import MinMaxScaler

print("✅ All libraries imported successfully!")

# Load .env from project root (adjust if config.py is in a subdirectory)
load_dotenv(Path(__file__).resolve().parent / ".env")

# ── Credentials ───────────────────────────────────────────────
COPERNICUS_USERNAME = os.getenv("COPERNICUSMARINE_SERVICE_USERNAME", "")
COPERNICUS_PASSWORD = os.getenv("COPERNICUSMARINE_SERVICE_PASSWORD", "")
GFW_API_KEY         = os.getenv("GFW_API_KEY", "")


# ── Area of Interest ──────────────────────────────────────────
LAT_MIN, LAT_MAX = -16.130622, 25.673336
LON_MIN, LON_MAX =  55.300777, 102.726556

# ── Date range ────────────────────────────────────────────────
START_DATE = "2021-01-01"
END_DATE   = "2024-01-31"

# ── File Paths ───────────────────────────────────────────────
# For 2019 to 2024
BGC_FILE    = f"data/raw/bgc_data_{START_DATE[:4]}_{END_DATE[:4]}.nc"
PHY_FILE    = f"data/raw/phy_data_{START_DATE[:4]}_{END_DATE[:4]}.nc"
CHL_FILE    = f"data/raw/chl_data_{START_DATE[:4]}_{END_DATE[:4]}.nc"   # ← NEW: separate download for chl
GFW_FILE    = "data/raw/gfw_fishing.csv"
MERGED_FILE = "data/processed/merged_dataset.nc"
OUTPUT_DIR  = "data/processed/"

os.makedirs("data/raw",       exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models",         exist_ok=True)
os.makedirs("outputs",        exist_ok=True)

# ── Weekly pipeline constants ─────────────────────────────── ← NOW safe, OUTPUT_DIR exists
TIME_STEPS_WEEKLY = 4
N_CLUSTERS        = 6
N_FEATURES_WEEKLY = 12

WEEKLY_FILE             = os.path.join(OUTPUT_DIR, "merged_weekly.nc")
WEEKLY_SEQ_DIR          = os.path.join(OUTPUT_DIR, "weekly")
CLUSTER_TEMPORAL_LABELS = os.path.join(OUTPUT_DIR, "temporal_cluster_labels.npy")
CLUSTER_TEMPORAL_IDX    = os.path.join(OUTPUT_DIR, "temporal_cluster_active_idx.npy")

# ── Temporal feature pipeline (09_weekly_temporal_lstm) ──────────
N_FEATURES_TEMPORAL = 20        # 8 ocean + 8 delta_1w + 2 seasonal + 2 regional
TEMPORAL_SEQ_DIR    = os.path.join(OUTPUT_DIR, "weekly_temporal")
os.makedirs(TEMPORAL_SEQ_DIR, exist_ok=True)

# ── Per-pixel pipeline (10_perpixel_lstm) ────────────────────────
N_FEATURES_PERPIXEL = 33         # 26 base + 7 per-pixel spatial features
PERPIXEL_SEQ_DIR    = os.path.join(OUTPUT_DIR, "weekly_perpixel")
os.makedirs(PERPIXEL_SEQ_DIR, exist_ok=True)

# ── Per-pixel FINAL pipeline (10_perpixel_lstm_final) ─────────────
# UNCERTAINTY: TIME_STEPS_WEEKLY (=4) is kept unchanged for notebooks
# 08/09. Using a separate constant to avoid breaking earlier pipelines.
TIME_STEPS_PERPIXEL   = 8     # was 4 — increased for more temporal context
N_FEATURES_PERPIXEL   = 35    # was 33 — added per-pixel fishing_lag (2ch)
                              # was 34 — added freq_b
# PERPIXEL_FINAL_SEQ_DIR = os.path.join(OUTPUT_DIR, "weekly_perpixel_final")
# os.makedirs(PERPIXEL_FINAL_SEQ_DIR, exist_ok=True)

# Add immediately after the PERPIXEL_FINAL_SEQ_DIR line:
PERPIXEL_V2_SEQ_DIR = os.path.join(OUTPUT_DIR, "weekly_perpixel_v2")
os.makedirs(PERPIXEL_V2_SEQ_DIR, exist_ok=True)
# N_FEATURES_PERPIXEL and TIME_STEPS_PERPIXEL remain 34 and 8 — no change needed.
# Feature count is preserved: fishing lag channels [24:25] are continuous now,
# not binary, but the dimension count does not change.

os.makedirs(WEEKLY_SEQ_DIR, exist_ok=True)
print("✅ Paths and credentials set.")

if __name__ == '__main__':
    print("config.py ran successfully!")