"""ST-UNet V4 - the FINAL model of the paper (IEEE AIDML 2026).

Port of the executable cells of ``colab_notebooks/14_st_unet.ipynb`` (cell numbers in the
comments refer to that notebook). The notebook is the source of truth; where it differs
from the paper see ``inconsistency.md``.

Input : (B, 7 weeks, H, W, 7 channels)   ch0 = fish_roll4, ch1-6 = to, chl, ugo, vgo, mlotst, so
Output: (B, H, W, 1)                      probability that the pixel is a PFZ next week
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (BatchNormalization, Concatenate, Conv2D, Conv3D, ConvLSTM2D,
                                     Cropping2D, Input, MaxPooling2D, Reshape, TimeDistributed,
                                     UpSampling2D, ZeroPadding2D)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from pfz import metrics as M
from pfz import plots
from pfz.config import get_paths, model_cfg
from pfz.utils import (history_to_dict, limit_tf_memory_growth, save_json, set_seed, write_run_info)

NAME = "st_unet"
STATUS = "final"
SOURCE_NOTEBOOKS = ["colab_notebooks/14_st_unet.ipynb"]
SUMMARY = "Spatiotemporal U-Net V4 (final model)"


# =============================================================================
# Data  (notebook cell 2)
# =============================================================================
def split_bounds(n_t, time_steps, train_frac, val_frac):
    """Chronological split of the sequences (not of the raw weeks), as in cell 2."""
    n_seq = n_t - time_steps
    n_trs = int(n_seq * train_frac)
    n_vls = int(n_seq * val_frac)
    return n_trs, n_vls, n_seq - n_trs - n_vls


def load_feature_maps(cfg):
    """Read merged_weekly.nc and build (feat_maps, gt_maps, fishing, grids, thresh_75, split).

    feat_maps: (n_weeks, H, W, 7) float32 = [fish_roll4, to, chl, ugo, vgo, mlotst, so]
    gt_maps  : (n_weeks, H, W) binary, fishing_effort > 75th percentile of non-zero training weeks
    """
    mc = model_cfg(cfg, NAME)
    weekly_nc = get_paths(cfg)["processed"] / cfg["preprocess"]["weekly_file"]
    if not weekly_nc.exists():
        raise FileNotFoundError(f"{weekly_nc} not found. Run `python -m pfz preprocess` first.")

    ds = xr.open_dataset(weekly_nc)
    n_t = len(ds.time)
    phys_vars = mc["phys_vars"]
    missing = [v for v in phys_vars if v not in ds.data_vars]
    if missing:  # the notebook only printed a warning, but the stack below would then fail anyway
        raise KeyError(f"merged_weekly.nc is missing variables {missing}. Available: {list(ds.data_vars)}")
    lat_grid, lon_grid = ds["latitude"].values, ds["longitude"].values
    n_lat, n_lon = len(lat_grid), len(lon_grid)

    phys_maps = np.stack([np.nan_to_num(ds[v].values.astype(np.float32), nan=0.0) for v in phys_vars], axis=-1)
    fishing = np.nan_to_num(ds["fishing_effort"].values.astype(np.float32), nan=0.0)
    ds.close()

    # fish_roll4: trailing 4-week mean (min_periods=1 -> shorter window at the start)
    fish_flat = fishing.reshape(n_t, -1)
    fish_roll = (pd.DataFrame(fish_flat).rolling(mc["rolling_weeks"], min_periods=1).mean()
                 .values.reshape(n_t, n_lat, n_lon).astype(np.float32))
    feat_maps = np.concatenate([fish_roll[:, :, :, np.newaxis], phys_maps], axis=-1)
    assert feat_maps.shape == (n_t, n_lat, n_lon, len(phys_vars) + 1), f"Shape mismatch: {feat_maps.shape}"
    assert not np.isnan(feat_maps).any(), "NaN in feat_maps"

    # raw-week split is only used for the GT threshold (cell 2)
    n_tr_w = int(n_t * cfg["split"]["train"])
    n_vl_w = int(n_t * cfg["split"]["val"])
    n_ts_w = n_t - n_tr_w - n_vl_w
    train_fish = fishing[:n_tr_w].flatten()
    nonzero_tr = train_fish[train_fish > 0]
    thresh_75 = float(np.percentile(nonzero_tr, mc["gt_percentile"])) if len(nonzero_tr) > 0 else 0.0
    gt_maps = (fishing > thresh_75).astype(np.float32)

    # one-week-lag persistence maps: pers_all[j] = gt[j-1]
    pers_all = np.concatenate([gt_maps[:1], gt_maps[:-1]], axis=0)
    return {"feat_maps": feat_maps, "gt_maps": gt_maps, "pers_all": pers_all, "fishing": fishing,
            "lat_grid": lat_grid, "lon_grid": lon_grid, "thresh_75": thresh_75,
            "week_split": (n_tr_w, n_vl_w, n_ts_w), "n_t": n_t}


def make_sequences(data, cfg, split):
    """Sliding windows for one split ('train' | 'val' | 'test').

    Equivalent to slicing the full ``build_st_sequences`` output of cell 2, but without
    materialising all sequences at once.
    Returns X (n, T, H, W, C), y (n, H, W, 1), pers (n, H, W) and the first sequence index.
    """
    mc = model_cfg(cfg, NAME)
    T = mc["time_steps"]
    n_trs, n_vls, n_tss = split_bounds(data["n_t"], T, cfg["split"]["train"], cfg["split"]["val"])
    start, count = {"train": (0, n_trs), "val": (n_trs, n_vls), "test": (n_trs + n_vls, n_tss)}[split]
    feat, gt = data["feat_maps"], data["gt_maps"]
    X = np.stack([feat[i:i + T] for i in range(start, start + count)], axis=0).astype(np.float32)
    y = np.stack([gt[i + T, :, :, np.newaxis] for i in range(start, start + count)], axis=0).astype(np.float32)
    pers = data["pers_all"][T + start: T + start + count].astype(np.float32)
    return X, y, pers, start


def prepare(cfg):
    """Cache the test sequences and split info (same files as notebook cell 2 wrote)."""
    data = load_feature_maps(cfg)
    mc = model_cfg(cfg, NAME)
    out_dir = get_paths(cfg)["processed"] / "st_unet"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_trs, n_vls, n_tss = split_bounds(data["n_t"], mc["time_steps"], cfg["split"]["train"], cfg["split"]["val"])
    X_ts, y_ts, pers_ts, _ = make_sequences(data, cfg, "test")
    np.savez_compressed(out_dir / "sequences.npz", X_ts=X_ts, y_ts=y_ts, pers_ts=pers_ts,
                        thresh=np.array([data["thresh_75"]]))
    n_tr_w, n_vl_w, n_ts_w = data["week_split"]
    np.save(out_dir / "gt_tr_weeks.npy", data["gt_maps"][:n_tr_w])
    np.save(out_dir / "split.npy", np.array([n_tr_w, n_vl_w, n_ts_w, n_trs, n_vls, n_tss]))
    print(f"Cached test sequences in {out_dir}  (weeks={data['n_t']}, "
          f"sequences train/val/test = {n_trs}/{n_vls}/{n_tss}, thresh_75={data['thresh_75']:.6f})")
    return out_dir


# =============================================================================
# Model  (notebook cell 3)
# =============================================================================
class HistoryChannelDropout(tf.keras.layers.Layer):
    """Zeros channel 0 (fish_roll4) for a random subset of *samples* while training."""

    def __init__(self, history_channels=(0,), drop_prob=0.20, **kwargs):
        super().__init__(**kwargs)
        self.history_channels = list(history_channels)
        self.drop_prob = float(drop_prob)

    def call(self, inputs, training=None):
        if not training:
            return inputs
        batch_size = tf.shape(inputs)[0]
        sample_drop = tf.cast(tf.random.uniform([batch_size]) < self.drop_prob,
                              inputs.dtype)[:, None, None, None, None]
        C = inputs.shape[-1]
        mask = sum(tf.one_hot(ch, C, dtype=inputs.dtype) for ch in self.history_channels)
        return inputs * (1.0 - sample_drop * mask)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"history_channels": self.history_channels, "drop_prob": self.drop_prob})
        return cfg


class TakeLastTimestep(tf.keras.layers.Layer):
    """Last timestep of (B, T, H, W, C). Not used in the V4 graph; kept so older checkpoints load."""

    def call(self, x):
        return x[:, -1, :, :, :]

    def get_config(self):
        return super().get_config()


def make_st_unet(h, w, time_steps=7, n_channels=7, history_dropout=0.45, embedder_filters=8,
                 encoder_filters=(16, 32), bottleneck_filters=64, recurrent_dropout=0.2):
    """ST-UNet V4: 2-level encoder, Conv3D temporal skips, ConvLSTM2D bottleneck at 1/4 resolution.

    Height / width are zero-padded up to a multiple of 8 and cropped back at the end
    (167x189 -> 168x192 for the real grid).
    """
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    h_pad, w_pad = h + pad_h, w + pad_w
    f1, f2 = encoder_filters

    inp = Input(shape=(time_steps, h, w, n_channels), name="spatial_seq")
    x = HistoryChannelDropout(history_channels=(0,), drop_prob=history_dropout, name="ch_dropout")(inp)
    x = TimeDistributed(ZeroPadding2D(((0, pad_h), (0, pad_w))), name="input_pad")(x)
    x = Conv3D(embedder_filters, kernel_size=(1, 1, 1), activation="relu", padding="same", name="embedder")(x)

    # encoder level 1 + temporal skip (kernel (T,1,1) collapses the 7 weeks)
    e1 = TimeDistributed(Conv2D(f1, 3, activation="relu", padding="same"), name="enc1_conv")(x)
    sk1 = Conv3D(f1, kernel_size=(time_steps, 1, 1), activation="relu", padding="valid", name="skip1_agg")(e1)
    sk1 = Reshape((h_pad, w_pad, f1), name="skip1")(sk1)
    e1p = TimeDistributed(MaxPooling2D(2), name="enc1_pool")(e1)

    # encoder level 2 + temporal skip
    e2 = TimeDistributed(Conv2D(f2, 3, activation="relu", padding="same"), name="enc2_conv")(e1p)
    sk2 = Conv3D(f2, kernel_size=(time_steps, 1, 1), activation="relu", padding="valid", name="skip2_agg")(e2)
    sk2 = Reshape((h_pad // 2, w_pad // 2, f2), name="skip2")(sk2)
    e2p = TimeDistributed(MaxPooling2D(2), name="enc2_pool")(e2)

    # ConvLSTM bottleneck
    bn = ConvLSTM2D(bottleneck_filters, 3, padding="same", return_sequences=False,
                    recurrent_dropout=recurrent_dropout, name="bottleneck")(e2p)
    bn = BatchNormalization(name="bottleneck_bn")(bn)

    # decoder
    d2 = UpSampling2D(2, name="dec2_up")(bn)
    d2 = Concatenate(name="dec2_cat")([d2, sk2])
    d2 = Conv2D(f2, 3, activation="relu", padding="same", name="dec2_conv")(d2)
    d1 = UpSampling2D(2, name="dec1_up")(d2)
    d1 = Concatenate(name="dec1_cat")([d1, sk1])
    d1 = Conv2D(f1, 3, activation="relu", padding="same", name="dec1_conv")(d1)

    out_pad = Conv2D(1, 1, activation="sigmoid", name="output_padded")(d1)
    out = Cropping2D(((0, pad_h), (0, pad_w)), name="output")(out_pad)
    return Model(inputs=inp, outputs=out, name="st_unet_v4")


def make_st_unet_from_config(cfg, h, w):
    mc = model_cfg(cfg, NAME)
    a = mc["architecture"]
    return make_st_unet(h, w, time_steps=mc["time_steps"], n_channels=len(mc["phys_vars"]) + 1,
                        history_dropout=a["history_dropout"], embedder_filters=a["embedder_filters"],
                        encoder_filters=a["encoder_filters"], bottleneck_filters=a["bottleneck_filters"],
                        recurrent_dropout=a["bottleneck_recurrent_dropout"])


def make_focal_tversky_loss(pw=2.0, gamma_bce=2.0, alpha=0.70, beta=0.30, gamma_tv=1.333):
    """0.5 * focal BCE + 0.5 * focal Tversky (alpha > beta punishes false positives harder)."""
    _pw = float(np.clip(pw, 1.0, 3.0))

    def _loss(y_true, y_pred):
        yp = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        bce = -(y_true * tf.math.log(yp) + (1 - y_true) * tf.math.log(1 - yp))
        p_t = tf.where(y_true > 0.5, yp, 1 - yp)
        foc = tf.pow(1.0 - p_t, gamma_bce)
        w = tf.where(y_true > 0.5, _pw, 1.0)
        focal_loss = tf.reduce_mean(w * foc * bce)

        TP = tf.reduce_sum(y_true * yp) + 1e-7
        FP = tf.reduce_sum((1.0 - y_true) * yp)
        FN = tf.reduce_sum(y_true * (1.0 - yp))
        TI = TP / (TP + alpha * FP + beta * FN)
        focal_tversky_loss = tf.pow(1.0 - TI, gamma_tv)
        return 0.5 * focal_loss + 0.5 * focal_tversky_loss

    _loss.__name__ = "focal_tversky"
    return _loss


class ValWF1Callback(tf.keras.callbacks.Callback):
    """Early stopping and best-weight restore on validation weighted F1 (cell 3).

    Restoring the best weights only happens when patience runs out. If training reaches the
    last epoch, the model keeps the weights of the final epoch.
    """

    def __init__(self, X_vl, y_vl, pos_w, threshold=0.20, patience=12):
        super().__init__()
        self.X_vl, self.y_vl = X_vl, y_vl
        self.pos_w = float(pos_w)
        self.threshold = float(threshold)
        self.patience = int(patience)
        self.best_wf1, self.wait, self.best_epoch = 0.0, 0, 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        preds = self.model.predict(self.X_vl, batch_size=2, verbose=0)
        n = preds.shape[0]
        p_flat = preds[:, :, :, 0].reshape(n, -1).flatten()
        y_flat = self.y_vl[:, :, :, 0].reshape(n, -1).flatten().astype(int)
        _, _, wf1 = M.compute_weighted_f1(y_flat, p_flat, self.threshold, self.pos_w)
        if logs is not None:
            logs["val_wf1"] = wf1
        if wf1 > self.best_wf1:
            self.best_wf1, self.best_epoch, self.wait = wf1, epoch + 1, 0
            self.best_weights = self.model.get_weights()
            print(f"  [WF1 up] epoch={epoch + 1}  val_wf1={wf1:.4f}")
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"\n  [WF1 STOP] epoch={epoch + 1}  best: epoch={self.best_epoch}  val_wf1={self.best_wf1:.4f}")
                self.model.stop_training = True
                self.model.set_weights(self.best_weights)


CUSTOM_OBJECTS = {"HistoryChannelDropout": HistoryChannelDropout, "TakeLastTimestep": TakeLastTimestep}


def load_checkpoint(path):
    """Load a .keras checkpoint (works for the notebook's own files as well as ones trained here)."""
    return tf.keras.models.load_model(str(path), custom_objects=CUSTOM_OBJECTS, compile=False)


# =============================================================================
# Train  (notebook cells 4 and 5)
# =============================================================================
def train(cfg, run):
    """Train from scratch. Saves checkpoint, history, config snapshot and test predictions."""
    limit_tf_memory_growth()
    set_seed(cfg.get("seed"))
    mc = model_cfg(cfg, NAME)
    tcfg, lcfg, ccfg = mc["training"], mc["loss"], mc["callbacks"]

    data = load_feature_maps(cfg)
    X_tr, y_tr, _, _ = make_sequences(data, cfg, "train")
    X_vl, y_vl, _, _ = make_sequences(data, cfg, "val")
    X_ts, y_ts, pers_ts, _ = make_sequences(data, cfg, "test")
    n_lat, n_lon = X_tr.shape[2], X_tr.shape[3]
    print(f"Grid {n_lat}x{n_lon} | train {X_tr.shape} val {X_vl.shape} test {X_ts.shape}")

    pos_rate = float(y_tr.mean())
    lo, hi = tcfg["pos_weight_clip"]
    pos_w = float(np.clip((1 - pos_rate) / (pos_rate + 1e-7), lo, hi))
    print(f"pos_rate={pos_rate * 100:.3f}%  POS_W={pos_w:.2f}")

    model = make_st_unet_from_config(cfg, n_lat, n_lon)
    # The notebook calls make_focal_tversky_loss(POS_W_ST), i.e. the focal-BCE positive weight is the
    # clipped class ratio (3.0 on the real data), not the 2.0 written in the function's docstring/paper.
    loss_kwargs = {k: v for k, v in lcfg.items() if k != "pw"}
    pw = lcfg.get("pw", "auto")
    loss_pw = pos_w if pw in (None, "auto") else float(pw)
    print(f"focal-BCE positive weight pw={loss_pw:.2f}")
    model.compile(optimizer=Adam(learning_rate=tcfg["learning_rate"], clipnorm=tcfg["clipnorm"]),
                  loss=make_focal_tversky_loss(loss_pw, **loss_kwargs))
    model.summary()

    ckpt_path = run.checkpoints / mc["checkpoint_name"]
    wf1_cb = ValWF1Callback(X_vl, y_vl, pos_w, threshold=ccfg["wf1_threshold"], patience=ccfg["wf1_patience"])
    callbacks = [
        wf1_cb,  # must come first so val_wf1 is in the logs of the others
        ReduceLROnPlateau(monitor="val_loss", factor=ccfg["reduce_lr_factor"],
                          patience=ccfg["reduce_lr_patience"], min_lr=ccfg["min_lr"], verbose=0),
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0),
    ]
    hist = model.fit(X_tr, y_tr, validation_data=(X_vl, y_vl), epochs=tcfg["epochs"],
                     batch_size=tcfg["batch_size"], callbacks=callbacks, shuffle=tcfg["shuffle"], verbose=1)

    # The notebook evaluated the in-memory model (best-W-F1 weights if the callback stopped
    # training), but its ModelCheckpoint file holds the best-val_loss weights. We also save the
    # in-memory model so the reported predictions can be regenerated from a file.
    evaluated_path = run.checkpoints / "st_unet_evaluated.keras"
    model.save(str(evaluated_path))

    history = history_to_dict(hist)
    save_json(history, run.path / "history.json")
    plots.plot_training_history(history, run.figures / "training_curves.png")
    save_json({"best_val_wf1": wf1_cb.best_wf1, "best_wf1_epoch": wf1_cb.best_epoch,
               "epochs_run": len(history["loss"]), "pos_rate_train": pos_rate, "pos_weight": pos_w, "focal_bce_pw": loss_pw,
               "thresh_75": data["thresh_75"], "n_weeks": data["n_t"],
               "n_sequences": [len(X_tr), len(X_vl), len(X_ts)],
               "checkpoint_best_val_loss": str(ckpt_path.name),
               "checkpoint_evaluated_weights": str(evaluated_path.name)},
              run.metrics / "training_summary.json")
    write_run_info(run, cfg, NAME)
    print(f"Trained | best_val_wf1={wf1_cb.best_wf1:.4f} @ epoch={wf1_cb.best_epoch} | saved -> {ckpt_path}")

    _save_predictions(run, model, X_ts, y_ts, pers_ts, pos_w, data, split="test", batch_size=tcfg["batch_size"])
    return run


# =============================================================================
# Predict  (notebook cell 5)
# =============================================================================
def _save_predictions(run, model, X, y, pers, pos_w, data, split, batch_size=2):
    raw = model.predict(X, batch_size=batch_size, verbose=0)
    raw = np.nan_to_num(raw, nan=0.0)
    path = run.predictions / f"st_preds_{split}.npz"
    np.savez_compressed(path, preds=raw, gt=y, pers=pers.astype(np.float32), pos_w=np.array([pos_w]),
                        thresh=np.array([data["thresh_75"]]), lat_grid=data["lat_grid"],
                        lon_grid=data["lon_grid"])
    print(f"Saved -> {path}  preds {raw.shape} [{raw.min():.4f},{raw.max():.4f}]  gt pos={y.mean() * 100:.2f}%")
    return path


def predict(cfg, run, checkpoint=None, split="test"):
    """Inference with a trained or pretrained checkpoint on one chronological split."""
    limit_tf_memory_growth()
    mc = model_cfg(cfg, NAME)
    if checkpoint is None:
        ckpt = run.checkpoints / mc["checkpoint_name"]
        if not ckpt.exists():
            raise FileNotFoundError("Pass --checkpoint (a .keras file) or run `pfz fetch-checkpoints`.")
        checkpoint = ckpt
    data = load_feature_maps(cfg)
    X, y, pers, _ = make_sequences(data, cfg, split)
    tr_y = make_sequences(data, cfg, "train")[1]
    lo, hi = mc["training"]["pos_weight_clip"]
    pos_rate = float(tr_y.mean())
    pos_w = float(np.clip((1 - pos_rate) / (pos_rate + 1e-7), lo, hi))
    model = load_checkpoint(checkpoint)
    print(f"Loaded {checkpoint} | input {model.input_shape} -> output {model.output_shape}")
    if tuple(model.input_shape[1:]) != tuple(X.shape[1:]):
        raise ValueError(f"Checkpoint expects {model.input_shape[1:]} but data gives {X.shape[1:]}. "
                         "Check the study area / variables in config.yaml.")
    return _save_predictions(run, model, X, y, pers, pos_w, data, split,
                             batch_size=mc["evaluation"]["predict_batch_size"])


# =============================================================================
# Evaluate  (notebook cells 7-11)
# =============================================================================
def evaluate(cfg, run, checkpoint=None):
    """Threshold sweep, skill scores, opening, temporal diagnostic and the PFZ map."""
    mc = model_cfg(cfg, NAME)
    ecfg = mc["evaluation"]
    pred_file = run.predictions / "st_preds_test.npz"
    if checkpoint is not None:
        pred_file = predict(cfg, run, checkpoint, "test")
    if not pred_file.exists():
        raise FileNotFoundError(f"{pred_file} not found. Train or run predict first.")

    cache = np.load(pred_file)
    raw_st, y_ts, pers_ts = cache["preds"], cache["gt"], cache["pers"]
    n_test_w, n_lat, n_lon = raw_st.shape[0], raw_st.shape[1], raw_st.shape[2]
    n_pix = n_lat * n_lon
    lat_grid = cache["lat_grid"] if "lat_grid" in cache.files else np.arange(n_lat, dtype=float)
    lon_grid = cache["lon_grid"] if "lon_grid" in cache.files else np.arange(n_lon, dtype=float)

    full_pred_f = raw_st[:, :, :, 0].reshape(n_test_w, n_pix)
    full_true_f = y_ts[:, :, :, 0].reshape(n_test_w, n_pix)
    full_pers_f = pers_ts.reshape(n_test_w, n_pix).astype(np.float32)

    # ---- cell 7: threshold sweep ------------------------------------------------------
    sweep = M.threshold_sweep(full_pred_f, full_true_f, full_pers_f, ecfg["thresholds"], ecfg["fpr_penalty"])
    best_t, pos_w = sweep["best_t"], sweep["pos_w"]
    y_true_flat = full_true_f.astype(int).flatten()
    y_pers_flat = full_pers_f.astype(int).flatten()
    pd.DataFrame(sweep["rows"]).to_csv(run.metrics / "threshold_sweep.csv", index=False)
    print(f"BEST_T={best_t}  W-F1={sweep['best_wf']:.4f}  FPR={sweep['best_fpr']:.4f} | "
          f"persistence W-F1={sweep['wf_pers']:.4f} FPR={sweep['fpr_pers']:.4f}")

    gt_c = full_true_f.sum(axis=1).astype(float)
    diag_rows = []
    for t in ecfg["temporal_diag_thresholds"]:
        rc = (full_pred_f > t).sum(axis=1).astype(float)
        _, _, wf = M.compute_weighted_f1(y_true_flat, full_pred_f.flatten(), t, pos_w)
        diag_rows.append({"threshold": t, "pixels_per_week": float(rc.mean()), "r": M.safe_corr(gt_c, rc),
                          "dr": M.safe_corr(np.diff(gt_c), np.diff(rc)), "weighted_f1": wf})
    pd.DataFrame(diag_rows).to_csv(run.metrics / "temporal_diagnostic_by_threshold.csv", index=False)

    # ---- cell 8: skill scores -----------------------------------------------------------
    y_pred_model = (full_pred_f > best_t).astype(int).flatten()
    rm = M.rmse_skill(full_pred_f, full_true_f, full_pers_f, cfg["evaluation"]["rmse_thresholds"])
    skill = {
        "hss_model": M.heidke_skill_score(y_true_flat, y_pred_model),
        "hss_persistence": M.heidke_skill_score(y_true_flat, y_pers_flat),
        "ets_model": M.equitable_threat_score(y_true_flat, y_pred_model),
        "ets_persistence": M.equitable_threat_score(y_true_flat, y_pers_flat),
        **rm,
    }

    # ---- cell 9: morphological opening --------------------------------------------------
    struct = np.ones((cfg["evaluation"]["opening_structure_size"],) * 2, dtype=bool)
    full_pred_eroded = np.stack([M.apply_opening_map(full_pred_f[t], best_t, n_lat, n_lon, struct)
                                 for t in range(n_test_w)], axis=0)
    y_er = full_pred_eroded.astype(int).flatten()
    if len(np.unique(y_er)) < 2:
        print("Opening removed ALL predictions.")
        wf_eroded, fpr_eroded = 0.0, 1.0
    else:
        tn_e, fp_e, fn_e, tp_e = M.confusion(y_true_flat, y_er)
        _, _, wf_eroded = M.compute_weighted_f1(y_true_flat, full_pred_eroded.flatten().astype(np.float32),
                                                0.5, pos_w)
        fpr_eroded = fp_e / (fp_e + tn_e + 1e-7)

    # ---- cell 10: temporal diagnostic ---------------------------------------------------
    corr = M.temporal_correlations(full_true_f, full_pers_f, full_pred_f, best_t, full_pred_eroded)
    raw_c = (full_pred_f > best_t).sum(axis=1).astype(float)
    eroded_c = full_pred_eroded.sum(axis=1).astype(float)
    pers_c = full_pers_f.sum(axis=1).astype(float)
    _plot_temporal(run.figures / "temporal_diagnostic_st.png", gt_c, pers_c, raw_c, eroded_c, best_t, corr)

    summary = {
        "n_test_weeks": n_test_w, "best_threshold": best_t, "positive_weight": pos_w,
        "model": {"weighted_precision": sweep["best_wp"], "weighted_recall": sweep["best_wr"],
                  "weighted_f1": sweep["best_wf"], "fpr": sweep["best_fpr"],
                  "pixels_per_week": float(raw_c.mean())},
        "persistence": {"weighted_f1": sweep["wf_pers"], "fpr": sweep["fpr_pers"],
                        "pixels_per_week": float(pers_c.mean())},
        "opened": {"weighted_f1": wf_eroded, "fpr": float(fpr_eroded), "pixels_per_week": float(eroded_c.mean())},
        "skill": skill, "temporal": corr,
        "note": "Threshold selected on the test set itself (as in notebook 14, cell 7).",
    }
    save_json(summary, run.metrics / "metrics_summary.json")
    pd.DataFrame([
        {"model": "Persistence", "weighted_f1": sweep["wf_pers"], "fpr": sweep["fpr_pers"],
         "hss": skill["hss_persistence"], "ets": skill["ets_persistence"], "r": corr["r_persistence"]},
        {"model": f"ST-UNet t={best_t}", "weighted_f1": sweep["best_wf"], "fpr": sweep["best_fpr"],
         "hss": skill["hss_model"], "ets": skill["ets_model"], "r": corr["r_raw"]},
        {"model": f"ST-UNet opened t={best_t}", "weighted_f1": wf_eroded, "fpr": float(fpr_eroded),
         "hss": np.nan, "ets": np.nan, "r": corr["r_eroded"]},
    ]).to_csv(run.metrics / "comparison.csv", index=False)

    # ---- cell 11: publication map -------------------------------------------------------
    map_t = ecfg.get("map_threshold") or best_t
    _plot_map(run.figures / f"pfz_st_unet_t{map_t}.png", full_true_f, full_pers_f, full_pred_f, pos_w,
              best_t, map_t, sweep, lat_grid, lon_grid, n_lat, n_lon)
    print(f"Metrics -> {run.metrics}   Figures -> {run.figures}")
    return summary


def _plot_temporal(path, gt_c, pers_c, raw_c, eroded_c, best_t, corr):
    import matplotlib.pyplot as plt

    weeks = np.arange(1, len(gt_c) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(weeks, gt_c, "o-", color="#1565C0", lw=2, label="Ground Truth")
    axes[0].plot(weeks, pers_c, "s--", color="#2E7D32", lw=1.5, label="Persistence")
    axes[0].plot(weeks, raw_c, "^-", color="#922b21", lw=2, label=f"ST-UNet t={best_t}")
    axes[0].plot(weeks, eroded_c, "D-", color="#7d3c98", lw=2, label="Eroded")
    axes[0].set_title(f"Fishing Pixel Count per Test Week\ndr(raw)={corr['dr_raw']:.3f}  "
                      f"dr(eroded)={corr['dr_eroded']:.3f}", fontweight="bold")
    axes[0].set_ylabel("Fishing Pixels")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[0].set_xticks(weeks)
    axes[1].bar(weeks[1:] - 0.2, np.diff(gt_c), 0.35, color="#1565C0", alpha=0.7, label="GT delta")
    axes[1].bar(weeks[1:] + 0.2, np.diff(raw_c), 0.35, color="#922b21", alpha=0.7, label="Raw delta")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title(f"Week-over-Week Change | dr={corr['dr_raw']:.4f}", fontweight="bold")
    axes[1].set_xlabel("Test Week")
    axes[1].set_ylabel("Delta Pixels")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_map(path, full_true_f, full_pers_f, full_pred_f, pos_w, best_t, map_t, sweep, lat_grid, lon_grid,
              n_lat, n_lon):
    """Four-panel map of the test week with the most fishing pixels (cell 11). Display only."""
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    n_test_w = full_pred_f.shape[0]
    week_best = int(np.argmax(full_true_f.sum(axis=1)))
    y_true_map = full_true_f[week_best].flatten().astype(int)
    raw_map = (full_pred_f[week_best] > map_t).astype(np.float32)
    ero_map = M.apply_opening_map(full_pred_f[week_best], map_t, n_lat, n_lon)

    def panel_metrics(pred_flat, thresh):
        pred_int = pred_flat.astype(int)
        if len(np.unique(pred_int)) < 2:
            return 0.0, 0.0
        tn, fp, fn, tp = M.confusion(y_true_map, pred_int)
        _, _, wf = M.compute_weighted_f1(y_true_map, pred_flat.astype(np.float32), thresh, pos_w)
        return wf, fp / (fp + tn + 1e-7)

    wf_r, fpr_r = panel_metrics(raw_map.flatten(), map_t)
    wf_e, fpr_e = panel_metrics(ero_map.flatten(), 0.5)
    panels = [
        (full_true_f[week_best], "Ground Truth (GFW)", "—", "#1a5276"),
        (full_pers_f[week_best], "Weekly Persistence", f"W-F1={sweep['wf_pers']:.4f}  FPR={sweep['fpr_pers']:.4f}", "#1e8449"),
        (raw_map, f"ST-UNet — Raw (t={map_t})", f"W-F1={wf_r:.4f}  FPR={fpr_r:.4f}  px={int(raw_map.sum()):,}", "#922b21"),
        (ero_map, f"ST-UNet — Opened (t={map_t})", f"W-F1={wf_e:.4f}  FPR={fpr_e:.4f}  px={int(ero_map.sum()):,}", "#7d3c98"),
    ]
    fig = plt.figure(figsize=(18, 9))
    gs = gridspec.GridSpec(2, 2, hspace=0.30, wspace=0.12)
    for (row, col), (gflat, title, subtitle, color) in zip([(0, 0), (0, 1), (1, 0), (1, 1)], panels):
        ax, is_cartopy = plots.add_map_axes(fig, gs[row, col], lon_grid, lat_grid)
        plots.draw_mask(ax, is_cartopy, np.array(gflat).reshape(n_lat, n_lon), lon_grid, lat_grid, color)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=4)
        ax.text(0.5, -0.08, subtitle, transform=ax.transAxes, fontsize=8, ha="center", color="#333")
    fig.suptitle(f"Indian Ocean PFZ — ST-UNet  (Test Week {week_best + 1} of {n_test_w} | "
                 f"BEST_T={best_t} | Map t={map_t})", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
