"""Evaluation metrics used across the experiments.

The formulas are copied from the notebooks (identical in notebooks 05-14), so
numbers computed here are comparable to the ones the notebooks printed.

Conventions
-----------
* ``y_true`` is binary (0/1), ``y_pred_prob`` is a probability, a pixel is
  predicted positive when ``prob > threshold`` (strict inequality, as in the notebooks).
* Weighted F1 (W-F1) multiplies TP and FN by ``pos_weight`` (negative / positive ratio),
  so it is the harmonic mean of weighted precision and weighted recall.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


def confusion(y_true, y_pred):
    """tn, fp, fn, tp for two binary arrays (always a 2x2 table, even if a class is missing)."""
    yt = np.asarray(y_true).astype(int).ravel()
    yp = np.asarray(y_pred).astype(int).ravel()
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    return tn, fp, fn, tp


def compute_weighted_f1(y_true, y_pred_prob, threshold, pos_weight):
    """Weighted precision, recall and F1 (notebook 14, cell 3)."""
    yp = (y_pred_prob > threshold).astype(np.float32)
    yt = y_true.astype(np.float32)
    wtp = pos_weight * (yt * yp).sum()
    fp = ((1 - yt) * yp).sum()
    wfn = pos_weight * (yt * (1 - yp)).sum()
    wp = wtp / (wtp + fp + 1e-7)
    wr = wtp / (wtp + wfn + 1e-7)
    wf = 2 * wp * wr / (wp + wr + 1e-7)
    return float(wp), float(wr), float(wf)


def false_positive_rate(fp, tn):
    return fp / (fp + tn + 1e-7)


def heidke_skill_score(yt, yp):
    tn, fp, fn, tp = confusion(yt, yp)
    num = 2.0 * (tp * tn - fp * fn)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn) + 1e-9
    return float(num / den)


def equitable_threat_score(yt, yp):
    tn, fp, fn, tp = confusion(yt, yp)
    total = tn + fp + fn + tp + 1e-9
    hits_rnd = (tp + fp) * (tp + fn) / total
    return float((tp - hits_rnd) / (tp + fp + fn - hits_rnd + 1e-9))


def safe_corr(a, b):
    """Pearson r, NaN if one series is (almost) constant."""
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def positive_weight(y_true_flat):
    """Negative-to-positive ratio of the evaluation set (notebook 14 cell 7: POS_W, not clipped)."""
    m = float(np.mean(y_true_flat))
    return float((1 - m) / (m + 1e-7))


def threshold_sweep(pred_f, true_f, pers_f, thresholds, fpr_penalty=0.8):
    """Threshold sweep on (n_weeks, n_pixels) arrays - notebook 14, cell 7.

    The best threshold maximises ``W-F1 - fpr_penalty * FPR`` **among thresholds whose
    W-F1 beats persistence**. If none beats persistence the notebook keeps t=0.10 with
    zeros, and so do we.

    Returns a dict with ``rows`` (list of dicts, one per threshold), the persistence
    scores and the selected threshold.
    """
    n_weeks = pred_f.shape[0]
    pos_w = positive_weight(true_f)
    y_true_flat = true_f.astype(int).flatten()
    y_pers_flat = pers_f.astype(int).flatten()

    _, _, wf_pers = compute_weighted_f1(y_true_flat, y_pers_flat.astype(np.float32), 0.5, pos_w)
    tn_p, fp_p, fn_p, tp_p = confusion(y_true_flat, y_pers_flat)
    fpr_pers = fp_p / (fp_p + tn_p + 1e-7)

    flat_pred = pred_f.flatten()
    best_t, best_score = 0.10, -1.0
    best_wf, best_fp, best_tn, best_wp, best_wr = 0.0, 0, 1, 0.0, 0.0
    rows = []
    for t in thresholds:
        yp = (pred_f > t).astype(int).flatten()
        if len(np.unique(yp)) < 2:
            continue
        tn, fp, fn, tp = confusion(y_true_flat, yp)
        wp, wr, wf = compute_weighted_f1(y_true_flat, flat_pred, t, pos_w)
        fpr = fp / (fp + tn + 1e-7)
        score = wf - fpr_penalty * fpr
        beats = wf > wf_pers
        rows.append({
            "threshold": float(t), "weighted_precision": wp, "weighted_recall": wr,
            "weighted_f1": wf, "fpr": float(fpr), "pixels_per_week": float(yp.sum() / n_weeks),
            "score": float(score), "beats_persistence": bool(beats),
        })
        if beats and score > best_score:
            best_t, best_score = t, score
            best_wf, best_fp, best_tn, best_wp, best_wr = wf, fp, tn, wp, wr

    return {
        "rows": rows,
        "pos_w": pos_w,
        "wf_pers": wf_pers,
        "fpr_pers": float(fpr_pers),
        "best_t": float(best_t),
        "best_wf": float(best_wf),
        "best_wp": float(best_wp),
        "best_wr": float(best_wr),
        "best_fpr": float(best_fp / (best_fp + best_tn + 1e-7)),
        "best_fp": int(best_fp),
        "best_tn": int(best_tn),
    }


def rmse_skill(pred_f, true_f, pers_f, rmse_thresholds):
    """RMSE skill vs persistence on binary maps - notebook 14, cell 8.

    The model RMSE is taken at the threshold in ``rmse_thresholds`` that minimises it.
    """
    y_f32 = true_f.astype(int).flatten().astype(np.float32)
    y_pers = pers_f.astype(int).flatten().astype(np.float32)
    rmse_pers = float(np.sqrt(np.mean((y_pers - y_f32) ** 2)))
    best_rt, best_rm = rmse_thresholds[0], np.inf
    for t in rmse_thresholds:
        yp = (pred_f > t).astype(np.float32).flatten()
        r = float(np.sqrt(np.mean((yp - y_f32) ** 2)))
        if r < best_rm:
            best_rm, best_rt = r, t
    skill = 1.0 - (best_rm / (rmse_pers + 1e-9))
    return {"rmse_model": float(best_rm), "rmse_persistence": rmse_pers,
            "rmse_threshold": float(best_rt), "skill_score": float(skill)}


OPENING_STRUCT = np.ones((3, 3), dtype=bool)


def apply_opening_map(pred_flat, threshold, n_lat, n_lon, struct=OPENING_STRUCT):
    """Morphological opening (erode then dilate, one 3x3 iteration) of a thresholded map."""
    b2d = (pred_flat > threshold).reshape(n_lat, n_lon)
    return binary_dilation(
        binary_erosion(b2d, structure=struct, iterations=1),
        structure=struct, iterations=1,
    ).flatten().astype(np.float32)


def temporal_correlations(true_f, pers_f, pred_f, threshold, eroded_f=None):
    """Weekly pixel-count correlation r and week-over-week change correlation dr (cell 10)."""
    gt_c = true_f.sum(axis=1).astype(float)
    raw_c = (pred_f > threshold).sum(axis=1).astype(float)
    pers_c = pers_f.sum(axis=1).astype(float)
    out = {
        "r_persistence": safe_corr(gt_c, pers_c),
        "r_raw": safe_corr(gt_c, raw_c),
        "dr_raw": safe_corr(np.diff(gt_c), np.diff(raw_c)),
        "gt_pixels_per_week": float(gt_c.mean()),
    }
    if eroded_f is not None:
        eroded_c = eroded_f.sum(axis=1).astype(float)
        out["r_eroded"] = safe_corr(gt_c, eroded_c)
        out["dr_eroded"] = safe_corr(np.diff(gt_c), np.diff(eroded_c))
    return out
