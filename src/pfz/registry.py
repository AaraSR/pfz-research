"""Model registry: name -> module + short description + expected checkpoint files.

This file is plain data on purpose (no TensorFlow import), so ``python -m pfz list-models``
and the checkpoint manifest work without a GPU stack installed.

Every model module in ``pfz/models/`` exposes the same four functions:

    prepare(cfg)                              build / cache the arrays the model needs
    train(cfg, run)                           train from scratch, save into the run folder
    evaluate(cfg, run, checkpoint=None)       metrics (CSV/JSON) + figures into the run folder
    predict(cfg, run, checkpoint, split)      inference with a (pretrained) checkpoint

where ``run`` is a :class:`pfz.utils.RunDir`.
"""
import importlib
import importlib.util


def _zones(pattern, folder=""):
    return [f"{folder}{pattern.format(c=c)}" for c in range(6)]


MODELS = {
    # ------------------------------------------------------------------ final model
    "st_unet": {
        "module": "pfz.models.st_unet",
        "status": "final",
        "notebook": "colab_notebooks/14_st_unet.ipynb",
        "summary": "Spatiotemporal U-Net V4 (Conv3D temporal skips + ConvLSTM bottleneck, Focal Tversky loss). "
                   "Final model of the paper.",
        "checkpoints": ["st_unet/st_unet.keras", "st_unet/st_unet_evaluated.keras"],
    },
    # ------------------------------------------------------------------ preliminary experiments
    "lstm_daily": {
        "module": "pfz.models.lstm_daily",
        "status": "preliminary",
        "notebook": "notebooks/02_build_model, 03_train, 04_evaluate, 05_experiements",
        "summary": "Daily LSTM baseline on domain-averaged features (BCE, class-weight fine-tuning, weighted penalty).",
        "checkpoints": ["pfz_lstm_best.keras", "pfz_lstm_finetuned.keras", "pfz_lstm_weighted_penalty.keras"],
    },
    "lstm_trackb": {
        "module": "pfz.models.lstm_trackb",
        "status": "preliminary",
        "notebook": "colab_notebooks/06_track_b_zo_retraining",
        "summary": "Track B: daily LSTM retrained with the extra 'zo' feature and with spatial features.",
        "checkpoints": ["pfz_lstm_spatial.keras"],
    },
    "regional_lstm": {
        "module": "pfz.models.regional_lstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/07_regional_lstm",
        "summary": "Six regional (zone) daily LSTMs plus the per-pixel-coordinate variant.",
        "checkpoints": _zones("pfz_lstm_cluster_{c}.keras") + _zones("pfz_lstm_perpix_cluster_{c}.keras"),
    },
    "weekly_regional_lstm": {
        "module": "pfz.models.weekly_regional_lstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/08_weekly_regional_lstm",
        "summary": "Weekly zone-level LSTMs (75th-percentile labels), plus the sparsity-loss retrain.",
        "checkpoints": _zones("pfz_lstm_weekly_c{c}.keras", "weekly/") +
                       _zones("pfz_lstm_weekly_sparse_c{c}.keras", "weekly/"),
    },
    "weekly_temporal_lstm": {
        "module": "pfz.models.weekly_temporal_lstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/09_weekly_temporal_lstm",
        "summary": "Weekly zone LSTM with temporal-attention and anomaly / slope / lag features.",
        "checkpoints": _zones("pfz_temporal_attn_c{c}.keras", "weekly_temporal/"),
    },
    "perpixel_bilstm": {
        "module": "pfz.models.perpixel_bilstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/10_perpixel_lstm",
        "summary": "Per-pixel dual-head BiLSTM (binary + log-magnitude heads) per zone. The 'BiLSTM [3]' of the paper.",
        "checkpoints": _zones("pfz_perpixel_c{c}.keras", "perpixel/") +
                       _zones("pfz_perpixel_v2_c{c}.keras", "perpixel_v2/"),
    },
    "convlstm_refiner": {
        "module": "pfz.models.convlstm_refiner",
        "status": "preliminary",
        "notebook": "colab_notebooks/11_perpixel_convlstm",
        "summary": "ConvLSTM spatial refiner applied to BiLSTM probability maps (versions v1-v5).",
        "checkpoints": ["convlstm_refiner/convlstm_refiner.keras",
                        "convlstm_refiner_v2/convlstm_refiner_v2.keras",
                        "convlstm_refiner_v3/convlstm_refiner_v3.keras",
                        "convlstm_refiner_v4/convlstm_refiner_v4.keras",
                        "convlstm_refiner_v5/convlstm_refiner_v4.keras"],
    },
    "direct_convlstm": {
        "module": "pfz.models.direct_convlstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/12_direct_convlstm",
        "summary": "ConvLSTM applied directly to 17 raw spatial feature channels (no BiLSTM backbone).",
        "checkpoints": ["direct_convlstm/direct_convlstm.keras"],
    },
    "hybrid_convlstm": {
        "module": "pfz.models.hybrid_convlstm",
        "status": "preliminary",
        "notebook": "colab_notebooks/13_hybrid_convlstm",
        "summary": "Hybrid V2: BiLSTM embeddings (Dense 8) concatenated with raw spatial features, then ConvLSTM.",
        "checkpoints": _zones("pfz_emb_c{c}.keras", "v2_bilstm/") + ["v2_convlstm/v2_convlstm.keras"],
    },
}

STATUS_LABEL = {"final": "FINAL", "preliminary": "preliminary experiment"}


def get_model_info(name):
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {', '.join(MODELS)}")
    return MODELS[name]


def load_model_module(name):
    """Import the module for ``name`` (this is where TensorFlow gets imported)."""
    return importlib.import_module(get_model_info(name)["module"])


def is_implemented(name):
    """True if this repository contains the module for ``name`` (not every registry entry does)."""
    return importlib.util.find_spec(get_model_info(name)["module"]) is not None


def list_models():
    return [(n, m["status"], m["summary"], is_implemented(n)) for n, m in MODELS.items()]
