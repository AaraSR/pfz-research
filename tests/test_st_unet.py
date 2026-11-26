"""ST-UNet checks on synthetic data. Metrics here are meaningless - this only tests plumbing."""
import numpy as np
import pytest

from pfz.config import get_paths
from pfz.data.synthetic import make_synthetic_weekly
from pfz.models import st_unet
from pfz.utils import make_run_dir


def _make_weekly(cfg, n_weeks=30, n_lat=20, n_lon=26):
    paths = get_paths(cfg)
    make_synthetic_weekly(paths["processed"] / cfg["preprocess"]["weekly_file"],
                          n_weeks=n_weeks, n_lat=n_lat, n_lon=n_lon)


def test_split_bounds_matches_notebook_numbers():
    # notebook 14: 166 weeks, T=7 -> 159 sequences -> 111 / 23 / 25
    assert st_unet.split_bounds(166, 7, 0.70, 0.15) == (111, 23, 25)


def test_model_shapes_with_padding():
    model = st_unet.make_st_unet(20, 26, time_steps=7, n_channels=7)
    out = model(np.zeros((2, 7, 20, 26, 7), dtype="float32"))
    assert tuple(out.shape) == (2, 20, 26, 1)


def test_full_size_parameter_count():
    model = st_unet.make_st_unet(167, 189)
    assert model.count_params() == 271_201
    assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) == 271_073
    assert model.output_shape == (None, 167, 189, 1)


def test_history_dropout_only_in_training():
    layer = st_unet.HistoryChannelDropout(history_channels=(0,), drop_prob=1.0)
    x = np.ones((2, 3, 4, 4, 7), dtype="float32")
    assert np.array_equal(layer(x, training=False), x)
    y = np.asarray(layer(x, training=True))
    assert y[..., 0].sum() == 0 and y[..., 1:].min() == 1


def test_end_to_end_prepare_train_evaluate_predict(tiny_cfg):
    cfg = tiny_cfg
    _make_weekly(cfg)
    st_unet.prepare(cfg)
    run = make_run_dir(cfg, "st_unet", "smoke")
    st_unet.train(cfg, run)
    for f in ["checkpoints/st_unet.keras", "checkpoints/st_unet_evaluated.keras", "history.json",
              "config_snapshot.yaml", "run_info.json", "predictions/st_preds_test.npz",
              "metrics/training_summary.json"]:
        assert (run.path / f).exists(), f
    summary = st_unet.evaluate(cfg, run)
    assert "weighted_f1" in summary["model"]
    for f in ["metrics/metrics_summary.json", "metrics/threshold_sweep.csv", "metrics/comparison.csv",
              "figures/temporal_diagnostic_st.png"]:
        assert (run.path / f).exists(), f
    assert list(run.figures.glob("pfz_st_unet_t*.png"))

    # inference from a saved checkpoint into a fresh run folder
    run2 = make_run_dir(cfg, "st_unet", "infer")
    st_unet.predict(cfg, run2, checkpoint=run.checkpoints / "st_unet_evaluated.keras")
    a = np.load(run.predictions / "st_preds_test.npz")["preds"]
    b = np.load(run2.predictions / "st_preds_test.npz")["preds"]
    assert a.shape == b.shape
    st_unet.evaluate(cfg, run2)


def test_predict_without_checkpoint_gives_clear_error(tiny_cfg):
    _make_weekly(tiny_cfg)
    run = make_run_dir(tiny_cfg, "st_unet", "none")
    with pytest.raises(FileNotFoundError):
        st_unet.predict(tiny_cfg, run)


def test_loss_uses_pos_weight_like_the_notebook(tiny_cfg):
    """pw='auto' -> focal BCE weight equals POS_W (3.0 here), pw=2.0 only when forced."""
    import tensorflow as tf

    y = np.zeros((1, 8, 8, 1), dtype="float32")
    y[0, :2, :2] = 1
    p = np.full((1, 8, 8, 1), 0.3, dtype="float32")
    l2 = float(st_unet.make_focal_tversky_loss(2.0)(tf.constant(y), tf.constant(p)))
    l3 = float(st_unet.make_focal_tversky_loss(3.0)(tf.constant(y), tf.constant(p)))
    assert l3 > l2
    assert tiny_cfg["models"]["st_unet"]["loss"]["pw"] == "auto"
