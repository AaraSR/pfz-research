"""Plot helpers shared by the models.

Maps use Cartopy (coastlines, land) when it is installed and Natural Earth data can
be fetched. If not (offline Docker, missing Cartopy) they fall back to a plain
lat/lon image so the pipeline never fails just because of a basemap.
"""
import warnings

import matplotlib

matplotlib.use("Agg", force=False)  # no display needed; in notebooks the inline backend still works
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:  # Cartopy is optional
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    HAVE_CARTOPY = True
except Exception:  # noqa: BLE001
    HAVE_CARTOPY = False

OCEAN_COLOR = "#dff0f7"
_CARTOPY_OK = {}  # extent -> bool, so the basemap is probed (and downloaded) only once


def _add_basemap_features(ax):
    ax.add_feature(cfeature.LAND, facecolor="#c8c8c8", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=4, edgecolor="#333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, zorder=4, edgecolor="#666", linestyle=":")
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN_COLOR, zorder=1)


def _cartopy_basemap_available(extent):
    """Cartopy fetches Natural Earth files lazily while *drawing*, so a blocked download would
    only fail at savefig. Draw a tiny probe figure once to find out beforehand."""
    key = tuple(round(float(v), 1) for v in extent)
    if key not in _CARTOPY_OK:
        import io

        fig = plt.figure(figsize=(2, 2))
        try:
            proj = ccrs.PlateCarree()
            ax = fig.add_subplot(1, 1, 1, projection=proj)
            ax.set_extent(extent, crs=proj)
            _add_basemap_features(ax)
            fig.savefig(io.BytesIO(), dpi=30)
            _CARTOPY_OK[key] = True
        except Exception as exc:  # noqa: BLE001 - offline, blocked download, broken install
            warnings.warn(f"Cartopy basemap unavailable ({type(exc).__name__}); using plain lat/lon maps.")
            _CARTOPY_OK[key] = False
        finally:
            plt.close(fig)
    return _CARTOPY_OK[key]


def add_map_axes(fig, subplot_spec, lon_grid, lat_grid):
    """Add a geographic axes to ``fig``. Returns (ax, is_cartopy)."""
    extent = [lon_grid.min() - 0.5, lon_grid.max() + 0.5, lat_grid.min() - 0.5, lat_grid.max() + 0.5]
    if HAVE_CARTOPY and _cartopy_basemap_available(extent):
        proj = ccrs.PlateCarree()
        ax = fig.add_subplot(subplot_spec, projection=proj)
        ax.set_extent(extent, crs=proj)
        _add_basemap_features(ax)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5, zorder=2)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 7}
        gl.ylabel_style = {"size": 7}
        return ax, True
    ax = fig.add_subplot(subplot_spec)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_facecolor(OCEAN_COLOR)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.3, linewidth=0.3)
    return ax, False


def draw_mask(ax, is_cartopy, mask2d, lon_grid, lat_grid, color):
    """Fill the pixels where ``mask2d`` is 1 (same contourf call the notebooks used)."""
    lon2d, lat2d = np.meshgrid(lon_grid, lat_grid)
    kwargs = {"transform": ccrs.PlateCarree()} if (is_cartopy and HAVE_CARTOPY) else {}
    ax.contourf(lon2d, lat2d, np.asarray(mask2d, dtype=float), levels=[-0.5, 0.5, 1.5],
                colors=[OCEAN_COLOR, color], zorder=2, **kwargs)


def plot_training_history(history, path, keys=("loss", "val_loss", "val_wf1")):
    """Plain training curves from a Keras history dict."""
    keys = [k for k in keys if k in history]
    if not keys:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    for k in keys:
        ax.plot(history[k], label=k)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_bar_comparison(names, values, ylabel, path, title=None, colors=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values, color=colors)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
