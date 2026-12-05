"""PNG preview of a nested sheet."""
from __future__ import annotations

import numpy as np

from .geometry import prim_points


# ==================================================================================================
# 6. Preview
# ==================================================================================================
def draw_preview(path, polys, prims, sheet_wh, title="", shared_segs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    w, h = sheet_wh
    fig, ax = plt.subplots(figsize=(min(24, max(8, 9 * w / max(h, 1))), 9))
    cmap = plt.get_cmap("tab20")
    for i, poly in enumerate(polys):
        verts, codes = [], []
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)
            verts.extend(c)
            codes.extend([Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY])
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=cmap(i % 20), edgecolor="none", alpha=0.55))
    ax.add_collection(LineCollection([prim_points(p) for p in prims], colors="k", linewidths=0.5))
    if shared_segs is not None and len(shared_segs):
        ax.add_collection(LineCollection(shared_segs.reshape(-1, 2, 2), colors="red", linewidths=1.6))
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], "k--", lw=0.6)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
