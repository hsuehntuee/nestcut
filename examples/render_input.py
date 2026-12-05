"""Draw the parts of a DXF the way nestcut sees them (one colour per part).

    python examples/render_input.py examples/jigsaw.dxf docs/img/jigsaw_input.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

from nestcut.dxfio import load_prims  # noqa: E402
from nestcut.parts import extract_parts  # noqa: E402


def main(src, dst):
    prims, _ = load_prims(src)
    parts, _ = extract_parts(prims)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, p in enumerate(parts):
        verts, codes = [], []
        for ring in [p.poly.exterior, *p.poly.interiors]:
            c = np.asarray(ring.coords)
            verts.extend(c)
            codes.extend([Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY])
        ax.add_patch(PathPatch(Path(verts, codes), facecolor=plt.get_cmap("tab20")(i % 20), edgecolor="#222", lw=0.6, alpha=0.8))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    fig.savefig(dst, dpi=110, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:3])
