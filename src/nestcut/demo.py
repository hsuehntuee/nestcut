"""Demo drawings: jigsaw pieces, tetrominoes, finger-joint panels and a mixed bag.

Every drawing scatters its parts with gaps between them, the way parts usually arrive
from a CAD program; nestcut has to find out by itself which edges can be shared.

    python -m nestcut.demo examples        # writes examples/*.dxf
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import ezdxf


def new_doc():
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.layers.add("CUT")
    return doc


def scatter(sizes, gap=12.0, row_width=600.0):
    """Shelf layout with generous gaps: (x, y) offset for every (w, h)."""
    x = y = row_h = 0.0
    out = []
    for w, h in sizes:
        if x + w > row_width and x > 0:
            x, y, row_h = 0.0, y + row_h + gap, 0.0
        out.append((x, y))
        x += w + gap
        row_h = max(row_h, h)
    return out


def add_poly(msp, pts, dx, dy):
    """pts: (x, y) or (x, y, bulge) tuples of a closed outline."""
    pts = [(p[0] + dx, p[1] + dy, p[2] if len(p) > 2 else 0.0) for p in pts]
    msp.add_lwpolyline(pts, format="xyb", close=True, dxfattribs={"layer": "CUT"})


# --------------------------------------------------------------------------- jigsaw
def jigsaw(cols=5, rows=4, cell=40.0, r=6.0, seed=3):
    """Puzzle pieces with round tabs; neighbouring pieces fit only one way."""
    rnd = random.Random(seed)
    h_tab = [[rnd.choice((-1, 1)) for _ in range(cols)] for _ in range(rows + 1)]   # +1 bumps up
    v_tab = [[rnd.choice((-1, 1)) for _ in range(cols + 1)] for _ in range(rows)]   # +1 bumps right

    def edge(a, b, out):
        """Vertices from a towards b (b excluded). out=+1: half-circle tab sticks out of
        the piece (to the right of a->b on a CCW outline), -1: it is a socket, 0: straight."""
        (ax, ay), (bx, by) = a, b
        if out == 0:
            return [(ax, ay, 0.0)]
        ux, uy = (bx - ax) / cell, (by - ay) / cell
        m0 = (ax + ux * (cell / 2 - r), ay + uy * (cell / 2 - r))
        m1 = (ax + ux * (cell / 2 + r), ay + uy * (cell / 2 + r))
        return [(ax, ay, 0.0), (m0[0], m0[1], float(out)), (m1[0], m1[1], 0.0)]   # bulge +1 swings right

    pieces = []
    for j in range(rows):
        for i in range(cols):
            x0, y0, x1, y1 = i * cell, j * cell, (i + 1) * cell, (j + 1) * cell
            bottom = 0 if j == 0 else -h_tab[j][i]
            right = 0 if i == cols - 1 else v_tab[j][i + 1]
            top = 0 if j == rows - 1 else h_tab[j + 1][i]
            left = 0 if i == 0 else -v_tab[j][i]
            pts = (edge((x0, y0), (x1, y0), bottom) + edge((x1, y0), (x1, y1), right)
                   + edge((x1, y1), (x0, y1), top) + edge((x0, y1), (x0, y0), left))
            pieces.append([(x - x0 + r, y - y0 + r, b) for x, y, b in pts])
    rnd.shuffle(pieces)
    return pieces, (cell + 2 * r, cell + 2 * r)


# --------------------------------------------------------------------------- polyominoes
TETROMINOES = {
    "I": [(0, 0), (1, 0), (2, 0), (3, 0)], "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)], "S": [(0, 0), (1, 0), (1, 1), (2, 1)],
    "Z": [(1, 0), (2, 0), (0, 1), (1, 1)], "L": [(0, 0), (1, 0), (2, 0), (2, 1)],
    "J": [(0, 0), (1, 0), (2, 0), (0, 1)],
}


def cells_outline(cells, size):
    """Outline (CCW) of a set of unit cells."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    poly = unary_union([box(x * size, y * size, (x + 1) * size, (y + 1) * size) for x, y in cells]).simplify(0)
    from shapely.geometry.polygon import orient
    return [tuple(c) for c in list(orient(poly).exterior.coords)[:-1]]


def polyominoes(per_kind=6, size=20.0, seed=5):
    rnd = random.Random(seed)
    shapes = [cells_outline(c, size) for c in TETROMINOES.values() for _ in range(per_kind)]
    rnd.shuffle(shapes)
    return shapes


# --------------------------------------------------------------------------- finger-joint panels
def comb(length, finger, t, start_out):
    """Offsets along one edge: list of (s, out) steps, out = 0 or t."""
    n = max(3, int(length // finger) | 1)            # odd number of fingers
    w = length / n
    return [(k * w, t if (k % 2 == 0) == start_out else 0.0) for k in range(n)], w


def panel(w, h, finger=12.0, t=4.0, pattern=(True, False, True, False)):
    """Rectangle w x h whose four edges carry finger joints sticking out by t."""
    pts = []
    corners = [((0, 0), (1, 0), (0, -1), w), ((w, 0), (0, 1), (1, 0), h), ((w, h), (-1, 0), (0, 1), w), ((0, h), (0, -1), (-1, 0), h)]
    for ((cx, cy), (ux, uy), (nx, ny), length), start_out in zip(corners, pattern):
        steps, fw = comb(length, finger, t, start_out)
        for s, out in steps:
            pts.append((cx + ux * s + nx * out, cy + uy * s + ny * out))
            pts.append((cx + ux * (s + fw) + nx * out, cy + uy * (s + fw) + ny * out))
    clean = []
    for p in pts:
        p = (round(p[0], 6), round(p[1], 6))
        if not clean or clean[-1] != p:
            clean.append(p)
    if clean[0] == clean[-1]:
        clean.pop()
    return clean


def box_panels():
    W, D, H = 180.0, 120.0, 90.0
    sets = [(W, D, (True, True, True, True)), (W, D, (True, True, True, True)),
            (W, H, (False, True, False, True)), (W, H, (False, True, False, True)),
            (D, H, (False, False, False, False)), (D, H, (False, False, False, False))]
    return [panel(w, h, pattern=p) for w, h, p in sets] * 2


# --------------------------------------------------------------------------- gears, rings, brackets
def gear(teeth, module=3.0):
    """Simple trapezoid-tooth gear outline."""
    rp = module * teeth / 2
    ra, rf = rp + module, rp - 1.25 * module
    pts = []
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        da = 2 * math.pi / teeth
        for frac, r in ((0.0, rf), (0.18, rf), (0.32, ra), (0.68, ra), (0.82, rf)):
            pts.append((ra + r * math.cos(a + frac * da), ra + r * math.sin(a + frac * da)))
    return pts


def mixed(seed=11):
    """A mixed bag: gears, rings with discs that fit their holes, L brackets, plates."""
    rnd = random.Random(seed)
    items = []
    for teeth in (14, 18, 22, 30):
        items.append(("poly", gear(teeth), 2 * (3.0 * teeth / 2 + 3.0)))
    for r_out, r_in in ((60, 42), (45, 30), (38, 25)):
        items.append(("ring", (r_out, r_in), 2 * r_out))
        items.append(("disc", r_in - 4, 2 * (r_in - 4)))
    for _ in range(6):
        a, b, t = rnd.choice((60, 80, 100)), rnd.choice((40, 50, 60)), rnd.choice((15, 20))
        items.append(("poly", [(0, 0), (a, 0), (a, t), (t, t), (t, b), (0, b)], max(a, b)))
    for _ in range(8):
        w, h = rnd.choice((30, 45, 70, 90)), rnd.choice((20, 30, 40))
        items.append(("poly", [(0, 0), (w, 0), (w, h), (0, h)], max(w, h)))
    rnd.shuffle(items)
    return items


# --------------------------------------------------------------------------- writers
def write_polys(path, polys):
    doc = new_doc()
    msp = doc.modelspace()
    sizes = []
    for pts in polys:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        sizes.append((max(xs) - min(xs) + 16, max(ys) - min(ys) + 16))
    for pts, (x, y) in zip(polys, scatter(sizes)):
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        add_poly(msp, [(p[0] - x0, p[1] - y0) + tuple(p[2:]) for p in pts], x + 8, y + 8)
    doc.saveas(path)


def write_mixed(path, items):
    doc = new_doc()
    msp = doc.modelspace()
    for (kind, data, size), (x, y) in zip(items, scatter([(it[2], it[2]) for it in items], gap=15)):
        if kind == "poly":
            add_poly(msp, data, x, y)
        elif kind == "ring":
            ro, ri = data
            msp.add_circle((x + ro, y + ro), ro, dxfattribs={"layer": "CUT"})
            msp.add_circle((x + ro, y + ro), ri, dxfattribs={"layer": "CUT"})
        else:
            msp.add_circle((x + data, y + data), data, dxfattribs={"layer": "CUT"})
    doc.saveas(path)


DEMOS = {
    "jigsaw": (lambda path: write_polys(path, jigsaw()[0]), 180),
    "tetromino": (lambda path: write_polys(path, polyominoes()), 200),
    "box_panels": (lambda path: write_polys(path, box_panels()), 300),
    "mixed": (lambda path: write_mixed(path, mixed()), 320),
}
"""name -> (writer, suggested sheet height in mm)"""


def write_demo(name, path):
    DEMOS[name][0](path)
    return path


def main(argv=None):
    out = Path((argv or sys.argv[1:] or ["examples"])[0])
    out.mkdir(parents=True, exist_ok=True)
    for name in DEMOS:
        write_demo(name, out / f"{name}.dxf")
    print("wrote", ", ".join(f"{n}.dxf" for n in DEMOS), "to", out)


if __name__ == "__main__":
    main()
