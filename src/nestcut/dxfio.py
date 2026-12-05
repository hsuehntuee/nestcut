"""Reading cut primitives from DXF files and writing them back."""
from __future__ import annotations

import math
import re

import ezdxf
from ezdxf import recover
from ezdxf.math import bulge_to_arc

from .geometry import ARC_TOL, SKIP_LAYER, TAU


# --------------------------------------------------------------------------- import
def _poly_prims(points, closed, mirror):
    """points: (x, y, bulge) of a 2D polyline."""
    out = []
    n = len(points)
    for i in range(n if closed else n - 1):
        x1, y1, b = points[i]
        x2, y2, _ = points[(i + 1) % n]
        if mirror:
            x1, x2, b = -x1, -x2, -b
        if abs(b) < 1e-9:
            out.append(("L", x1, y1, x2, y2))
        else:
            c, a0, a1, r = bulge_to_arc((x1, y1), (x2, y2), b)
            out.append(("A", c[0], c[1], r, a0 % TAU, a1 % TAU))
    return out


def _entity_prims(e, out, skipped):
    t = e.dxftype()
    mirror = e.dxf.hasattr("extrusion") and e.dxf.extrusion.z < 0
    if t == "LINE":
        s, f = e.dxf.start, e.dxf.end
        out.append(("L", s.x, s.y, f.x, f.y))
    elif t == "CIRCLE":
        c = e.dxf.center
        out.append(("C", -c.x if mirror else c.x, c.y, e.dxf.radius))
    elif t == "ARC":
        c = e.dxf.center
        a0, a1 = math.radians(e.dxf.start_angle), math.radians(e.dxf.end_angle)
        if mirror:
            out.append(("A", -c.x, c.y, e.dxf.radius, (math.pi - a1) % TAU, (math.pi - a0) % TAU))
        else:
            out.append(("A", c.x, c.y, e.dxf.radius, a0 % TAU, a1 % TAU))
    elif t == "LWPOLYLINE":
        pts = [(p[0], p[1], p[4]) for p in e.get_points("xyseb")]
        out.extend(_poly_prims(pts, e.closed, mirror))
    elif t == "POLYLINE":
        if e.is_2d_polyline:
            pts = [(v.dxf.location.x, v.dxf.location.y, v.dxf.get("bulge", 0.0)) for v in e.vertices]
            out.extend(_poly_prims(pts, e.is_closed, mirror))
        else:
            pts = [(v.dxf.location.x, v.dxf.location.y, 0.0) for v in e.vertices]
            out.extend(_poly_prims(pts, e.is_closed, False))
    elif t in ("SPLINE", "ELLIPSE"):
        pts = [(p.x, p.y, 0.0) for p in e.flattening(ARC_TOL)]
        out.extend(_poly_prims(pts, False, False))
    elif t == "INSERT":
        for v in e.virtual_entities():
            _entity_prims(v, out, skipped)
    else:
        skipped[t] = skipped.get(t, 0) + 1


def load_prims(path, layers=None):
    """Return (prims, info).  layers=None picks cut layers automatically."""
    try:
        doc = ezdxf.readfile(path)
    except Exception:
        doc, _ = recover.readfile(path)
    msp = doc.modelspace()
    present = sorted({e.dxf.layer for e in msp})
    if layers is None:
        cut = [l for l in present if re.search(r"cut", l, re.I)]
        layers = cut or [l for l in present if not SKIP_LAYER.match(l)] or present
    prims, skipped = [], {}
    for e in msp:
        if e.dxf.layer in layers:
            _entity_prims(e, prims, skipped)
    info = {"layers_present": present, "layers_used": list(layers), "skipped_entities": skipped}
    return prims, info



def write_dxf(path, prims, sheet=None):
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.layers.add("CUT", color=7)
    msp = doc.modelspace()
    for p in prims:
        if p[0] == "L":
            msp.add_line((p[1], p[2]), (p[3], p[4]), dxfattribs={"layer": "CUT"})
        elif p[0] == "C":
            msp.add_circle((p[1], p[2]), p[3], dxfattribs={"layer": "CUT"})
        else:
            msp.add_arc((p[1], p[2]), p[3], math.degrees(p[4]), math.degrees(p[5]), dxfattribs={"layer": "CUT"})
    if sheet:
        doc.layers.add("SHEET", color=8)
        msp.add_lwpolyline([(0, 0), (sheet[0], 0), (sheet[0], sheet[1]), (0, sheet[1])], close=True, dxfattribs={"layer": "SHEET"})
    doc.saveas(path)
