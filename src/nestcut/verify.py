"""Independent verification of a written DXF against the placed parts."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.strtree import STRtree

from .dxfio import load_prims
from .geometry import prim_length, prim_points


# ==================================================================================================
# 5. Independent verification of a written DXF
# ==================================================================================================
def prims_to_lines(prims):
    segs = []
    for p in prims:
        pts = prim_points(p)
        segs.extend(LineString([pts[k], pts[k + 1]]) for k in range(len(pts) - 1) if (pts[k] != pts[k + 1]).any())
    return segs


def prims_to_paths(prims):
    """One polyline per primitive: buffering these is much cheaper than buffering every
    flattened segment on its own, and covers the same area."""
    out = []
    for p in prims:
        pts = prim_points(p)
        keep = np.ones(len(pts), bool)
        keep[1:] = (pts[1:] != pts[:-1]).any(axis=1)
        pts = pts[keep]
        if len(pts) >= 2:
            out.append(LineString(pts))
    return out


def _cover(paths, r):
    return shapely.union_all(shapely.buffer(np.array(paths, dtype=object), r, quad_segs=2))


def verify_sheet(dxf_path, placed, sheet_wh, min_gap=0.3):
    """placed: list of (name, polygon on sheet, cut primitives on sheet).

    The DXF is read back from disk and checked against what every part needs:
      1. no two parts overlap (beyond 20 um of numeric slack)
      2. every part lies on the sheet
      3. every cut of every part is present in the file
      4. no cut of any other part runs through a part's material
      5. the file contains nothing that is not a cut of some part
    """
    prims, _ = load_prims(dxf_path, layers=["CUT"])
    segs = prims_to_lines(prims)
    tree = STRtree(segs)
    cover = _cover(prims_to_paths(prims), 0.02)
    shapely.prepare(cover)
    rep = {"parts": len(placed), "overlaps": [], "off_sheet": [], "missing_cut": [], "foreign_cut": [], "stray_cut_mm": 0.0,
           "near_miss_mm": 0.0, "cut_length_mm": float(sum(prim_length(p) for p in prims))}
    polys = [pl[1] for pl in placed]
    cores = [p.buffer(-0.01, join_style="mitre") for p in polys]
    ctree = STRtree(cores)
    a, b = ctree.query(cores, predicate="intersects")
    for i, j in zip(a, b):
        if i < j:
            rep["overlaps"].append((placed[i][0], placed[j][0], round(cores[i].intersection(cores[j]).area, 4)))
    all_paths = []
    bounds = []
    for name, poly, pr in placed:
        b = poly.bounds
        if b[0] < -0.01 or b[1] < -0.01 or b[2] > sheet_wh[0] + 0.01 or b[3] > sheet_wh[1] + 0.01:
            rep["off_sheet"].append(name)
        own = shapely.MultiLineString(prims_to_lines(pr))
        all_paths.extend(prims_to_paths(pr))
        miss = own.difference(cover).length
        if miss > 0.05:
            rep["missing_cut"].append((name, round(miss, 3)))
        core = poly.buffer(-0.05, join_style="mitre")
        if not core.is_empty:
            hits = tree.query(core, predicate="intersects")
            if len(hits):
                inside = shapely.intersection(shapely.MultiLineString([segs[h] for h in hits]), core)
                foreign = inside.difference(own.buffer(0.03, quad_segs=2)).length
                if foreign > 0.05:
                    rep["foreign_cut"].append((name, round(foreign, 3)))
        bounds.append(poly.boundary)
    wanted = _cover(all_paths, 0.02)
    rep["stray_cut_mm"] = round(float(shapely.MultiLineString(segs).difference(wanted).length), 3)
    if min_gap > 0:                      # informational: cuts running closer than min_gap without coinciding
        btree = STRtree(bounds)
        a, b = btree.query(bounds, predicate="dwithin", distance=min_gap)
        for i, j in zip(a, b):
            if i < j:
                close = bounds[i].intersection(bounds[j].buffer(min_gap, quad_segs=2))
                rep["near_miss_mm"] += close.difference(bounds[j].buffer(0.01, quad_segs=2)).length
        rep["near_miss_mm"] = round(rep["near_miss_mm"], 1)
    rep["ok"] = not (rep["overlaps"] or rep["off_sheet"] or rep["missing_cut"] or rep["foreign_cut"] or rep["stray_cut_mm"] > 0.05)
    return rep
