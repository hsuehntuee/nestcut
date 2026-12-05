"""Docking repeated shapes into compact blocks before placement."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from .engine import Orient, Sheet, candidates, feasible, needle_free, overlap_lengths, part_rotations
from .geometry import GRID, affine, compose, snap
from .parts import Part


# ==================================================================================================
# 2b. Clustering: dock repeated shapes into compact blocks before placement
# ==================================================================================================
def _bbox_fill(poly):
    b = poly.bounds
    return poly.area / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def best_dock(X, Y, P):
    """Best way to put Y against X (X fixed, unrotated): the docking with the highest
    bounding-box fill among those that share cut length.  -> (fill, shared, rot, tx, ty)"""
    oX = Orient(X, 0.0, False)
    best = None
    for rot in part_rotations(Y, P.rotations):
        oY = Orient(Y, rot, False)
        pad = float(snap(max(oY.w, oY.h) + 10.0))
        sh = Sheet(float(snap(oX.w + 2 * pad)), float(snap(oX.h + 2 * pad)))
        sh.add(oX, pad, pad, True, 0)
        c = candidates(sh, oY, P)
        if c is None:
            continue
        tx, ty, share, _ = c
        keep = np.argsort(-share)[:60]
        keep = keep[share[keep] > 1.0]
        if len(keep) == 0:
            continue
        ok = feasible(sh, oY, tx[keep], ty[keep])
        everything = np.ones(len(sh.segs), bool)
        for k in keep[ok]:
            x, y = float(tx[k]), float(ty[k])
            shared, near = overlap_lengths(oY.segs + (x, y, x, y), sh.segs, P.min_gap)
            if shared < 1.0 or near > max(2.0, 4 * P.min_gap) or not needle_free(sh, oY, x, y, everything):
                continue
            w = max(pad + oX.w, x + oY.w) - min(pad, x)
            h = max(pad + oX.h, y + oY.h) - min(pad, y)
            fill = (oX.area + oY.area) / (w * h)
            value = fill + 0.05 * shared / (X.poly.length + Y.poly.length)
            if best is None or value > best[0]:
                best = (value, fill, shared, rot, x - pad, y - pad, w, h)
    return best[1:] if best else None


def make_cluster(X, Y, rot, tx, ty, n):
    oY = Orient(Y, rot, False)
    MY = affine(rot, False, tx - oY.off[0], ty - oY.off[1])
    poly = shapely.union(X.poly, shapely.transform(oY.poly, lambda c: c + (tx, ty)), grid_size=GRID)
    if poly.geom_type != "Polygon":
        return None
    b = poly.bounds
    shift = affine(0.0, False, -float(snap(b[0])), -float(snap(b[1])))
    members = []
    for part, M in ((X, affine()), (Y, MY)):
        for leaf, L in (part.members or [(part, affine())]):
            members.append((leaf, compose(shift, compose(M, L))))
    poly = orient(shapely.transform(poly, lambda c: snap(c + shift[:, 2])), 1.0)
    return Part(poly=poly, prims=[], source="cluster", name=f"cluster{n}", members=members)


def cluster_parts(parts, P, log=print, max_classes=10, gain=0.015):
    """Hierarchical pairing (the macro-clustering step of a placer).  Shapes that occur
    at least twice are docked pairwise; a pairing is kept when the pair fills its
    bounding box better than either shape alone, and the pairs are then treated as
    new shapes and paired again.  Complementary parts (tab piece + notch piece)
    grow into chains and blocks that a one-part-at-a-time placer cannot find."""
    limit_w = P.width or math.inf
    pool = {}
    for p in parts:
        pool.setdefault(shapely.normalize(p.poly).wkb, []).append(p)
    cache, made = {}, 0
    for _ in range(40):
        keys = sorted((k for k, v in pool.items() if len(v) >= 2), key=lambda k: -pool[k][0].poly.area * len(pool[k]))[:max_classes]
        best = None
        for i, kx in enumerate(keys):
            for ky in keys[i:]:
                if (kx, ky) not in cache:
                    X, Y = pool[kx][0], pool[ky][0]
                    try:
                        d = best_dock(X, Y, P)
                    except shapely.errors.GEOSException:
                        d = None
                    cache[(kx, ky)] = None if d is None else (d, d[0] - max(_bbox_fill(X.poly), _bbox_fill(Y.poly)))
                hit = cache[(kx, ky)]
                if hit is None or hit[1] < gain:
                    continue
                d = hit[0]
                w, h = d[5], d[6]
                if not ((w <= limit_w and h <= P.height) or (h <= limit_w and w <= P.height)):
                    continue
                if best is None or hit[1] > best[0]:
                    best = (hit[1], kx, ky, d)
        if best is None:
            break
        _, kx, ky, d = best
        pairs = len(pool[kx]) // 2 if kx == ky else min(len(pool[kx]), len(pool[ky]))
        for _ in range(pairs):
            X = pool[kx].pop()
            Y = pool[ky].pop()
            c = make_cluster(X, Y, d[2], d[3], d[4], made)
            if c is None:
                pool[kx].append(X); pool[ky].append(Y)
                cache[(kx, ky)] = None
                break
            made += 1
            pool.setdefault(shapely.normalize(c.poly).wkb, []).append(c)
    out = [p for v in pool.values() for p in v]
    blocks = [p for p in out if p.members]
    if blocks:
        log(f"  clustering: {sum(len(p.members) for p in blocks)} parts docked into {len(blocks)} blocks "
            f"(largest {max(len(p.members) for p in blocks)} parts)")
    return out
