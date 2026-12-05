"""The nesting engine: free-area corner table, candidate positions, greedy
construction and rip-up-and-re-place refinement."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from .geometry import GRID, TAU, rot_matrix, snap

# ==================================================================================================
# 2. Nesting engine
# ==================================================================================================
ATOL = 2e-3            # rad, edges count as parallel
DTOL = 2.5e-3          # mm, lines count as coincident
SHRINK = 5e-3          # mm, allowed numeric interpenetration


@dataclass
class Params:
    height: float = 600.0          # sheet height (y); strip grows along x
    width: float | None = None     # None = open strip, else fixed sheets width x height
    rotations: str = "auto"        # 'auto' | 'ortho' | 'none'
    flip: bool = False
    fill_holes: bool = True
    min_gap: float = 0.3           # forbid parallel cuts closer than this unless coincident (0 = off)
    w_share: float = 6.0           # mm2 of sheet one mm of shared cut is worth
    w_touch: float = 1.5           # same for hugging the sheet border
    w_len: float = 1.0             # weight of strip growth (x height)
    w_x: float = 0.25              # leftward pull, times part height
    w_y: float = 0.02              # downward pull, times part width
    hole_min: float = 0.0          # holes narrower than this are treated as solid while nesting
    w_dead: float = 1.0            # penalty per mm2 of free space made too narrow to use
    dead_r: float = 0.0            # half-width below which free space counts as dead (0 = automatic)
    lookahead: int = 1             # >1: repeated shapes may jump the queue (rarely pays off; clustering does it better)
    w_big: float = 0.05            # preference for the bigger part among those (per mm2)
    topk: int = 24                 # feasible candidates scored exactly per part
    max_tests: int = 6000
    order: str = "area"
    seed: int = 0
    rec_dir: str = ""              # if set, every run writes its placement events here (web UI replay)


# --------------------------------------------------------------------------- geometry helpers
def ring_wedges(coords):
    """Per vertex of a closed ring (interior on the left): out-ray angle, interior angle, edge lengths."""
    P = coords[:-1]
    din = P - np.roll(P, 1, axis=0)
    dout = np.roll(P, -1, axis=0) - P
    a = np.arctan2(dout[:, 1], dout[:, 0]) % TAU
    b = np.arctan2(-din[:, 1], -din[:, 0]) % TAU
    phi = (b - a) % TAU
    return P, a, phi, np.hypot(din[:, 0], din[:, 1]), np.hypot(dout[:, 0], dout[:, 1]), np.roll(P, 1, axis=0), np.roll(P, -1, axis=0)


def corner_mask(phi, lin, lout):
    dev = np.abs(phi - math.pi)
    longest = np.maximum(lin, lout)
    return ~((dev < 0.05) | ((dev < 0.3) & (longest < 4.0)) | (longest < 1.0))


def poly_segments(geom):
    out = []
    for p in shapely.get_parts(geom):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            out.append(np.hstack([c[:-1], c[1:]]))
    return np.vstack(out) if out else np.zeros((0, 4))


def overlap_lengths(P, S, gap=0.0):
    """Total length where segments P coincide with segments S, and where they run
    parallel at a distance in (DTOL, gap)."""
    if len(P) == 0 or len(S) == 0:
        return 0.0, 0.0
    shared = near = 0.0
    step = max(1, int(2_000_000 // max(1, len(S))))
    for k in range(0, len(P), step):
        Q = P[k:k + step]
        p0 = Q[:, None, :2]
        d = Q[:, 2:] - Q[:, :2]
        ln = np.hypot(d[:, 0], d[:, 1])
        ok = ln > 1e-9
        u = np.zeros_like(d)
        u[ok] = d[ok] / ln[ok, None]
        ux, uy = u[:, 0][:, None], u[:, 1][:, None]
        s0 = S[None, :, :2] - p0
        s1 = S[None, :, 2:] - p0
        c0 = ux * s0[..., 1] - uy * s0[..., 0]
        c1 = ux * s1[..., 1] - uy * s1[..., 0]
        t0 = ux * s0[..., 0] + uy * s0[..., 1]
        t1 = ux * s1[..., 0] + uy * s1[..., 1]
        ov = np.clip(np.minimum(np.maximum(t0, t1), ln[:, None]) - np.maximum(np.minimum(t0, t1), 0.0), 0.0, None)
        col = (np.abs(c0) < DTOL) & (np.abs(c1) < DTOL)
        shared += float(ov[col].sum())
        if gap > 0:
            a0, a1 = np.abs(c0), np.abs(c1)
            nm = ~col & (c0 * c1 > 0) & (np.maximum(a0, a1) < gap) & (np.abs(c0 - c1) < 0.05 * np.maximum(ov, 1e-9) + DTOL)
            near += float(ov[nm].sum())
    return shared, near


# --------------------------------------------------------------------------- oriented part
class Orient:
    """A part at one rotation (and mirror), shifted so its bbox starts at the origin."""

    def __init__(self, part, rot, flip, hole_min=0.0):
        R = rot_matrix(rot)

        def f(c):
            c = np.array(c, dtype=float)
            if flip:
                c[:, 0] = -c[:, 0]
            return c @ R.T

        src = part.poly
        if hole_min > 0 and src.interiors:
            keep = [r for r in src.interiors if min(r.bounds[2] - r.bounds[0], r.bounds[3] - r.bounds[1]) >= hole_min]
            src = Polygon(src.exterior, keep)
        poly = shapely.transform(src, f)
        b = poly.bounds
        self.off = snap(np.array([b[0], b[1]]))
        poly = shapely.transform(poly, lambda c: snap(c - self.off))
        if not poly.is_valid:
            poly = max(shapely.get_parts(shapely.make_valid(poly)), key=lambda g: g.area)
        poly = orient(poly, 1.0)
        self.poly = poly
        self.rot, self.flip = rot, flip
        self._needle_core = None
        b = poly.bounds
        self.w, self.h = b[2], b[3]
        self.area = poly.area
        sh = poly.buffer(-SHRINK, join_style="mitre")
        self.shrunk = sh if not sh.is_empty else poly
        self.ncoord = shapely.count_coordinates(self.shrunk)
        self.segs = poly_segments(poly)
        ext = np.asarray(poly.exterior.coords)
        self.ext_segs = np.hstack([ext[:-1], ext[1:]])
        inner = np.asarray(max(shapely.get_parts(self.shrunk), key=lambda g: g.area).exterior.coords)             if not sh.is_empty else ext
        self.sh_segs = np.hstack([inner[:-1], inner[1:]])
        self.key = shapely.normalize(poly).wkb

        xs, aa, ph, li, lo, real = [], [], [], [], [], []
        for ring in [poly.exterior, *poly.interiors]:
            P, a, phi, lin, lout, _, _ = ring_wedges(np.asarray(ring.coords))
            m = corner_mask(phi, lin, lout)
            xs.append(P[m]); aa.append(a[m]); ph.append(phi[m]); li.append(lin[m]); lo.append(lout[m])
            real.append(np.ones(m.sum(), bool))
        # bbox corners let curved parts settle into corners of the free area
        xs.append(np.array([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]], float))
        aa.append(np.array([0, 0.5, 1.0, 1.5]) * math.pi)
        ph.append(np.full(4, math.pi / 2)); li.append(np.zeros(4)); lo.append(np.zeros(4))
        real.append(np.zeros(4, bool))
        self.vx = np.vstack(xs); self.va = np.concatenate(aa); self.vphi = np.concatenate(ph)
        self.vlin = np.concatenate(li); self.vlout = np.concatenate(lo); self.vreal = np.concatenate(real)
        straight = float(self.vlout[self.vreal].sum())
        self.curvy = straight < 0.5 * poly.exterior.length

    def needle_core(self):
        """The part shrunk by NEEDLE (prepared, computed once per orientation)."""
        if self._needle_core is None:
            core = self.poly.buffer(-NEEDLE, join_style="mitre")
            if not core.is_empty:
                shapely.prepare(core)
            self._needle_core = core
        return self._needle_core

    def placed(self, tx, ty, filled=False):
        p = Polygon(self.poly.exterior) if filled else self.poly
        return shapely.transform(p, lambda c: snap(c + (tx, ty)))


def part_rotations(part, mode):
    if mode == "none":
        return [0.0]
    rots = [0.0, 90.0, 180.0, 270.0]
    if mode == "ortho":
        return rots
    segs = poly_segments(part.poly)
    d = segs[:, 2:] - segs[:, :2]
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.round(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0, 2) % 90.0
    tot = {}
    for a, l in zip(ang, ln):
        if l >= 5.0 and 0.05 < a < 89.95:
            tot[a] = tot.get(a, 0.0) + l
    for a, _ in sorted(tot.items(), key=lambda kv: -kv[1])[:2]:
        rots += [(-a + k) % 360.0 for k in (0.0, 90.0, 180.0, 270.0)]
    return rots


# --------------------------------------------------------------------------- sheet state
_sheet_ids = iter(range(1, 10**9))


class Sheet:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.uid = next(_sheet_ids)
        self.free = box(0, 0, W, H)
        self.used = 0.0                       # right end of what is placed
        self.segs = np.zeros((0, 4))          # boundaries of placed parts
        self.osegs = np.zeros((0, 4))         # outer boundaries only (obstacles for sliding)
        self.items = []
        self.area = 0.0                       # material placed
        self._shared = 0.0
        self._refresh()

    def moment(self):
        return sum(o.area * (x + o.w) for _, o, x, y in self.items)

    def shared_length(self):
        if self._shared is None:
            seg = shared_segments([o.segs + (x, y, x, y) for _, o, x, y in self.items]) if len(self.items) > 1 else np.zeros((0, 4))
            self._shared = float(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]).sum())
        return self._shared

    _STATE = ("free", "used", "segs", "osegs", "area", "_shared", "vx", "va", "vphi", "vlin", "vlout", "vbin", "vbout")

    def snapshot(self):
        state = {k: getattr(self, k) for k in self._STATE}
        state["items"] = list(self.items)
        return state

    def restore(self, state):
        for k, v in state.items():
            setattr(self, k, list(v) if k == "items" else v)
        shapely.prepare(self.free)

    def rebuild(self, items, fill_holes):
        """Reset the sheet to exactly these placed parts."""
        self.items = list(items)
        polys = [o.placed(x, y, filled=not fill_holes) for _, o, x, y in items]
        free = box(0, 0, self.W, self.H)
        if polys:
            free = shapely.difference(free, shapely.union_all(polys, grid_size=GRID), grid_size=GRID)
        keep = [g for g in shapely.get_parts(shapely.get_parts(free)) if g.geom_type == "Polygon" and g.area > 1e-6]
        self.free = shapely.multipolygons(keep) if keep else Polygon()
        self.segs = np.vstack([o.segs + (x, y, x, y) for _, o, x, y in items]) if items else np.zeros((0, 4))
        self.osegs = np.vstack([o.ext_segs + (x, y, x, y) for _, o, x, y in items]) if items else np.zeros((0, 4))
        self.used = max((x + o.w for _, o, x, y in items), default=0.0)
        self.area = sum(o.area for _, o, x, y in items)
        self._shared = None
        self._refresh()

    def _on_border(self, A, B):
        W, H = self.W, self.H
        return (((A[:, 0] == 0) & (B[:, 0] == 0)) | ((A[:, 0] == W) & (B[:, 0] == W))
                | ((A[:, 1] == 0) & (B[:, 1] == 0)) | ((A[:, 1] == H) & (B[:, 1] == H)))

    def _refresh(self):
        """Corner table of the free area: position, out-ray angle, interior angle, edge
        lengths and whether the adjacent edges lie on the sheet border."""
        polys = [p for p in shapely.get_parts(self.free) if p.geom_type == "Polygon" and p.area > 1e-4]
        shapely.prepare(self.free)
        empty = np.zeros(0)
        if not polys:
            self.vx = np.zeros((0, 2)); self.va = self.vphi = self.vlin = self.vlout = empty
            self.vbin = self.vbout = np.zeros(0, bool)
            return
        rings = shapely.get_rings(shapely.orient_polygons(np.array(polys, dtype=object)))
        coords, ridx = shapely.get_coordinates(rings, return_index=True)
        counts = np.bincount(ridx)
        ends = np.cumsum(counts) - 1
        keep = np.ones(len(coords), bool)
        keep[ends] = False                                     # closing point repeats the first
        P, r = coords[keep], ridx[keep]
        n = counts - 1
        starts = np.cumsum(n) - n
        local = np.arange(len(P)) - starts[r]
        prev = P[starts[r] + (local - 1) % n[r]]
        nxt = P[starts[r] + (local + 1) % n[r]]
        din, dout = P - prev, nxt - P
        a = np.arctan2(dout[:, 1], dout[:, 0]) % TAU
        phi = (np.arctan2(-din[:, 1], -din[:, 0]) % TAU - a) % TAU
        lin, lout = np.hypot(din[:, 0], din[:, 1]), np.hypot(dout[:, 0], dout[:, 1])
        m = corner_mask(phi, lin, lout)
        self.vx, self.va, self.vphi, self.vlin, self.vlout = P[m], a[m], phi[m], lin[m], lout[m]
        self.vbin, self.vbout = self._on_border(prev[m], P[m]), self._on_border(P[m], nxt[m])

    def add(self, o, tx, ty, fill_holes, tag):
        placed = o.placed(tx, ty, filled=not fill_holes)
        try:
            free = shapely.difference(self.free, placed, grid_size=GRID)
        except shapely.errors.GEOSException:
            free = shapely.difference(shapely.make_valid(self.free), shapely.make_valid(placed))
        # an exact fit can leave zero-width leftovers (lines, points): only areas are free space
        polys = [g for g in shapely.get_parts(shapely.get_parts(free)) if g.geom_type == "Polygon" and g.area > 1e-6]
        self.free = shapely.multipolygons(polys) if polys else Polygon()
        self.segs = np.vstack([self.segs, o.segs + (tx, ty, tx, ty)])
        self.osegs = np.vstack([self.osegs, o.ext_segs + (tx, ty, tx, ty)])
        self.used = max(self.used, tx + o.w)
        self.items.append((tag, o, tx, ty))
        self.area += o.area
        self._shared = None
        self._refresh()


def candidates(sheet, o, P):
    """All snap positions of orientation o on the sheet: arrays (tx, ty, share_est, touch_est)."""
    if len(sheet.vx) == 0:
        return None
    d = (o.va[None, :] - sheet.va[:, None]) % TAU
    d[d > TAU - ATOL] = 0.0
    end = d + o.vphi[None, :] - sheet.vphi[:, None]
    fits = end <= ATOL
    so = d < ATOL
    si = np.abs(end) < ATOL
    real = o.vreal[None, :]
    ok = fits & (((so | si) & real) | (~real & (sheet.vphi[:, None] < math.pi - ATOL)))
    i, j = np.nonzero(ok)
    if len(i) == 0:
        return None
    tx = sheet.vx[i, 0] - o.vx[j, 0]
    ty = sheet.vx[i, 1] - o.vx[j, 1]
    inb = (tx > -1e-9) & (ty > -1e-9) & (tx + o.w < sheet.W + 1e-9) & (ty + o.h < sheet.H + 1e-9)
    i, j, tx, ty = i[inb], j[inb], tx[inb], ty[inb]
    if len(i) == 0:
        return None
    eo = np.minimum(sheet.vlout[i], o.vlout[j]) * so[i, j]
    ei = np.minimum(sheet.vlin[i], o.vlin[j]) * si[i, j]
    share = eo * ~sheet.vbout[i] + ei * ~sheet.vbin[i]
    touch = eo * sheet.vbout[i] + ei * sheet.vbin[i]
    tx, ty = snap(tx), snap(ty)
    # same translation reached through several vertex pairs: keep the best estimate
    key = np.round(tx / GRID).astype(np.int64) * 100_000_007 + np.round(ty / GRID).astype(np.int64)
    order = np.lexsort((-(share + 0.25 * touch), key))
    first = np.ones(len(order), bool)
    first[1:] = key[order][1:] != key[order][:-1]
    sel = order[first]
    return tx[sel], ty[sel], share[sel], touch[sel]


def feasible(sheet, o, tx, ty):
    n = len(tx)
    geoms = np.full(n, o.shrunk, dtype=object)
    shift = np.repeat(np.column_stack([tx, ty]), o.ncoord, axis=0)
    moved = shapely.transform(geoms, lambda c: c + shift)
    return shapely.covers(sheet.free, moved)


def dead_space(sheet, o, x, y, r):
    """Free area around the part that this placement turns into slots and pockets
    narrower than 2 r (unusable for most parts) -- the whitespace cost of the move."""
    def narrow(g):
        if g.is_empty:
            return 0.0
        with np.errstate(all="ignore"):
            return g.area - g.buffer(-r, join_style="mitre").buffer(r, join_style="mitre").area

    try:
        window = box(x - 3 * r, y - 3 * r, x + o.w + 3 * r, y + o.h + 3 * r)
        before = shapely.intersection(sheet.free, window, grid_size=GRID)
        after = shapely.difference(before, shapely.transform(o.poly, lambda c: c + (x, y)), grid_size=GRID)
        return narrow(after) - narrow(before)          # negative when the part plugs a slot
    except shapely.errors.GEOSException:
        return 0.0


NEEDLE = 0.02          # mm, deepest a hair-thin tip may reach into a neighbour


def needle_free(sheet, o, x, y, near_mask):
    """The shrink test cannot see spikes thinner than 2 x SHRINK (e.g. the cusp where
    two arcs meet).  Make sure no vertex of the new part sits inside placed material
    and no placed vertex sits inside the new part."""
    pts = shapely.points(o.segs[:, :2] + (x, y))
    if not shapely.dwithin(sheet.free, pts, NEEDLE).all():
        return False
    S = sheet.segs[near_mask]
    if len(S):
        inner = o.needle_core()
        if not inner.is_empty and shapely.contains(inner, shapely.points(S[:, :2] - (x, y))).any():
            return False
    return True


def _ray_gap(V, S):
    """Smallest distance points V can travel towards -x before hitting segments S."""
    if len(V) == 0 or len(S) == 0:
        return np.inf
    S = S[np.abs(S[:, 3] - S[:, 1]) > 1e-12]           # horizontal segments are never hit head-on
    if len(S) == 0:
        return np.inf
    # Only pairs whose y ranges overlap matter: sort the points by y and give every
    # segment the slice of points inside its y range, instead of testing all pairs.
    V = V[np.argsort(V[:, 1], kind="stable")]
    vy_sorted = V[:, 1]
    y0, y1, x0, x1 = S[:, 1], S[:, 3], S[:, 0], S[:, 2]
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    first = np.searchsorted(vy_sorted, lo, side="left")
    count = np.searchsorted(vy_sorted, hi, side="right") - first
    total = int(count.sum())
    if total == 0:
        return np.inf
    seg = np.repeat(np.arange(len(S)), count)
    pt = np.arange(total) - np.repeat(np.cumsum(count) - count, count) + np.repeat(first, count)
    inv = 1.0 / (y1 - y0)
    vy = V[pt, 1]
    xs = x0[seg] + (vy - y0[seg]) * inv[seg] * (x1 - x0)[seg]
    dist = V[pt, 0] - xs
    dist = dist[dist > -1e-7]
    return float(dist.min()) if dist.size else np.inf


def slide(sheet, o, x, y, down=False):
    """Move the part left (or down) until first contact; returns the new coordinate."""
    E = o.sh_segs + (x, y, x, y)
    S = sheet.osegs
    if down:
        E = E[:, [1, 0, 3, 2]]
        S = S[:, [1, 0, 3, 2]]
        pos = y
    else:
        pos = x
    lo = min(E[:, 1].min(), E[:, 3].min()); hi = max(E[:, 1].max(), E[:, 3].max())
    right = max(E[:, 0].max(), E[:, 2].max())
    m = (np.minimum(S[:, 1], S[:, 3]) <= hi) & (np.maximum(S[:, 1], S[:, 3]) >= lo) & (np.minimum(S[:, 0], S[:, 2]) <= right)
    S = S[m]
    d = min(E[:, 0].min(), E[:, 2].min())                    # the border
    d = min(d, _ray_gap(E[:, :2], S))
    if len(S):
        U = np.vstack([S[:, :2], S[:, 2:]]) * (-1, 1)        # mirror: obstacle corners fly right into the part
        d = min(d, _ray_gap(U, E * (-1, 1, -1, 1)))
    return float(snap(pos - max(0.0, d - SHRINK)))


def slide_candidates(sheet, o):
    """Bottom-left style positions reached by dropping the part in from the right."""
    x0 = float(snap(min(sheet.used + 1.0, sheet.W - o.w)))
    if x0 < 0 or o.h > sheet.H:
        return []
    ys = {0.0, float(snap(sheet.H - o.h))}
    m = sheet.vx[:, 0] > sheet.used - 2 * o.w
    for v in sheet.vx[m, 1]:
        ys.add(float(v)); ys.add(float(v - o.h))
    ys = sorted({round(v, 0): v for v in ys if 0 <= v <= sheet.H - o.h + 1e-9}.values())
    if len(ys) > 7:
        ys = [ys[i] for i in np.linspace(0, len(ys) - 1, 7).round().astype(int)]
    out = set()
    start = feasible(sheet, o, np.full(len(ys), x0), np.array(ys))
    for y in (y for y, ok in zip(ys, start) if ok):
        x = slide(sheet, o, x0, y)
        y2 = slide(sheet, o, x, y, down=True)
        if y2 != y:
            x = slide(sheet, o, x, y2)
        out.add((x, y2))
    return list(out)


def pocket_candidates(sheet, o):
    """Positions that centre the part in an enclosed pocket of free area, such as the
    round hole of a ring: a pocket without corners gives the corner matcher nothing to
    snap to, and sliding in from the right cannot reach it."""
    out = []
    for g in shapely.get_parts(sheet.free):
        if g.geom_type != "Polygon" or g.area < o.area:
            continue
        x0, y0, x1, y1 = g.bounds
        if x1 - x0 < o.w or y1 - y0 < o.h or x1 >= sheet.W - 1e-6 or (sheet.W > sheet.used + 1e-6 and x1 >= sheet.used - 1e-6):
            continue                        # not enclosed: the open end of the strip or sheet
        c = g.centroid
        for cx, cy in ((c.x, c.y), ((x0 + x1) / 2, (y0 + y1) / 2)):
            out.append((float(snap(cx - o.w / 2)), float(snap(cy - o.h / 2))))
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- greedy construction
class Nester:
    def __init__(self, parts, params):
        self.parts = parts
        if params.fill_holes and params.hole_min <= 0 and parts:
            small = min(min(p.poly.bounds[2] - p.poly.bounds[0], p.poly.bounds[3] - p.poly.bounds[1]) for p in parts)
            params = replace(params, hole_min=max(1.0, 0.98 * small))
        if params.dead_r <= 0 and parts:
            sides = sorted(min(p.poly.bounds[2] - p.poly.bounds[0], p.poly.bounds[3] - p.poly.bounds[1]) for p in parts)
            params = replace(params, dead_r=float(min(40.0, max(2.0, 0.5 * sides[len(sides) // 2]))))
        self.P = params
        self._orients = {}
        self.rec_file = None               # event stream for the web UI
        self.events, self._committed, self._flushed, self._shapes, self._last_flush = [], 0, 0, set(), 0.0

    # ---- event recording ----------------------------------------------------------------
    def record(self, ev):
        if self.rec_file:
            self.events.append(ev)

    def record_add(self, idx, o, sheet, x, y, quiet=False):
        if not self.rec_file:
            return
        key = f"{idx}|{o.rot:g}|{int(o.flip)}"
        if key not in self._shapes:
            self._shapes.add(key)
            rings = [np.round(np.asarray(r.coords)[:-1], 2).tolist() for r in [o.poly.exterior, *o.poly.interiors]]
            self.events.append({"op": "shape", "k": key, "rings": rings, "w": round(o.w, 2), "h": round(o.h, 2)})
        ev = {"op": "add", "i": idx, "k": key, "s": sheet.uid, "x": round(float(x), 3), "y": round(float(y), 3)}
        if quiet:
            ev["q"] = 1
        self.events.append(ev)

    def commit_events(self, force=False):
        self._committed = len(self.events)
        if self.rec_file and (force or time.time() - self._last_flush > 0.5):
            with open(self.rec_file, "a", encoding="utf-8") as fh:
                for ev in self.events[self._flushed:self._committed]:
                    fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
            self._flushed = self._committed
            self._last_flush = time.time()

    def discard_events(self):
        for ev in self.events[self._committed:]:
            if ev["op"] == "shape":                 # a dropped shape must be sent again when next used
                self._shapes.discard(ev["k"])
        del self.events[self._committed:]

    def orients(self, idx):
        part = self.parts[idx]
        key = shapely.normalize(part.poly).wkb
        if key not in self._orients:
            seen, out = set(), []
            for flip in ([False, True] if self.P.flip else [False]):
                for rot in part_rotations(part, self.P.rotations):
                    o = Orient(part, rot, flip, self.P.hole_min)
                    if o.h > self.P.height + 1e-9 or (self.P.width and o.w > self.P.width + 1e-9):
                        continue
                    if o.key not in seen:
                        seen.add(o.key)
                        out.append(o)
            self._orients[key] = out
        return self._orients[key]

    def best_on_sheet(self, sheet, idx):
        P = self.P
        pool = []
        for oi, o in enumerate(self.orients(idx)):
            c = candidates(sheet, o, P)
            if c is None:
                continue
            tx, ty, share, touch = c
            ext = np.clip(tx + o.w - sheet.used, 0, None)
            pre = P.w_share * share + P.w_touch * touch - P.w_len * sheet.H * ext - P.w_x * o.h * tx - P.w_y * o.w * ty
            pool.append((np.full(len(tx), oi), tx, ty, touch, pre))
        orients = self.orients(idx)
        if not pool:
            self._cands = []
            self._slide_best(sheet, orients, None)
            return self._finish(sheet)
        oi = np.concatenate([p[0] for p in pool]); tx = np.concatenate([p[1] for p in pool])
        ty = np.concatenate([p[2] for p in pool]); touch = np.concatenate([p[3] for p in pool])
        pre = np.concatenate([p[4] for p in pool])
        order = np.argsort(-pre)[:P.max_tests]
        best, accepted = None, 0
        self._cands = []
        for k in range(0, len(order), 96):                 # best-first; stop once topk positions passed every check
            chunk = order[k:k + 96]
            found = []
            for o_id in np.unique(oi[chunk]):
                sel = chunk[oi[chunk] == o_id]
                okm = feasible(sheet, orients[o_id], tx[sel], ty[sel])
                found.extend(sel[okm].tolist())
            for c in sorted(found, key=lambda c: -pre[c]):
                self._accepted = False
                best = self._score(sheet, orients[oi[c]], tx[c], ty[c], touch[c], best)
                accepted += self._accepted
                if accepted >= P.topk:
                    break
            if accepted >= P.topk:
                break
        if best is None or best[1].curvy or best[2] + best[1].w > sheet.used + 1e-6:
            best = self._slide_best(sheet, orients, best)
        return self._finish(sheet)

    def _finish(self, sheet, n=8):
        """Add the dead-space term to the n best positions and return the winner."""
        P = self.P
        pool = sorted(self._cands, key=lambda c: -c[0])
        self._cands = []
        if not pool:
            return None
        if P.w_dead <= 0:
            return pool[0]
        best = None
        for score, o, x, y, shared in pool[:n]:
            score -= P.w_dead * dead_space(sheet, o, x, y, P.dead_r)
            if best is None or score > best[0]:
                best = (score, o, x, y, shared)
        return best

    def _slide_best(self, sheet, orients, best):
        for o in orients:
            cand = slide_candidates(sheet, o) + pocket_candidates(sheet, o)
            if not cand:
                continue
            xs = np.array([c[0] for c in cand]); ys = np.array([c[1] for c in cand])
            for k in np.nonzero(feasible(sheet, o, xs, ys))[0]:
                best = self._score(sheet, o, xs[k], ys[k], 0.0, best)
        return best

    def _score(self, sheet, o, x, y, touch, best):
        P = self.P
        g = max(P.min_gap, DTOL)
        near_mask = ((np.minimum(sheet.segs[:, 0], sheet.segs[:, 2]) < x + o.w + g) & (np.maximum(sheet.segs[:, 0], sheet.segs[:, 2]) > x - g)
                     & (np.minimum(sheet.segs[:, 1], sheet.segs[:, 3]) < y + o.h + g) & (np.maximum(sheet.segs[:, 1], sheet.segs[:, 3]) > y - g))
        shared, near = overlap_lengths(o.segs + (x, y, x, y), sheet.segs[near_mask], P.min_gap)
        if near > max(2.0, 4 * P.min_gap):
            return best
        if not needle_free(sheet, o, x, y, near_mask):
            return best
        ext = max(0.0, x + o.w - sheet.used)
        score = P.w_share * shared + P.w_touch * touch - P.w_len * sheet.H * ext - P.w_x * o.h * x - P.w_y * o.w * y
        self._accepted = True
        self._cands.append((score, o, x, y, shared))
        if best is None or score > best[0]:
            best = (score, o, x, y, shared)
        return best

    # ---- construction -----------------------------------------------------------------------
    def new_sheet(self):
        P = self.P
        W = P.width or (sum(max(p.poly.bounds[2] - p.poly.bounds[0], p.poly.bounds[3] - p.poly.bounds[1]) for p in self.parts) + 10.0)
        return Sheet(float(snap(W)), float(snap(P.height)))

    def find(self, idx, sheets):
        """Best position on the first sheet that takes the part -> (sheet, best, is_new)."""
        if not self.orients(idx):
            return None
        need = self.parts[idx].poly.area
        for sheet in sheets:
            if sheet.free.area < need:
                continue
            best = self.best_on_sheet(sheet, idx)
            if best:
                return sheet, best, False
        if self.P.width is None and sheets:
            return None
        sheet = self.new_sheet()
        best = self.best_on_sheet(sheet, idx)
        return (sheet, best, True) if best else None

    def commit(self, idx, found, sheets):
        sheet, best, is_new = found
        sheet.add(best[1], best[2], best[3], self.P.fill_holes, idx)
        self.record_add(idx, best[1], sheet, best[2], best[3])
        if is_new:
            sheets.append(sheet)

    def place(self, idx, sheets):
        found = self.find(idx, sheets)
        if found:
            self.commit(idx, found, sheets)
        return bool(found)

    def run(self, order):
        """Greedy construction.  Parts go in the given order, except that shapes which
        occur several times may jump the queue when they fit the current boundary
        better -- this is what lets complementary parts alternate into a tiling."""
        P = self.P
        sheets = [self.new_sheet()]
        cls = [shapely.normalize(p.poly).wkb for p in self.parts]
        count = {}
        for i in order:
            count[cls[i]] = count.get(cls[i], 0) + 1
        todo, failed = list(order), []
        while todo:
            picks = [todo[0]]
            if P.lookahead > 1:
                seen = {cls[todo[0]]}
                for i in todo[1:]:
                    if len(picks) >= P.lookahead:
                        break
                    if cls[i] not in seen and count[cls[i]] >= 3:
                        seen.add(cls[i])
                        picks.append(i)
            best_i, best_f, best_v = None, None, -math.inf
            for i in picks:
                f = self.find(i, sheets)
                if f is None:
                    continue
                v = f[1][0] + P.w_big * self.parts[i].poly.area - (1e12 if f[2] else 0.0)
                if v > best_v:
                    best_i, best_f, best_v = i, f, v
            if best_i is None:
                failed.append(todo.pop(0))
                continue
            self.commit(best_i, best_f, sheets)
            todo.remove(best_i)
            self.commit_events()
        lay = Layout(self.parts, sheets, failed, self.P)
        self.record({"op": "cost", "c": round(lay.cost(), 1), "stage": "built"})
        self.commit_events(force=True)
        return lay

    # ---- rip-up and re-place (the detailed-placement stage) ------------------------------
    def refine(self, lay, seconds, rng):
        """Rip-up and re-place with simulated annealing.

        Victims are chosen where the cost is decided: the parts at the right end of a
        strip (they set its length), the parts around the largest enclosed pocket of
        waste, the emptiest sheet of a fixed-size job, or a random neighbourhood.  A
        worse layout is accepted with probability exp(-delta / T); T falls to zero
        over the time budget and the best layout seen is restored at the end."""
        deadline = time.time() + seconds
        cur = lay.cost()
        best, best_state = cur, self._snapshot(lay)
        T0 = 0.01 * abs(cur) + 1e-9
        moves = wins = 0
        while time.time() < deadline:
            sheets = [s for s in lay.sheets if s.items]
            if not sheets:
                break
            victims = self._victims(lay, sheets, rng)
            saved = self._snapshot(lay)
            pulled = []
            for s in lay.sheets:
                if id(s) in victims:
                    drop = set(victims[id(s)])
                    pulled += [it[0] for k, it in enumerate(s.items) if k in drop]
                    for k in sorted(drop):
                        self.record({"op": "rm", "i": s.items[k][0], "s": s.uid})
                    s.rebuild([it for k, it in enumerate(s.items) if k not in drop], self.P.fill_holes)
            order = sorted(pulled, key=lambda i: -self.parts[i].poly.area * math.exp(rng.normal(0, 0.3)))
            ok = all(self.place(i, lay.sheets) for i in order)
            cost = lay.cost() if ok else math.inf
            moves += 1
            T = T0 * max(0.0, (deadline - time.time()) / seconds) ** 2
            if cost < cur - 1e-6 or (T > 0 and cost < math.inf and rng.random() < math.exp(-(cost - cur) / T)):
                cur = cost
                lay.sheets = [s for s in lay.sheets if s.items] or lay.sheets[:1]
                self.record({"op": "cost", "c": round(cost, 1), "stage": "refine"})
                self.commit_events()
                if cost < best - 1e-6:
                    best, best_state = cost, self._snapshot(lay)
                    wins += 1
            else:
                self.discard_events()
                self._restore(lay, saved)
        self._restore(lay, best_state)
        self.record({"op": "final", "c": round(best, 1)})
        self.commit_events(force=True)
        return moves, wins

    @staticmethod
    def _snapshot(lay):
        return (list(lay.sheets), [(s, s.snapshot()) for s in lay.sheets])

    @staticmethod
    def _restore(lay, state):
        lay.sheets = list(state[0])
        for s, st in state[1]:
            s.restore(st)

    def _victims(self, lay, sheets, rng):
        """-> {id(sheet): [item indices to pull]}"""
        P = self.P
        k = int(rng.integers(2, 9))
        u = rng.random()
        weakest = min(sheets, key=lambda s: s.area)
        if P.width is not None and len(sheets) > 1 and len(weakest.items) <= 60 and u < 0.4:
            out = {id(weakest): list(range(len(weakest.items)))}
            extra = sheets[int(rng.integers(len(sheets)))]
            if extra is not weakest and len(extra.items) > 2:
                out[id(extra)] = _window(extra, rng, int(rng.integers(1, 6)))
            return out
        if P.width is None and u < 0.4:                    # the strip's right end
            s = max(sheets, key=lambda s: s.used)
            right = np.array([x + o.w for _, o, x, y in s.items])
            front = np.nonzero(right >= s.used - 0.15 * s.used)[0]
            pick = int(front[rng.integers(len(front))])
            _, o, x, y = s.items[pick]
            return {id(s): _near(s, (x + o.w / 2, y + o.h / 2), k)}
        if u < 0.7:                                        # around the largest pocket of waste
            s = sheets[int(rng.integers(len(sheets)))]
            pockets = [g for g in shapely.get_parts(s.free) if g.geom_type == "Polygon"]
            if P.width is None:
                pockets = [g for g in pockets if g.bounds[2] < s.W - 1e-6]
            if pockets:
                g = max(pockets, key=lambda g: g.area)
                c = g.centroid
                return {id(s): _near(s, (c.x, c.y), k)}
        s = sheets[int(rng.integers(len(sheets)))]
        return {id(s): _window(s, rng, k)}


def _near(sheet, center, k):
    """Indices of the k parts closest to a point."""
    c = np.array([[x + o.w / 2, y + o.h / 2] for _, o, x, y in sheet.items])
    d = np.hypot(*(c - center).T)
    return np.argsort(d)[:k].tolist()


def _window(sheet, rng, k):
    """Indices of k parts around a random part of the sheet."""
    c = np.array([[x + o.w / 2, y + o.h / 2] for _, o, x, y in sheet.items])
    d = np.hypot(*(c - c[int(rng.integers(len(c)))]).T)
    return np.argsort(d)[:k].tolist()


@dataclass
class Layout:
    parts: list
    sheets: list
    failed: list
    params: Params

    @property
    def shared(self):
        return sum(s.shared_length() for s in self.sheets)

    @property
    def used_length(self):
        return max(s.used for s in self.sheets)

    def cost(self):
        """Sheet area consumed minus the value of shared cuts (mm2).  With fixed sheets
        the emptiest sheet counts by the area of its parts, so emptying it pays off."""
        H = self.sheets[0].H
        live = [s for s in self.sheets if s.items]
        if self.params.width is None:
            # the small second term rewards shifting material left even when the
            # right end does not move yet, which gives the re-place moves a gradient
            area = self.used_length * H + 0.02 * sum(s.moment() for s in live) / max(1.0, self.used_length)
        else:
            area = (len(live) - 1) * self.sheets[0].W * H + min((s.area for s in live), default=0.0)
        return area - self.params.w_share * self.shared + 1e12 * len(self.failed)


def make_order(parts, how, rng=None):
    idx = list(range(len(parts)))
    b = [p.poly.bounds for p in parts]
    dim = [max(x[2] - x[0], x[3] - x[1]) for x in b]
    bba = [(x[2] - x[0]) * (x[3] - x[1]) for x in b]
    if how == "area":
        key = [-p.poly.area for p in parts]
    elif how == "bbox":
        key = [-a for a in bba]
    elif how == "dim":
        key = [-d for d in dim]
    elif how == "perimeter":
        key = [-p.poly.length for p in parts]
    else:
        raise ValueError(how)
    if rng is not None:
        key = [k * math.exp(rng.normal(0, 0.25)) for k in key]
    return sorted(idx, key=lambda i: key[i])


def shared_segments(placed_segs):
    """Pieces of boundary that belong to two parts at once (for the preview and the report)."""
    S = np.vstack(placed_segs)
    owner = np.concatenate([np.full(len(s), i) for i, s in enumerate(placed_segs)])
    lo = np.minimum(S[:, :2], S[:, 2:])
    hi = np.maximum(S[:, :2], S[:, 2:])
    tree = STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
    a, b = tree.query(shapely.box(lo[:, 0] - DTOL, lo[:, 1] - DTOL, hi[:, 0] + DTOL, hi[:, 1] + DTOL), predicate="intersects")
    m = owner[a] < owner[b]
    a, b = a[m], b[m]
    if len(a) == 0:
        return np.zeros((0, 4))
    p0 = S[a, :2]
    d = S[a, 2:] - p0
    ln = np.hypot(d[:, 0], d[:, 1])
    ok = ln > 1e-9
    a, b, p0, d, ln = a[ok], b[ok], p0[ok], d[ok], ln[ok]
    u = d / ln[:, None]
    r0 = S[b, :2] - p0
    r1 = S[b, 2:] - p0
    c0 = u[:, 0] * r0[:, 1] - u[:, 1] * r0[:, 0]
    c1 = u[:, 0] * r1[:, 1] - u[:, 1] * r1[:, 0]
    t0 = (r0 * u).sum(1)
    t1 = (r1 * u).sum(1)
    s = np.maximum(np.minimum(t0, t1), 0.0)
    e = np.minimum(np.maximum(t0, t1), ln)
    m = (np.abs(c0) < DTOL) & (np.abs(c1) < DTOL) & (e - s > 1e-6)
    return np.hstack([p0[m] + s[m, None] * u[m], p0[m] + e[m, None] * u[m]])
