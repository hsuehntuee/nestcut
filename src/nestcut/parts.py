"""Splitting a drawing into parts: noding, polygonizing, classifying faces."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from .geometry import GRID, TAU, _key, move_prim, prim_points, snap


# --------------------------------------------------------------------------- parts
@dataclass
class Part:
    poly: Polygon                      # material, exterior CCW, holes CW, local coords
    prims: list                        # cut primitives (L/A/C) incl. holes, inner features, marks
    source: str = ""
    name: str = ""
    smooth: set = field(default_factory=set)   # grid keys of vertices lying inside a curve
    members: list = None               # for a cluster: [(Part, 2x3 matrix into cluster coordinates)]

    @property
    def area(self):
        return self.poly.area


def _ring_prims(coords, seg_src, prims, smooth, virtual=()):
    """Rebuild true arcs / circles for a ring; plain lines elsewhere."""
    out = []
    n = len(coords) - 1
    tags = []
    for i in range(n):
        tags.append(seg_src.get(_key(coords[i], coords[i + 1])))
    i = 0
    while i < n:
        tag = tags[i]
        if tag is None:
            if _key(coords[i], coords[i + 1]) not in virtual:      # closing segments are never cut
                out.append(("L", *coords[i], *coords[i + 1]))
            i += 1
            continue
        pid, k, cnt = tag
        j = i
        step = 0
        wrap = prims[pid][0] == "C"
        while j + 1 < n and j - i + 1 < cnt and tags[j + 1] is not None and tags[j + 1][0] == pid:
            d = tags[j + 1][1] - tags[j][1]
            if wrap:
                d = (d + 1) % cnt - 1 if cnt > 2 else d
            if d not in (1, -1) or (step and d != step):
                break
            step = d
            j += 1
        for m in range(i + 1, j + 1):
            smooth.add(_key(coords[m], coords[m])[0])
        p = prims[pid]
        ks = [tags[m][1] for m in range(i, j + 1)]
        if j - i + 1 == cnt and p[0] == "C":
            out.append(p)
        else:
            sweep = TAU if p[0] == "C" else ((p[5] - p[4]) % TAU or TAU)
            base = 0.0 if p[0] == "C" else p[4]
            if step >= 0:
                k0, k1 = ks[0], ks[0] + len(ks)
            else:
                k0, k1 = ks[-1], ks[-1] + len(ks)
            out.append(("A", p[1], p[2], p[3], (base + sweep * k0 / cnt) % TAU, (base + sweep * k1 / cnt) % TAU))
        i = j + 1
    # a circle whose ring starts mid-run comes out as two arcs of one primitive: merge
    if len(out) >= 2 and out[0][0] == "A" and out[-1][0] == "A" and out[0][1:4] == out[-1][1:4] \
            and abs((out[-1][5] - out[0][4]) % TAU) < 1e-9:
        first = out.pop(0)
        last = out.pop()
        if abs((first[5] - last[4]) % TAU) < 1e-9:
            out.append(("C", last[1], last[2], last[3]))
        else:
            out.append(("A", last[1], last[2], last[3], last[4], first[5]))
        smooth.add(_key(coords[0], coords[0])[0])
    return out


def _is_rect(poly):
    return abs(Polygon(poly.exterior).area - poly.envelope.area) < 1e-6 * max(1.0, poly.envelope.area)


def _close_gaps(noded, close_gap):
    """Virtual segments joining loose ends that are closer than close_gap."""
    segs = list(shapely.get_parts(noded))
    deg = {}
    for ln in segs:
        for c in (ln.coords[0], ln.coords[-1]):
            deg[c] = deg.get(c, 0) + 1
    ends = [c for c, d in deg.items() if d == 1]
    if len(ends) < 2:
        return []
    from scipy.spatial import cKDTree
    pts = np.array(ends)
    pairs = sorted(cKDTree(pts).query_pairs(close_gap), key=lambda ij: np.hypot(*(pts[ij[0]] - pts[ij[1]])))
    used, out = set(), []
    for i, j in pairs:
        if i in used or j in used:
            continue
        used.update((i, j))
        out.append(LineString([pts[i], pts[j]]))
    return out


def split_crossing_loops(prims):
    """Some drawings are a pile of closed outlines that overlap each other (they cannot
    be cut as drawn).  Noding such a drawing would shred the parts into fragments, so
    detect the case and return the primitives of every outline group separately."""
    lines, src = [], {}
    for pid, p in enumerate(prims):
        pts = snap(prim_points(p))
        for k in range(len(pts) - 1):
            if (pts[k] != pts[k + 1]).any():
                lines.append(LineString([pts[k], pts[k + 1]]))
                src.setdefault(_key(pts[k], pts[k + 1]), pid)
    if not lines:
        return None
    merged = shapely.get_parts(shapely.line_merge(shapely.MultiLineString(lines)))
    rings = [g for g in merged if g.is_ring]
    if not rings or sum(g.length for g in rings) < 0.9 * sum(g.length for g in merged):
        return None
    tree = STRtree(rings)
    a, b = tree.query(rings, predicate="crosses")
    if not (a < b).any():
        return None
    polys = [Polygon(r) for r in rings]
    ptree = STRtree(polys)
    inner, outer = ptree.query(polys, predicate="within")
    top = {}
    for i, o in zip(inner, outer):
        if i != o and (i not in top or polys[o].area > polys[top[i]].area):
            top[i] = o
    groups = {}
    for i, r in enumerate(rings):
        c = np.asarray(r.coords)
        ids = {src[_key(c[k], c[k + 1])] for k in range(len(c) - 1)}
        groups.setdefault(top.get(i, i), set()).update(ids)
    return [[prims[i] for i in sorted(ids)] for ids in groups.values()]


def extract_parts(prims, source="", frame="auto", island_min=8.0, close_gap=1.0, min_part=0.0, _split=True):
    """Split primitives into parts.

    frame: 'auto' | 'yes' | 'no' -- treat an enclosing rectangle as the sheet outline.
    island_min: closed shapes sitting inside a hole become parts of their own when
                their smaller bbox side is at least this big; smaller ones (letter
                islands, engraving) stay attached to the surrounding part.
    """
    groups = split_crossing_loops(prims) if _split else None
    if groups:
        parts, info = [], {"frame_dropped": False, "orphans": 0, "small_faces": [], "overlapping_outlines": len(groups)}
        for g in groups:
            got, gi = extract_parts(g, source, "no", island_min, close_gap, min_part, _split=False)
            parts.extend(got)
        for n, p in enumerate(parts):
            p.name = f"{source}#{n}"
        return parts, info
    info = {"frame_dropped": False, "orphans": 0, "small_faces": []}
    seg_src, lines = {}, []
    for pid, p in enumerate(prims):
        pts = snap(prim_points(p))
        n = len(pts) - 1
        for k in range(n):
            if (pts[k] != pts[k + 1]).any():
                lines.append(LineString([pts[k], pts[k + 1]]))
                if p[0] != "L":
                    seg_src[_key(pts[k], pts[k + 1])] = (pid, k, n)
    if not lines:
        return [], info
    noded = shapely.unary_union(shapely.MultiLineString(lines), grid_size=GRID)
    virtual = set()
    if close_gap > 0:
        extra = _close_gaps(noded, close_gap)
        if extra:
            info["gaps_closed"] = len(extra)
            virtual = {_key(e.coords[0], e.coords[1]) for e in extra}
            noded = shapely.unary_union(shapely.MultiLineString(list(shapely.get_parts(noded)) + extra), grid_size=GRID)
    faces_gc, cuts, dangles, _ = shapely.polygonize_full(list(shapely.get_parts(noded)))
    faces = [orient(f, 1.0) for f in shapely.get_parts(faces_gc)]
    loose = list(shapely.get_parts(cuts)) + list(shapely.get_parts(dangles))
    if not faces:
        return [], info

    # face whose exterior equals a hole ring of another face = filler of that hole
    ext_key = {}
    for i, f in enumerate(faces):
        ext_key[shapely.normalize(Polygon(f.exterior)).wkb] = i
    filler = {}                                    # (face, hole index) -> face
    for i, f in enumerate(faces):
        for h, ring in enumerate(f.interiors):
            j = ext_key.get(shapely.normalize(Polygon(ring)).wkb)
            if j is not None:
                filler[(i, h)] = j

    # parent hole of every face (smallest hole polygon containing it)
    holes = [(i, h, Polygon(r)) for i, f in enumerate(faces) for h, r in enumerate(f.interiors)]
    tree = STRtree([hp for _, _, hp in holes]) if holes else None
    parent = {}
    for j, f in enumerate(faces):
        if tree is None:
            break
        pt = f.representative_point()
        best = None
        for idx in tree.query(pt, predicate="within"):
            i, h, hp = holes[idx]
            if i != j and (best is None or hp.area < best[2].area):
                best = (i, h, hp)
        if best:
            parent[j] = best[0]

    roots = [j for j in range(len(faces)) if j not in parent]
    material = {}

    def visit(j, is_material):
        material[j] = is_material
        f = faces[j]
        for h in range(len(f.interiors)):
            kids = [k for k, p in parent.items() if p == j and faces[k].representative_point().within(Polygon(f.interiors[h]))]
            single = filler.get((j, h))
            for k in kids:
                if k in material:
                    continue
                if k == single:
                    visit(k, not is_material)       # lone filler flips parity
                else:
                    visit(k, True)                  # several faces sharing a hole: all parts

    # sheet frame: a lone rectangle wrapping everything else
    frame_face = None
    if frame != "no" and len(roots) == 1 and _is_rect(faces[roots[0]]) and len(faces[roots[0]].interiors) > 0:
        r = faces[roots[0]]
        hole_frac = 1 - r.area / r.envelope.area
        if frame == "yes" or hole_frac > 0.2:
            frame_face = roots[0]
    for j in roots:
        if j == frame_face:
            info["frame_dropped"] = True
            visit(j, False)
        else:
            visit(j, True)

    # decide which material faces are own parts and which stay glued to a host part
    def host_of(j):
        w = parent.get(j)                # the waste face around j
        return parent.get(w) if w is not None and not material.get(w, True) else None

    own = {}
    for j, m in material.items():
        if not m:
            continue
        h = host_of(j)
        b = faces[j].bounds
        small = min(b[2] - b[0], b[3] - b[1]) < island_min
        own[j] = not (h is not None and h != frame_face and material.get(h) and small)
    # a glued island drags along with the nearest ancestor that is its own part
    def owner(j):
        while not own.get(j, False):
            j = host_of(j)
            if j is None:
                return None
        return j

    parts = []
    index = {}
    for j in sorted(own, key=lambda j: -faces[j].area):
        if own[j]:
            index[j] = len(parts)
            parts.append({"face": j, "extra": [], "marks": []})
    for j, o in own.items():
        if not o:
            k = owner(j)
            if k is not None:
                parts[index[k]]["extra"].append(j)

    # open paths / scoring lines: attach to the part that contains them
    polys = [faces[p["face"]] for p in parts]
    ptree = STRtree(polys)
    for ln in loose:
        mid = ln.interpolate(0.5, normalized=True)
        hit = [i for i in ptree.query(mid, predicate="intersects")]
        if hit:
            parts[min(hit, key=lambda i: polys[i].area)]["marks"].append(ln)
        else:
            info["orphans"] += 1

    result = []
    for n, p in enumerate(parts):
        f = faces[p["face"]]
        smooth = set()
        pr = []
        for ring in [f.exterior, *f.interiors]:
            pr += _ring_prims(np.asarray(ring.coords), seg_src, prims, smooth, virtual)
        for j in p["extra"]:                        # glued islands: keep their outlines as features
            g = faces[j]
            for ring in [g.exterior, *g.interiors]:
                pr += _ring_prims(np.asarray(ring.coords), seg_src, prims, smooth, virtual)
        for ln in p["marks"]:
            c = np.asarray(ln.coords)
            pr += [("L", *c[i], *c[i + 1]) for i in range(len(c) - 1)]
        solid = f
        if p["extra"]:
            pts = [faces[j].representative_point() for j in p["extra"]]
            keep = [r for r in f.interiors if not any(q.within(Polygon(r)) for q in pts)]
            solid = Polygon(f.exterior, keep)
        b = f.bounds
        if 2 * f.area / f.length < 0.15:            # hair-thin face between two nearly coincident lines
            info["slivers"] = info.get("slivers", 0) + 1
            continue
        if min(b[2] - b[0], b[3] - b[1]) < min_part:
            info["dropped_small"] = info.get("dropped_small", 0) + 1
            continue
        part = Part(poly=solid, prims=_dedupe(pr), source=source, name=f"{source}#{n}", smooth=smooth)
        result.append(part)
        if min(b[2] - b[0], b[3] - b[1]) < 6.0:
            info["small_faces"].append(part.name)
    info["faces"] = len(faces)
    info["parts"] = len(result)
    return result, info


def _dedupe(prims):
    seen, out = set(), []
    for p in prims:
        if p[0] == "L":
            a, b = (round(p[1], 6), round(p[2], 6)), (round(p[3], 6), round(p[4], 6))
            k = ("L", min(a, b), max(a, b))
        else:
            k = (p[0],) + tuple(round(v, 6) for v in p[1:])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def normalize_part(part):
    """Move the part so that its bbox starts at the origin."""
    x0, y0 = part.poly.bounds[:2]
    x0, y0 = float(snap(x0)), float(snap(y0))
    part.poly = shapely.transform(part.poly, lambda c: snap(c - (x0, y0)))
    part.prims = [move_prim(p, 0.0, -x0, -y0) for p in part.prims]
    part.smooth = {(kx - int(round(x0 / GRID)), ky - int(round(y0 / GRID))) for kx, ky in part.smooth}
    return part
