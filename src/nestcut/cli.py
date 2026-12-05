"""Command line interface."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
from shapely.geometry.polygon import orient

from .cuts import overkill
from .dxfio import load_prims, write_dxf
from .engine import Params, poly_segments, shared_segments
from .geometry import affine, affine_poly, affine_prim, compose, prim_length
from .parts import Part, extract_parts, normalize_part
from .preview import draw_preview
from .search import search
from .verify import verify_sheet


# ==================================================================================================
# 7. Command line
# ==================================================================================================
def load_parts(files, args, log=print):
    parts, seen = [], {}
    for f in files:
        prims, info = load_prims(f, layers=args.layers.split(",") if args.layers else None)
        sig = hash(tuple(sorted((p[0],) + tuple(round(v, 4) for v in p[1:]) for p in prims)))
        if sig in seen and not args.keep_duplicates:
            log(f"  {os.path.basename(f)}: identical to {seen[sig]}, skipped (--keep-duplicates to cut both)")
            continue
        seen[sig] = os.path.basename(f)
        if args.scale != 1.0:
            s = args.scale
            prims = [(p[0], *(v * s for v in p[1:5])) if p[0] == "L" else (p[0], p[1] * s, p[2] * s, p[3] * s, *p[4:]) for p in prims]
        got, pinfo = extract_parts(prims, source=os.path.splitext(os.path.basename(f))[0], frame=args.frame,
                                   island_min=args.island_min, close_gap=args.close_gap, min_part=args.min_part)
        notes = ["layers " + ",".join(info["layers_used"])]
        if info["skipped_entities"]:
            notes.append(f"ignored {info['skipped_entities']}")
        for k, label in (("frame_dropped", "sheet frame removed"), ("gaps_closed", "open outlines closed"),
                         ("orphans", "loose lines dropped"), ("dropped_small", "tiny faces dropped"),
                         ("slivers", "hair-thin slivers ignored"),
                         ("overlapping_outlines", "outlines overlap in the drawing, separated")):
            if pinfo.get(k):
                notes.append(label if isinstance(pinfo[k], bool) else f"{label}: {pinfo[k]}")
        if pinfo.get("small_faces"):
            notes.append(f"{len(pinfo['small_faces'])} faces under 6 mm kept as parts (see --min-part)")
        log(f"  {os.path.basename(f)}: {len(got)} parts  [{'; '.join(notes)}]")
        parts.extend(got)
    out = []
    for c in range(args.copies):
        for p in parts:
            q = Part(poly=p.poly, prims=list(p.prims), source=p.source, name=p.name if args.copies == 1 else f"{p.name}@{c + 1}")
            out.append(normalize_part(q))
    return out


def nest_files(files, args, log=print):
    t0 = time.time()
    log("reading")
    parts = load_parts(files, args, log)
    if not parts:
        raise SystemExit("no closed parts found")
    m = args.margin
    height = args.height
    if height is None:
        need = max(min(p.poly.bounds[2], p.poly.bounds[3]) for p in parts)
        height = math.ceil(max(need, math.sqrt(sum(p.area for p in parts) / 0.75))) + 2 * m
        log(f"  no --height given, using {height:.0f} mm")
    params = Params(height=height - 2 * m, width=(args.width - 2 * m) if args.width else None, rotations=args.rot,
                    flip=args.flip, fill_holes=not args.no_fill_holes, min_gap=args.min_gap, w_share=args.share_value,
                    seed=args.seed, rec_dir=args.record or "")
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    log(f"nesting {len(parts)} parts")
    best = search(parts, params, tries=args.tries, jobs=args.jobs, seconds=args.time, cluster=not args.no_cluster, log=log)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n_sheets = best["sheets"]
    report = {"files": [os.path.basename(f) for f in files], "parts": len(parts), "sheets": [], "replay": best.get("rec", []),
              "sheet_mm": [args.width, height], "margin": m,
              "unplaced": [todo_name for todo_name in best.get("failed_names", [])]}
    for si in range(n_sheets):
        placed, raw, segs, turns = [], [], [], []
        shift = affine(0.0, False, m, m)
        for s_, leaf, M in best["leaves"]:
            if s_ != si:
                continue
            M = compose(shift, M)
            poly = orient(affine_poly(leaf.poly, M), 1.0)
            pr = [affine_prim(p, M) for p in leaf.prims]
            flip = bool(np.linalg.det(M[:, :2]) < 0)
            turns.append((round(math.degrees(math.atan2(-M[1, 0], -M[0, 0]) if flip else math.atan2(M[1, 0], M[0, 0])) % 360, 4), flip))
            placed.append((leaf.name, poly, pr))
            raw.extend(pr)
            segs.append(poly_segments(poly))
        if not placed:
            continue
        merged = overkill(raw)
        used = max(p[1].bounds[2] for p in placed) + m
        sheet_wh = (args.width or used, height)
        suffix = "" if n_sheets == 1 else f"_{si + 1}"
        dxf_path = f"{args.out}{suffix}.dxf"
        write_dxf(dxf_path, merged, sheet=sheet_wh if args.draw_sheet else None)
        ver = verify_sheet(dxf_path, placed, sheet_wh, args.min_gap)
        shared = shared_segments(segs)
        before = sum(prim_length(p) for p in raw)
        after = sum(prim_length(p) for p in merged)
        area = sum(p[1].area for p in placed)
        info = {
            "dxf": dxf_path, "parts": len(placed), "sheet_mm": [round(sheet_wh[0], 2), round(sheet_wh[1], 2)],
            "used_length_mm": round(used, 2), "fill_ratio": round(area / (used * height), 4),
            "cut_mm_separate": round(before, 1), "cut_mm_nested": round(after, 1), "cut_saved_pct": round(100 * (1 - after / before), 2),
            "shared_mm": round(float(np.hypot(shared[:, 2] - shared[:, 0], shared[:, 3] - shared[:, 1]).sum()), 1),
            "entities": len(merged), "verify": ver,
            "placements": [{"part": n, "x": round(p.bounds[0], 3), "y": round(p.bounds[1], 3), "rot": r, "flip": bool(fl)}
                           for (n, p, _), (r, fl) in zip(placed, turns)],
        }
        report["sheets"].append(info)
        ok = "OK" if ver["ok"] else "FAILED"
        if not args.no_preview:
            draw_preview(f"{args.out}{suffix}.png", [p[1] for p in placed], merged, sheet_wh, shared_segs=shared,
                         title=f"{len(placed)} parts  used {used:.1f} x {height:.0f} mm  fill {info['fill_ratio']:.1%}  "
                               f"cut {after / 1000:.2f} m (-{info['cut_saved_pct']:.1f}%)  shared {info['shared_mm'] / 1000:.2f} m  verify {ok}")
        log(f"sheet {si + 1}: {len(placed)} parts, used {used:.1f} x {height:.0f} mm, fill {info['fill_ratio']:.1%}, "
            f"cut {before / 1000:.2f} m -> {after / 1000:.2f} m (-{info['cut_saved_pct']:.1f}%), shared {info['shared_mm']:.0f} mm, "
            f"verify {ok}" + (f", near-miss {ver['near_miss_mm']} mm" if ver["near_miss_mm"] else ""))
        if not ver["ok"]:
            bad = {k: v for k, v in ver.items() if k in ("overlaps", "off_sheet", "missing_cut", "foreign_cut", "stray_cut_mm")}
            log("  !! " + json.dumps(bad, ensure_ascii=False)[:600])
    if report["unplaced"]:
        log(f"!! not placed (do not fit the sheet): {report['unplaced']}")
    report["seconds"] = round(time.time() - t0, 1)
    with open(f"{args.out}.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    log(f"done in {report['seconds']} s -> {args.out}.dxf / .png / .json")
    return report


def build_parser():
    ap = argparse.ArgumentParser(description="Common-line nesting of laser-cut DXF parts (units: mm).")
    ap.add_argument("files", nargs="+", help="DXF files (wildcards allowed)")
    ap.add_argument("-o", "--out", default="nested", help="output path without extension")
    ap.add_argument("--height", type=float, help="sheet height; the layout grows along x")
    ap.add_argument("--width", type=float, help="sheet width; omit for an open strip, give it to fill several sheets")
    ap.add_argument("--margin", type=float, default=0.0, help="keep this far from the sheet edge")
    ap.add_argument("--copies", type=int, default=1, help="how many of every part")
    ap.add_argument("--tries", type=int, default=24, help="number of greedy runs (more = better, slower)")
    ap.add_argument("--time", type=float, default=20.0, help="seconds of rip-up-and-re-place improvement per run (0 = off)")
    ap.add_argument("--jobs", type=int, help="parallel processes (default: all cores but one)")
    ap.add_argument("--rot", choices=["auto", "ortho", "none"], default="auto", help="allowed rotations")
    ap.add_argument("--flip", action="store_true", help="parts may be mirrored")
    ap.add_argument("--no-cluster", action="store_true", help="skip docking repeated shapes into blocks")
    ap.add_argument("--no-fill-holes", action="store_true", help="never place parts inside holes of other parts")
    ap.add_argument("--min-gap", type=float, default=0.3, help="cuts must coincide or stay this far apart (0 = allow any)")
    ap.add_argument("--share-value", type=float, default=6.0, help="mm2 of sheet that 1 mm of shared cut is worth")
    ap.add_argument("--layers", help="comma separated layers to cut (default: automatic)")
    ap.add_argument("--frame", choices=["auto", "yes", "no"], default="auto", help="outer rectangle is the sheet outline, not a part")
    ap.add_argument("--min-part", type=float, default=0.0, help="drop faces narrower than this (scrap between tabs)")
    ap.add_argument("--island-min", type=float, default=8.0, help="shapes inside holes smaller than this stay with their part")
    ap.add_argument("--close-gap", type=float, default=1.0, help="treat outlines with gaps up to this as closed")
    ap.add_argument("--scale", type=float, default=1.0, help="scale the input (e.g. 25.4 for inch drawings)")
    ap.add_argument("--keep-duplicates", action="store_true", help="also nest files whose geometry repeats an earlier file")
    ap.add_argument("--record", help="directory for placement event streams (used by the web UI)")
    ap.add_argument("--draw-sheet", action="store_true", help="add the sheet outline on layer SHEET")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    return ap


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    files = []
    for f in args.files:
        files.extend(sorted(glob.glob(f)) if any(c in f for c in "*?[") else [f])
    nest_files(files, args)


if __name__ == "__main__":
    main()
