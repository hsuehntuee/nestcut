"""Animated GIF of a nesting run, built from the event streams written with --record.

    nestcut parts.dxf --height 300 -o out/job --record out/rec
    python -m nestcut.animate out/job.json out/job.gif

The animation shows the winning run: parts dropping in during construction, a sample of
the rip-up-and-re-place moves, then the final layout with the shared cuts in red.
Needs Pillow (pip install nestcut[demo]).
"""
from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np

from .engine import shared_segments

BG, SHEET, INK, CUT = (255, 255, 255), (246, 247, 249), (34, 36, 40), (217, 45, 32)


def load_events(report_path, rec_dir=None):
    rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rec = Path(rec_dir) if rec_dir else Path(report_path).parent / (Path(report_path).stem + "_rec")
    events = []
    for name in rep["replay"]:
        with open(rec / f"{name}.jsonl", encoding="utf-8") as fh:
            events.extend(json.loads(line) for line in fh if line.strip())
    return rep, events


def color(i):
    r, g, b = colorsys.hls_to_rgb((i * 0.618034) % 1.0, 0.74, 0.55)
    return int(r * 255), int(g * 255), int(b * 255)


class Frames:
    def __init__(self, sheet_w, sheet_h, view_w=None, width=760, pad=14):
        self.W, self.H = sheet_w, sheet_h
        self.s = (width - 2 * pad) / max(sheet_w, view_w or 0)
        self.pad = pad
        self.size = (width, int(round(sheet_h * self.s + 2 * pad + 26)))

    def xy(self, pts, dx, dy, k):
        p = np.asarray(pts, float)
        return [((self.pad + (x + dx) * self.s) * k, (self.pad + 26 + (self.H - (y + dy)) * self.s) * k) for x, y in p]

    def render(self, shapes, parts, caption, fresh=(), shared=None, k=2):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (self.size[0] * k, self.size[1] * k), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([self.pad * k, (self.pad + 26) * k, (self.pad + self.W * self.s) * k, (self.pad + 26 + self.H * self.s) * k], fill=SHEET)
        order = sorted(parts.items(), key=lambda kv: -shapes[kv[1][0]]["area"])          # big parts first: islands land on top
        for i, (key, x, y) in order:
            rings = shapes[key]["rings"]
            d.polygon(self.xy(rings[0], x, y, k), fill=color(i), outline=INK, width=k)
            for hole in rings[1:]:
                d.polygon(self.xy(hole, x, y, k), fill=SHEET, outline=INK, width=k)
        for i in fresh:
            if i in parts:
                key, x, y = parts[i]
                d.polygon(self.xy(shapes[key]["rings"][0], x, y, k), outline=(36, 87, 214), width=3 * k)
        if shared is not None:
            for x1, y1, x2, y2 in shared:
                d.line(self.xy([(x1, y1), (x2, y2)], 0, 0, k), fill=CUT, width=3 * k)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 15 * k)
        except OSError:
            try:
                font = ImageFont.truetype("arial.ttf", 15 * k)
            except OSError:
                font = ImageFont.load_default()
        d.text((self.pad * k, 6 * k), caption, fill=INK, font=font)
        return img.resize(self.size, Image.LANCZOS)


def build(report_path, out_path, rec_dir=None, width=760, frames_build=70, frames_refine=30, fps=14, hold=2.5):
    rep, events = load_events(report_path, rec_dir)
    sheet_h = rep["sheet_mm"][1] - 2 * rep.get("margin", 0)
    first_sheet = next(e["s"] for e in events if e["op"] == "add")
    shapes, parts = {}, {}
    for e in events:
        if e["op"] == "shape":
            ring = np.asarray(e["rings"][0])
            e["area"] = 0.5 * abs(np.dot(ring[:, 0], np.roll(ring[:, 1], 1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], 1)))
            shapes[e["k"]] = e
    m = rep.get("margin", 0)
    sheet_w = (rep["sheet_mm"][0] or rep["sheets"][0]["used_length_mm"]) - 2 * m
    reach = max((e["x"] + shapes[e["k"]]["w"] for e in events if e["op"] == "add" and e["s"] == first_sheet), default=sheet_w)
    fr = Frames(sheet_w, sheet_h, reach, width)          # an open strip may reach further while it is searched

    # split the stream into construction and refinement, pick the frames to draw
    built_at = next((n for n, e in enumerate(events) if e["op"] == "cost"), len(events))
    moves = [n for n, e in enumerate(events) if e["op"] in ("add", "rm")]
    build_ev = [n for n in moves if n < built_at]
    refine_ev = [n for n in moves if n > built_at]
    marks = set(build_ev[:: max(1, len(build_ev) // frames_build)])
    if refine_ev:
        marks |= set(refine_ev[:: max(1, len(refine_ev) // frames_refine)])
    n_parts = rep["parts"]
    images, fresh = [], []
    placed = 0
    for n, e in enumerate(events):
        op = e["op"]
        if op == "clear":
            parts.clear()
        elif op == "add" and e["s"] == first_sheet:
            parts[e["i"]] = (e["k"], e["x"], e["y"])
            fresh.append(e["i"])
        elif op == "rm":
            parts.pop(e["i"], None)
        placed = len(parts)
        if n in marks:
            stage = "placing" if n < built_at else "rip-up and re-place"
            images.append(fr.render(shapes, parts, f"{stage}   {placed} / {n_parts} parts", fresh))
            fresh = []
    # final frame: the shared cuts in red, held for a while
    segs = []
    for key, x, y in parts.values():
        rings = shapes[key]["rings"]
        s = []
        for ring in rings:
            r = np.asarray(ring, float) + (x, y)
            s.append(np.hstack([r, np.roll(r, -1, axis=0)]))
        segs.append(np.vstack(s))
    shared = shared_segments(segs) if len(segs) > 1 else np.zeros((0, 4))
    sh = rep["sheets"][0]
    caption = f"{sh['parts']} parts   cut {sh['cut_mm_separate'] / 1000:.2f} m -> {sh['cut_mm_nested'] / 1000:.2f} m (-{sh['cut_saved_pct']:.1f}%)   fill {100 * sh['fill_ratio']:.1f}%"
    final = fr.render(shapes, parts, caption, shared=shared)
    images += [final] * max(1, int(hold * fps))
    pal = [im.convert("P", palette=1, colors=96) for im in images]   # 1 = Image.ADAPTIVE
    pal[0].save(out_path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    final.save(Path(out_path).with_suffix(".png"))
    return len(images)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Animated GIF of a recorded nesting run.")
    ap.add_argument("report", help="the <out>.json written by nestcut")
    ap.add_argument("gif", help="output .gif (a .png of the final frame is written next to it)")
    ap.add_argument("--rec", help="event directory given to --record (default: <out>_rec next to the report)")
    ap.add_argument("--width", type=int, default=760)
    ap.add_argument("--fps", type=int, default=14)
    a = ap.parse_args(argv)
    n = build(a.report, a.gif, a.rec, a.width, fps=a.fps)
    print(f"{a.gif}: {n} frames")


if __name__ == "__main__":
    main()
