"""Rebuild the demo drawings, nest them and render the README images.

    python tools/make_demos.py            # examples/*.dxf, docs/img/*.gif|png, docs/img/demos.json
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from nestcut import demo
from nestcut.animate import build
from nestcut.cli import build_parser, nest_files

ROOT = Path(__file__).resolve().parents[1]


def main(names=None):
    examples, img = ROOT / "examples", ROOT / "docs" / "img"
    img.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in names or demo.DEMOS:
        dxf = demo.write_demo(name, examples / f"{name}.dxf")
        height = demo.DEMOS[name][1]
        with tempfile.TemporaryDirectory() as tmp:
            out, rec = Path(tmp) / name, Path(tmp) / "rec"
            args = build_parser().parse_args([str(dxf), "--height", str(height), "--time", "10", "-o", str(out), "--record", str(rec)])
            rep = nest_files([str(dxf)], args)
            build(f"{out}.json", img / f"{name}.gif", rec)
            shutil.copy(f"{out}.dxf", examples / f"{name}_nested.dxf")
        s = rep["sheets"][0]
        summary[name] = {"parts": s["parts"], "sheet": f"{s['used_length_mm']:.0f} x {height}", "fill": s["fill_ratio"],
                         "cut_before_m": round(s["cut_mm_separate"] / 1000, 2), "cut_after_m": round(s["cut_mm_nested"] / 1000, 2),
                         "saved_pct": s["cut_saved_pct"], "verify": s["verify"]["ok"], "seconds": rep["seconds"]}
    (img / "demos.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
