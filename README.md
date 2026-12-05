<h1 align="center">nestcut</h1>

<p align="center">Common-line nesting for laser cutting: parts are packed so that neighbours share cut lines, and every shared line is cut once.</p>

<p align="center">
  <a href="https://github.com/hsuehntuee/nestcut/actions/workflows/ci.yml"><img src="https://github.com/hsuehntuee/nestcut/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

<p align="center"><img src="docs/img/jigsaw.gif" width="620" alt="20 scattered jigsaw pieces nested back together"></p>

Most nesting tools only pack parts close together, and each part is still cut along its whole outline. nestcut places parts edge to edge on purpose, merges the duplicated lines and writes a DXF in which a shared edge appears once. Less cutting means less machine time and less heat at the edges. The output is read back and checked before it is reported as done.

## Results

Every demo starts from parts scattered over a drawing with gaps between them. The red lines in the images are cut once for two parts.

| Demo | Parts | Sheet (mm) | Cut length | Saved | Fill | Check |
|---|---:|---|---|---:|---:|---|
| [Jigsaw pieces](docs/img/jigsaw.gif) | 20 | 206 x 180 | 3.62 m → 2.24 m | 38.1% | 86.3% | passed |
| [Tetrominoes](docs/img/tetromino.gif) | 42 | 360 x 200 | 8.16 m → 4.76 m | 41.7% | 93.3% | passed |
| [Finger-joint panels](docs/img/box_panels.gif) | 12 | 790 x 300 | 8.31 m → 6.59 m | 20.7% | 87.4% | passed |
| [Gears, rings, brackets](docs/img/mixed.gif) | 24 | 243 x 320 | 6.54 m → 5.57 m | 14.8% | 72.5% | passed |

<p align="center">
  <img src="docs/img/tetromino.png" width="49%" alt="tetrominoes">
  <img src="docs/img/mixed.png" width="49%" alt="gears, rings and brackets">
</p>

## Install

```bash
pip install "nestcut[web] @ git+https://github.com/hsuehntuee/nestcut"
```

Python 3.10 or newer. Dependencies: ezdxf, shapely 2, numpy, scipy, matplotlib (Flask for the web UI).

## Use

Command line (units are millimetres):

```bash
nestcut parts/*.dxf --height 600 -o out/job                  # open strip 600 mm high, as short as possible
nestcut a.dxf b.dxf --width 800 --height 600 -o out/sheets   # fixed 800 x 600 sheets, as few as possible
nestcut part.dxf --copies 12 --height 300 --time 5           # 12 of each, 5 s of refinement per run
```

Each run writes `out/job.dxf` (layer `CUT`), a `.png` preview and a `.json` report with the placements, cut lengths and the verification result. `nestcut --help` lists every option.

Web UI, which runs on your machine only:

```bash
nestcut-web          # opens http://127.0.0.1:8765
```

Drop DXF files or pick a demo, choose the search effort, and watch the search live, replay the winner, or turn the animation off and see the result directly.

<p align="center"><img src="docs/img/webui.png" width="820" alt="web UI"></p>

Python:

```python
from nestcut.cli import build_parser, nest_files

args = build_parser().parse_args(["parts.dxf", "--height", "600", "-o", "out/job"])
report = nest_files(args.files, args)
print(report["sheets"][0]["cut_saved_pct"], report["sheets"][0]["verify"]["ok"])
```

Record a run and turn it into a GIF:

```bash
nestcut parts.dxf --height 300 -o out/job --record out/job_rec
python -m nestcut.animate out/job.json out/job.gif
```

## How it works

<p align="center"><img src="docs/img/architecture.png" width="820" alt="pipeline"></p>

1. **Part extraction.** Lines and arcs are snapped to a 1 µm grid, noded and polygonized. Faces are classified as material, hole or sheet frame, so a drawing that was already nested by hand is split back into parts.
2. **Clustering.** Shapes that occur several times are docked pairwise when the pair fills its bounding box better, then pairs are paired again. This finds tilings of complementary parts.
3. **Construction.** Parts are placed one by one at positions where a corner of the part meets a corner of the free area with an edge running along it: exactly the positions that share a cut. Curved parts also slide in until first contact, and parts can be centred in enclosed pockets such as the hole of a ring.
4. **Rip-up and re-place.** Groups of neighbouring parts are pulled out and placed again under simulated annealing. The best layouts get a second round with new seeds.
5. **Search.** Steps 3 and 4 run many times in parallel, one process per CPU core, with different orders and weights. The cheapest layout wins: sheet area minus the value of shared cuts.
6. **Verification.** The written DXF is read back. No two parts overlap, every part is on the sheet, every cut of every part is present, no foreign cut crosses a part, and the file holds nothing extra.

Two parts whose interiors do not overlap keep the size they would have if cut alone, whether their outlines coincide or not: the laser removes half a kerf on each side of the line either way. `--min-gap` rejects cuts that run parallel and very close without coinciding, which would be burned twice.

## Development

```bash
pip install -e ".[dev]"
pytest
python tools/make_demos.py     # regenerate examples/ and docs/img/
```

## License

MIT
