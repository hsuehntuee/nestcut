import json

from conftest import rect

from nestcut.cli import build_parser, nest_files
from nestcut.dxfio import load_prims
from nestcut.parts import extract_parts

FAST = ["--tries", "2", "--jobs", "1", "--time", "0", "--no-preview"]


def run(files, out, *extra):
    args = build_parser().parse_args([*files, "-o", str(out), *FAST, *extra])
    return nest_files(files, args, log=lambda m: None)


def test_extract_parts_splits_hand_nested_drawing(make_dxf):
    # two rectangles drawn sharing one edge are two parts, not one
    path = make_dxf("pair.dxf", [rect(0, 0, 40, 20), rect(40, 0, 40, 20)])
    prims, _ = load_prims(path)
    parts, info = extract_parts(prims)
    assert len(parts) == 2
    assert sorted(round(p.area) for p in parts) == [800, 800]


def test_part_inside_a_hole_is_its_own_part(make_dxf):
    path = make_dxf("ring.dxf", circles=[(50, 50, 40), (50, 50, 25), (50, 50, 15)])
    parts, _ = extract_parts(load_prims(path)[0])
    assert len(parts) == 2                     # the ring and the disc; the gap between them is waste


def test_rectangles_share_cuts_and_verify(make_dxf, tmp_path):
    outlines = [rect(i * 60, 0, 50, 30) for i in range(6)]
    path = make_dxf("rects.dxf", outlines)
    rep = run([path], tmp_path / "out", "--height", "60")
    sheet = rep["sheets"][0]
    assert sheet["parts"] == 6
    assert sheet["verify"]["ok"]
    assert sheet["shared_mm"] > 100
    assert sheet["cut_mm_nested"] < sheet["cut_mm_separate"]
    saved = json.loads((tmp_path / "out.json").read_text())
    assert saved["sheets"][0]["verify"]["ok"]


def test_fixed_sheets_open_new_sheet_when_full(make_dxf, tmp_path):
    path = make_dxf("big.dxf", [rect(i * 120, 0, 100, 100) for i in range(3)])
    rep = run([path], tmp_path / "out", "--height", "100", "--width", "200")
    assert len(rep["sheets"]) == 2
    assert all(s["verify"]["ok"] for s in rep["sheets"])
    assert not rep["unplaced"]


def test_part_too_big_is_reported(make_dxf, tmp_path):
    path = make_dxf("huge.dxf", [rect(0, 0, 50, 300), rect(100, 0, 20, 20)])
    rep = run([path], tmp_path / "out", "--height", "100", "--width", "100")
    assert rep["unplaced"] == ["huge#0"]
    assert rep["sheets"][0]["parts"] == 1


def test_disc_goes_into_ring_hole(make_dxf, tmp_path):
    path = make_dxf("ring.dxf", circles=[(50, 50, 40), (50, 50, 25), (200, 50, 20)])
    rep = run([path], tmp_path / "out", "--height", "82", "--min-gap", "0")
    sheet = rep["sheets"][0]
    assert sheet["verify"]["ok"]
    assert sheet["used_length_mm"] < 85            # the disc sits inside the ring
