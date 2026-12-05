import ezdxf
import pytest


def write_dxf(path, outlines=(), circles=()):
    """outlines: closed point lists; circles: (cx, cy, r)."""
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    for pts in outlines:
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "CUT"})
    for cx, cy, r in circles:
        msp.add_circle((cx, cy), r, dxfattribs={"layer": "CUT"})
    doc.saveas(path)
    return str(path)


def rect(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


@pytest.fixture
def make_dxf(tmp_path):
    def make(name, outlines=(), circles=()):
        return write_dxf(tmp_path / name, outlines, circles)
    return make
