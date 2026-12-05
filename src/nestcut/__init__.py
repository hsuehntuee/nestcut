"""nestcut: common-line nesting of laser-cut DXF parts.

Neighbouring parts are packed so that they share cut lines, and every shared line is
written once, so the laser cuts it a single time.
"""
import os

# One BLAS thread per process: the search already runs one process per core, and on
# Windows every extra BLAS thread pool reserves page-file space. Must run before numpy loads.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from .cli import nest_files  # noqa: E402
from .dxfio import load_prims, write_dxf  # noqa: E402
from .engine import Params  # noqa: E402
from .parts import Part, extract_parts  # noqa: E402
from .search import search  # noqa: E402
from .verify import verify_sheet  # noqa: E402

__version__ = "0.1.0"
__all__ = ["Params", "Part", "extract_parts", "load_prims", "nest_files", "search", "verify_sheet", "write_dxf"]
