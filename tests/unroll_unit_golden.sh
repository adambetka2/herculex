#!/bin/sh
set -eu
./run.sh unroll fixture scan build
python3 - <<'PY'
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def surface(scale):
    z, y, x = (np.indices((72 * scale, 96 * scale, 104 * scale), dtype=np.float32) + 0.5) / scale - 0.5
    radius = np.hypot(x - 51.5, y - 47.5)
    sheets = [np.abs(radius - r - 1.8 * np.sin(z / 11)) < 1.5 for r in (12, 23, 35)]
    return np.logical_or.reduce(sheets).astype(np.uint8) * 255


def trace(run, scale, name, *flags):
    folder = run / name
    folder.mkdir()
    np.save(folder / "surface.npy", surface(scale))
    centre = [scale * (c + 0.5) - 0.5 for c in (51.5, 47.5)]
    (folder / "axis.json").write_text(str([[0, *centre], [72 * scale, *centre]]))
    subprocess.run(
        ["runtime/bin/unroll-trace", "--surface", folder / "surface.npy", "--axis", folder / "axis.json",
         "--box", f"0:{72 * scale},0:{96 * scale},0:{104 * scale}", "--curl", "1", "--no-cuda",
         "--save-graph", folder / "graph", "--out", folder / "pieces", *flags],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    graph = (folder / "graph/surfels.bin").read_bytes()
    surfels, pieces = struct.unpack("=qq", graph[:16])
    return graph, surfels, pieces


with tempfile.TemporaryDirectory() as d:
    run = Path(d)
    plain = trace(run, 1, "plain")
    same = trace(run, 1, "same", "--unit-um", "9.362")
    assert plain[0] == same[0], "a unit of one voxel changed the graph"
    fine = trace(run, 4, "fine", "--voxel", "2.3405", "--unit-um", "9.362")
    assert fine[2] == plain[2], (fine[1:], plain[1:])
    assert abs(fine[1] - plain[1]) < 0.1 * plain[1], (fine[1:], plain[1:])
PY
