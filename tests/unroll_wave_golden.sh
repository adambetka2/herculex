#!/bin/sh
set -eu
./run.sh unroll fixture scan build
python3 - <<'PY'
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SHAPE = (72, 128, 128)
SPACING = 12
BOX = ",".join(f"0:{n}" for n in SHAPE)


def radius(step):
    z, y, x = (np.arange(0, n, step) + (step - 1) / 2 for n in SHAPE)
    return np.hypot(*np.meshgrid(y - 63.5, x - 63.5, indexing="ij"))[None].repeat(len(z), 0)


def trace(run, name, *flags):
    out = run / name
    result = subprocess.run(
        [
            "runtime/bin/unroll-trace", "--surface", run / "surface.npy", "--axis", run / "axis.json",
            "--box", BOX, "--min-nodes", "4", "--tile-yx", "64", "--tile-z", "32", "--draw-jobs", "1",
            "--skip-emit", "--save-graph", out, "--out", out, *flags,
        ],
        capture_output=True,
        text=True,
    )
    return result, out / "surfels.bin"


def laps_across_gap(graph):
    raw = graph.read_bytes()
    count = int.from_bytes(raw[:8], "little")
    dtype = np.dtype([("point", "<f4", 3), ("rest", "<f4", 8), ("ints", "<i4", 4)])
    nodes = np.frombuffer(raw, dtype, count, 16)
    x, y = nodes["point"][:, 0] - 63.5, nodes["point"][:, 1] - 63.5
    r, side = np.hypot(x, y), np.abs(np.arctan2(y, x)) < 0.6
    turns = [np.median(nodes["ints"][side & (np.abs(r - lap) < 2), 3]) for lap in (26, 50)]
    return turns[1] - turns[0]


with tempfile.TemporaryDirectory() as folder:
    run = Path(folder)
    surface = np.max([np.exp(-0.5 * ((radius(1) - lap) / 1.3) ** 2) for lap in (14, 26, 50)], axis=0)
    np.save(run / "surface.npy", np.rint(surface * 250).astype(np.uint8))
    (run / "axis.json").write_text("[[0,63.5,63.5],[72,63.5,63.5]]")
    laps = (radius(2) - 14) / SPACING
    (run / "waves").mkdir()
    np.save(run / "waves/unit_z00000_00072.npy", np.rint(254 * (laps - np.rint(laps))).astype(np.int8))
    np.save(run / "wrong.npy", np.zeros(SHAPE, np.int8))

    plain, a = trace(run, "plain")
    waved, b = trace(run, "wave", "--wave", run / "waves/unit_z00000_00072.npy")
    folder_lane, c = trace(run, "folder", "--wave", run / "waves")
    assert not plain.returncode and not waved.returncode and not folder_lane.returncode
    assert laps_across_gap(a) == 1
    assert laps_across_gap(b) == 2
    assert b.read_bytes() == c.read_bytes()
    wrong, _ = trace(run, "wrong", "--wave", run / "wrong.npy")
    assert wrong.returncode and "expected int8 36x64x64 wave" in wrong.stderr
PY
