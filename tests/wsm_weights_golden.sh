#!/bin/sh
set -eu
python3 -c "import torch" >/dev/null 2>&1 || exit 77

python3 - <<'PY'
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, "unroll")
from wsm_weights import extract_wsm_state


class Run:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    state = {"uv_query": torch.arange(6.0).reshape(2, 3), "winding.weight": torch.ones(4, dtype=torch.bfloat16)}
    plain = tmp / "plain.pt"
    torch.save({"model": state, "opt": {"step": 1}}, plain)
    loaded = extract_wsm_state(plain)
    assert loaded.keys() == state.keys()
    assert all(loaded[k].dtype == v.dtype and torch.equal(loaded[k], v) for k, v in state.items())

    marker = tmp / "ran"
    unsafe = tmp / "unsafe.pt"
    torch.save({"model": state, "extra": Run(str(marker))}, unsafe)
    try:
        extract_wsm_state(unsafe)
    except Exception:
        pass
    assert not marker.exists(), "loading the checkpoint ran code from it"
PY
