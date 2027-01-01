#!/bin/sh
set -eu

here=$(pwd)
python3 -c "import torch" >/dev/null 2>&1 || exit 77

python3 - "$here" <<'PY'
import collections
import os
import pickle
import sys
import tempfile
from pathlib import Path

import torch

hx = Path(sys.argv[1])
sys.path.insert(0, str(hx / "unroll"))

from wsm_weights import export_checkpoint, extract_wsm_state, has_mesh_weights, load_safetensors


def make_checkpoint():
    model = collections.OrderedDict(
        [
            ("uv_query", torch.arange(12, dtype=torch.float32).reshape(3, 4)),
            ("winding.atlas.decoder.band.weight", torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).reshape(4, 4)),
            ("winding.atlas.decoder.band.bias", torch.tensor([0.25], dtype=torch.float32)),
            ("winding.atlas.backbone.mask_token", torch.zeros(1, 1, 8, dtype=torch.float32)),
            ("winding.atlas.backbone.local_cls_norm.weight", torch.ones(4, dtype=torch.float32)),
            ("winding.atlas.backbone.local_cls_norm.bias", torch.zeros(4, dtype=torch.float32)),
            ("winding.atlas.backbone.down_projection.stem.convs.0.all_modules.0.weight", torch.zeros(1)),
            ("blocks.0.self_qkv.weight", torch.arange(8, dtype=torch.float32).reshape(2, 4).to(torch.bfloat16)),
        ]
    )
    ema = collections.OrderedDict(
        [
            ("_orig_mod.module.winding.atlas.decoder.band.bias", torch.tensor([0.75], dtype=torch.float32)),
            ("_orig_mod.coarse_delta.bias", torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32)),
        ]
    )
    opt = {
        "state": {0: {"exp_avg": torch.ones(64, dtype=torch.float32), "exp_avg_sq": torch.full((64,), 2.0)}},
        "param_groups": [{"lr": 1e-4}],
    }
    return {"step": 9000, "model": model, "ema": ema, "opt": opt, "cfg": {"compile_decoder": False}}


class Exploit:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.write_text, (Path(self.marker), "pwned"))


def assert_states_equal(actual, expected):
    assert set(actual.keys()) == set(expected.keys()), f"keys differ: {set(actual)} vs {set(expected)}"
    for k in expected:
        assert actual[k].dtype == expected[k].dtype, f"dtype mismatch for {k}"
        assert actual[k].shape == expected[k].shape, f"shape mismatch for {k}"
        assert torch.equal(actual[k], expected[k]), f"values differ for {k}"


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    ck = make_checkpoint()

    zip_pt = tmp / "wsm_zip.pt"
    torch.save(ck, zip_pt, _use_new_zipfile_serialization=True)
    ref = torch.load(zip_pt, map_location="cpu", weights_only=False)
    expected = {
        "uv_query": ref["model"]["uv_query"],
        "winding.atlas.decoder.band.weight": ref["model"]["winding.atlas.decoder.band.weight"],
        "winding.atlas.decoder.band.bias": ref["ema"]["_orig_mod.module.winding.atlas.decoder.band.bias"],
        "coarse_delta.bias": ref["ema"]["_orig_mod.coarse_delta.bias"],
        "blocks.0.self_qkv.weight": ref["model"]["blocks.0.self_qkv.weight"],
    }

    calls = []
    real_load = torch.load

    def spy_load(f, *args, **kwargs):
        calls.append((type(f), f, kwargs.get("map_location"), kwargs.get("weights_only"), kwargs.get("mmap")))
        return real_load(f, *args, **kwargs)

    torch.load = spy_load
    try:
        state_zip = extract_wsm_state(zip_pt)
        assert_states_equal(state_zip, expected)
        assert calls == [(str, os.fspath(zip_pt), "cpu", True, True)], f"unexpected zip calls: {calls}"

        calls.clear()
        state_str = extract_wsm_state(str(zip_pt))
        assert_states_equal(state_str, expected)
        assert calls == [(str, str(zip_pt), "cpu", True, True)], f"unexpected str calls: {calls}"

        legacy_pt = tmp / "wsm_legacy.pt"
        torch.save(ck, legacy_pt, _use_new_zipfile_serialization=False)
        calls.clear()
        state_leg = extract_wsm_state(legacy_pt)
        assert_states_equal(state_leg, expected)
        assert calls == [
            (str, os.fspath(legacy_pt), "cpu", True, True),
            (str, os.fspath(legacy_pt), "cpu", True, False),
        ], f"unexpected legacy calls: {calls}"

        for use_zip in (True, False):
            marker = tmp / f"pwned_{int(use_zip)}"
            bad_pt = tmp / f"bad_{int(use_zip)}.pt"
            torch.save({"model": Exploit(str(marker))}, bad_pt, _use_new_zipfile_serialization=use_zip)
            calls.clear()
            try:
                extract_wsm_state(bad_pt)
            except pickle.UnpicklingError:
                pass
            else:
                raise AssertionError(f"malicious pickle accepted for use_zip={use_zip}")
            assert not marker.exists(), f"malicious payload executed for use_zip={use_zip}"
            assert all(c[3] is True for c in calls), f"weights_only disabled: {calls}"

        def raise_other_runtime(f, *args, **kwargs):
            calls.append(kwargs.get("mmap"))
            raise RuntimeError("corrupted archive header")

        torch.load = raise_other_runtime
        calls.clear()
        try:
            extract_wsm_state(zip_pt)
        except RuntimeError as exc:
            assert "corrupted archive header" in str(exc)
        else:
            raise AssertionError("unrelated RuntimeError was swallowed")
        assert calls == [True], f"unexpected retry on unrelated RuntimeError: {calls}"
    finally:
        torch.load = real_load

    st_path = tmp / "wsm-v4.safetensors"
    export_checkpoint(zip_pt, st_path, verify_sha=False)
    assert has_mesh_weights(st_path)
    st_state = load_safetensors(st_path)
    assert set(st_state.keys()) == set(expected.keys())
    assert torch.equal(st_state["uv_query"], expected["uv_query"])
    assert torch.equal(st_state["winding.atlas.decoder.band.bias"], expected["winding.atlas.decoder.band.bias"])

print("wsm weights golden passed")
PY
