"""CPU tests for SnapRef Moss. Run with python -m unittest discover -s tests."""
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file
from torch._subclasses.fake_tensor import FakeTensorMode

from comfyui_nodes.snapref_moss.core import adapter as AD, lora, runtime as RT


def write_adapter(path, fp8=False):
    meta = dict(format="snapref-moss/1", wiring="TA", layers=1, rank=2, alpha=2, dim=8, heads=1)
    tensors = {"lam": torch.ones(1, 1)}
    for side, targets in (("read", lora.READ_TARGETS), ("draw", lora.DRAW_TARGETS)):
        for target in targets:
            for suffix, shape in (("A", (2, 8)), ("B", (8, 2))):
                key = f"{side}.layers.0.{target}.{suffix}"
                tensors[key] = torch.ones(shape)
                if fp8:
                    tensors[key] = tensors[key].to(torch.float8_e4m3fn)
                    tensors[key + "_scale"] = torch.ones(shape[0], 1)
    save_file(tensors, path, metadata={"snapref": json.dumps(meta)})


def reference_cache(device="cpu"):
    return RT.RefCache(torch.empty(1, 1, 2, 3, 8, device=device), [3], 1, [2] * 4)


class OffloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(RT.STORE.release)
        self.fp8 = str(Path(tmp.name) / "fp8.safetensors")
        self.full = str(Path(tmp.name) / "full.safetensors")
        write_adapter(self.fp8, fp8=True)
        write_adapter(self.full)

    def test_switch_releases_weights_before_opening_replacement(self):
        reader = RT.Reader(AD.load(self.fp8), [])
        weight = weakref.ref(reader.adapter.read["layers.0.q.A"])
        self.assertEqual(weight().dtype, torch.bfloat16)
        RT.STORE.put("fp8", reference_cache())
        reader.outer(lambda: None)
        RT.STORE.prepare_adapter(self.fp8)
        self.assertIsNotNone(weight())
        self.assertIsNotNone(RT.STORE.get("fp8"))

        RT.STORE.prepare_adapter(self.full)
        self.assertIsNone(weight())
        self.assertIsNone(RT.STORE.cache)
        full = RT.Reader(AD.load(self.full), [])
        # ComfyUI may reuse either reader without executing the node again.
        for old, new in ((full, reader), (reader, full)):
            previous = weakref.ref(old.adapter)
            def sample():
                self.assertIsNone(previous())
                return new.adapter.path

            self.assertEqual(new.outer(sample), new.adapter_path)

    def test_two_file_reader_and_deferred_unload(self):
        style = RT.Reader(AD.load(self.full), [])
        reader = RT.Reader(AD.load(self.fp8), [], style_reader=style)
        char, other = weakref.ref(reader.adapter), weakref.ref(style.adapter)
        reader.outer(lambda: None)
        self.assertIs(reader.adapter, char())
        self.assertIs(style.adapter, other())
        with RT.STORE.in_use():
            RT._release_request("unload_all_models", None, (), {})
            self.assertIsNotNone(char())
            self.assertIsNotNone(other())
        self.assertIsNone(char())
        self.assertIsNone(other())

    def test_park_pair_when_ram_is_available(self):
        with FakeTensorMode(), patch.object(RT, "_ram_for", return_value=True):
            pair = reference_cache("cuda:0"), reference_cache("cuda:0")
            RT.STORE.put("dual", pair)
            RT.STORE.park()
            self.assertIs(RT.STORE.get("dual"), pair)
            self.assertTrue(all(c.kv.device.type == "cpu" for c in pair))

    def test_discard_whole_pair_when_ram_is_short(self):
        with FakeTensorMode(), patch.object(RT, "_ram_for", return_value=False):
            RT.STORE.put("dual", (reference_cache(), reference_cache("cuda:0")))
            RT.STORE.park()
            self.assertIsNone(RT.STORE.cache)
            self.assertIsNone(RT.STORE.key)

    def test_allocation_failure_does_not_mask_sampling_error(self):
        reader = RT.Reader(AD.load(self.fp8), [])
        with FakeTensorMode(), patch.object(RT, "_ram_for", return_value=True), \
                patch.object(RT, "_host_empty", side_effect=MemoryError("out of RAM")):
            RT.STORE.put("fp8", reference_cache("cuda:0"))
            with self.assertLogs("snapref_moss", level="WARNING"), self.assertRaisesRegex(ValueError, "sampling"):
                reader.outer(Mock(side_effect=ValueError("sampling")))
            self.assertIsNone(RT.STORE.cache)
