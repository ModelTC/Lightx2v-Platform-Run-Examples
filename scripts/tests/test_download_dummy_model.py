import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.download_dummy_model import RemoteFile, create_dummy, main


class DummyCheckpointTests(unittest.TestCase):
    def test_prepare_then_fill_only_empty_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "source.safetensors"
            save_file({"weight": torch.ones(2, 3)}, original)
            output = root / "mirror"
            weight = output / "transformer/model.safetensors"
            names = ["transformer/config.json", "transformer/model.safetensors", "vae/model.safetensors"]
            files = [SimpleNamespace(rfilename=name, size=original.stat().st_size) for name in names]
            args = ["download_dummy_model.py", "test/model", str(output)]
            with (
                patch("scripts.download_dummy_model.HfApi") as api,
                patch("scripts.download_dummy_model.hf_hub_download") as download,
                patch("scripts.download_dummy_model.RemoteFile") as remote,
            ):
                api.return_value.model_info.return_value = SimpleNamespace(sha="revision", siblings=files)
                with patch.object(sys, "argv", args + ["--prepare-only"]):
                    self.assertEqual(main(), 0)
                download.assert_called_once_with("test/model", names[0], revision="revision", local_dir=output)
                remote.assert_not_called()
                self.assertEqual(weight.stat().st_size, 0)
                existing = output / names[2]
                self.assertEqual(existing.stat().st_size, 0)
                existing.write_bytes(b"keep")
                with original.open("rb") as source, patch.object(sys, "argv", args + ["--metadata-only", names[1]]):
                    remote.return_value = source
                    self.assertEqual(main(), 0)
                remote.assert_called_once()
                self.assertTrue(all(call.args[1] == names[0] for call in download.call_args_list))
                self.assertEqual(existing.read_bytes(), b"keep")
                with safe_open(weight, framework="pt") as dummy:
                    self.assertEqual(json.loads(dummy.metadata()["_tensor_meta"])["weight"]["shape"], [2, 3])

    def test_keeps_safetensors_layout_without_weight_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "source.safetensors"
            save_file({"weight": torch.ones(256, 256)}, original, metadata={"format": "pt", "config": "test"})
            for metadata_only in (False, True):
                destination = root / f"dummy-{metadata_only}.safetensors"
                destination.touch()
                with original.open("rb") as source:
                    create_dummy(source, destination, metadata_only=metadata_only)
                with safe_open(destination, framework="pt") as dummy:
                    self.assertEqual(dummy.metadata()["config"], "test")
                    if metadata_only:
                        self.assertEqual(dummy.keys(), [])
                        self.assertEqual(json.loads(dummy.metadata()["_tensor_meta"])["weight"], {"shape": [256, 256], "dtype": "F32"})
                    else:
                        self.assertFalse(dummy.get_tensor("weight").any())
                self.assertLess(destination.stat().st_blocks * 512, original.stat().st_size)

    def test_pytorch_zip_preserves_nested_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "source.pt"
            destination = Path(directory) / "dummy.pt"
            torch.save({"state_dict": {"ids": torch.ones(65536, dtype=torch.int32)}}, original)
            with original.open("rb") as source:
                create_dummy(source, destination)
            weights = torch.load(destination, weights_only=True)["state_dict"]["ids"]
            self.assertEqual(weights.shape, (65536,))
            self.assertEqual(weights.dtype, torch.int32)
            self.assertFalse(weights.any())
            self.assertLess(destination.stat().st_blocks * 512, original.stat().st_size)

    def test_range_reader_does_not_read_a_full_body(self):
        response = Mock(status_code=200, headers={})
        with RemoteFile("https://example.com/checkpoint", 1000, hf_auth=False) as remote:
            with patch.object(remote.session, "get") as request:
                request.return_value.__enter__.return_value = response
                with self.assertRaisesRegex(OSError, "did not honor"):
                    remote.read(8)
                response.raw.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
