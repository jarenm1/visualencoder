"""Checkpoint compatibility, task-transfer gating, and warm-start weight expansion."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sim_rl.checkpoints import (CHECKPOINT_FORMAT, TRANSFER_SOURCE, load_checkpoint, native_provenance,
                                validate_checkpoint, warm_start)
from sim_rl.native import ABI_VERSION


class _Tiny(torch.nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.first = torch.nn.Linear(inputs, 4)
        self.head = torch.nn.Linear(4, 2)


class CheckpointValidationTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        library = Path(self._dir.name) / "libsim_env.so"
        library.write_bytes(b"native library stand-in")
        self.env = SimpleNamespace(
            action_dim=4, horizon=600, control_hz=20, control_mode="velocity", catalog_size=65536,
            width=320, height=240, task_contract={"dynamics": "a", "sensors": "b", "reward": "v5"},
            library=library, city_fingerprints=["city-0"])
        self.features = SimpleNamespace(visual=True, spec="pretrained", dim=384, fingerprint="fp",
                                        preprocessing="p", goal="global")

    def tearDown(self):
        self._dir.cleanup()

    def _saved(self, **changes):
        metadata = native_provenance(self.env, self.features)
        metadata.update(changes)
        return {"format": CHECKPOINT_FORMAT, "metadata": metadata}

    def test_accepts_a_checkpoint_recorded_for_the_same_configuration(self):
        validate_checkpoint(self._saved(), self.env, self.features)

    def test_rejects_a_changed_checked_key(self):
        with self.assertRaisesRegex(ValueError, "checkpoint horizon differs"):
            validate_checkpoint(self._saved(horizon=300), self.env, self.features)

    def test_checkpoints_without_a_goal_record_are_the_global_goal(self):
        saved = self._saved()
        del saved["metadata"]["goal"]
        validate_checkpoint(saved, self.env, self.features)

    def test_previous_task_checkpoint_needs_an_explicit_visual_transfer(self):
        saved = self._saved(task=TRANSFER_SOURCE[0], abi_version=TRANSFER_SOURCE[1])
        with self.assertRaisesRegex(ValueError, "only explicit visual-policy evaluation"):
            validate_checkpoint(saved, self.env, self.features)

    def test_task_transfer_accepts_a_matching_observation_contract(self):
        saved = self._saved(task=TRANSFER_SOURCE[0], abi_version=TRANSFER_SOURCE[1],
                            native_task_contract={"dynamics": "a", "sensors": "b", "reward": "v4"})
        validate_checkpoint(saved, self.env, self.features, for_task_transfer=True)

    def test_task_transfer_rejects_a_changed_sensor_contract(self):
        saved = self._saved(task=TRANSFER_SOURCE[0], abi_version=TRANSFER_SOURCE[1],
                            native_task_contract={"dynamics": "a", "sensors": "other", "reward": "v4"})
        with self.assertRaisesRegex(ValueError, "differs in dynamics, sensors or observation contract"):
            validate_checkpoint(saved, self.env, self.features, for_task_transfer=True)


class LoadCheckpointTest(unittest.TestCase):
    def _write(self, payload):
        handle = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
        handle.close()
        torch.save(payload, handle.name)
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_rejects_checkpoints_from_an_earlier_format(self):
        path = self._write({"format": "sim-drone-ppo-v2", "metadata": {}})
        with self.assertRaisesRegex(ValueError, f"is not a {CHECKPOINT_FORMAT} checkpoint"):
            load_checkpoint(path)

    def test_rejects_another_native_task_unless_transferring(self):
        path = self._write({"format": CHECKPOINT_FORMAT, "metadata": {"task": "other", "abi_version": ABI_VERSION}})
        with self.assertRaisesRegex(ValueError, "incompatible native ABI or task"):
            load_checkpoint(path)
        with self.assertRaisesRegex(ValueError, "incompatible native ABI or task"):
            load_checkpoint(path, for_task_transfer=True)

    def test_accepts_the_transfer_source_only_when_transferring(self):
        metadata = {"task": TRANSFER_SOURCE[0], "abi_version": TRANSFER_SOURCE[1]}
        path = self._write({"format": CHECKPOINT_FORMAT, "metadata": metadata})
        self.assertEqual(load_checkpoint(path, for_task_transfer=True)["metadata"], metadata)
        with self.assertRaisesRegex(ValueError, "incompatible native ABI or task"):
            load_checkpoint(path)


class WarmStartTest(unittest.TestCase):
    def test_equal_shapes_are_copied_and_new_input_lanes_start_at_zero(self):
        torch.manual_seed(0)
        source = _Tiny(3)
        target = _Tiny(5)
        warm_start(target, source.state_dict())
        self.assertTrue(torch.equal(target.first.weight[:, :3], source.first.weight))
        self.assertTrue(torch.equal(target.first.weight[:, 3:], torch.zeros(4, 2)))
        self.assertTrue(torch.equal(target.first.bias, source.first.bias))
        self.assertTrue(torch.equal(target.head.weight, source.head.weight))

    def test_unknown_source_tensors_are_skipped(self):
        source = _Tiny(5)
        state = {**source.state_dict(), "extra.weight": torch.zeros(3)}
        warm_start(_Tiny(5), state)

    def test_shape_change_that_is_not_an_input_expansion_is_rejected(self):
        source = _Tiny(5)
        target = _Tiny(5)
        target.head = torch.nn.Linear(4, 3)
        with self.assertRaisesRegex(ValueError, r"cannot warm-start head\.weight"):
            warm_start(target, source.state_dict())


if __name__ == "__main__":
    unittest.main()
