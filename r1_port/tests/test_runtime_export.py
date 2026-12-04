"""Resolved parameter/model pairing and action semantics at the export boundary."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from r1_port.runtime.export import JOINT_NAMES, load_policy_export, write_runtime_config
from r1_port.runtime.policy import FusedPolicy
from r1_port.tests.test_runtime_policy import Session


class RuntimeExportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "r1_runtime_config.json"
        self.models = {}
        for mode in ("g1", "teleop", "smpl"):
            path = self.root / (mode + ".onnx")
            path.write_bytes(mode.encode())
            self.models[mode] = path
        self.args = dict(
            joint_names=JOINT_NAMES,
            default_joint_positions=np.zeros(26),
            action_offsets=np.ones(26),
            action_scales=np.full(26, 0.25),
            control_dt_s=0.02,
            models=self.models,
        )

    def write(self):
        write_runtime_config(self.path, **self.args)
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_proprioception_defaults_are_distinct_from_action_offsets(self):
        digest = self.write()
        session = Session()
        session.action[:] = 2

        def load(path, **kwargs):
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), kwargs.pop("expected_sha256"))
            kwargs.pop("providers")
            kwargs.pop("session_options")
            return FusedPolicy(session, **kwargs)

        with patch.object(FusedPolicy, "from_onnx", side_effect=load):
            bundle = load_policy_export(self.path, expected_config_sha256=digest, mode="teleop")
        np.testing.assert_array_equal(bundle.default_joint_positions, np.zeros(26))
        action = bundle.policy.infer(np.zeros(267), np.zeros(840))
        np.testing.assert_array_equal(action.joint_position, np.full(26, 1.5))

    def test_modified_config_is_rejected_before_model_loading(self):
        digest = self.write()
        self.path.write_text(self.path.read_text().replace('"action_clip": 20', '"action_clip": 10'))
        with patch.object(FusedPolicy, "from_onnx") as load:
            with self.assertRaises(ValueError):
                load_policy_export(self.path, expected_config_sha256=digest, mode="teleop")
            load.assert_not_called()

    def test_wrong_order_or_rate_is_rejected(self):
        for key, value in (
            ("joint_names", JOINT_NAMES[::-1]),
            ("control_dt_s", 0.01),
            ("action_scales", np.zeros(26)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                write_runtime_config(self.path, **(self.args | {key: value}))
        self.assertFalse(self.path.exists())

    def test_model_path_cannot_escape_export_directory(self):
        self.write()
        config = json.loads(self.path.read_text())
        config["models"]["teleop"]["path"] = "../policy.onnx"
        self.path.write_text(json.dumps(config))
        with patch.object(FusedPolicy, "from_onnx") as load:
            with self.assertRaises(ValueError):
                load_policy_export(
                    self.path,
                    expected_config_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    mode="teleop",
                )
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
