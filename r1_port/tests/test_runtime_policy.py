"""Check model contracts and trained action semantics without an ONNX dependency."""

import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from r1_port.runtime.policy import FusedPolicy


class Session:
    def __init__(self):
        self.input = SimpleNamespace(name="input", shape=[1, 1107], type="tensor(float)")
        self.output = SimpleNamespace(name="action", shape=[1, 26], type="tensor(float)")
        self.action = np.zeros((1, 26), dtype=np.float32)
        self.seen = None

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def run(self, names, feed):
        self.seen = feed["input"].copy()
        return [self.action]


def policy(session, **kwargs):
    return FusedPolicy(
        session,
        mode="teleop",
        default_joint_positions=np.arange(26) / 100,
        action_scales=np.full(26, 0.25),
        **kwargs,
    )


class RuntimePolicyTest(unittest.TestCase):
    def test_reference_then_history_and_trained_action_conversion(self):
        session = Session()
        session.action[0, :3] = [-21, 2, 21]
        result = policy(session).infer(np.arange(267), np.arange(840) + 1000)
        np.testing.assert_array_equal(session.seen[0, :267], np.arange(267))
        np.testing.assert_array_equal(session.seen[0, 267:], np.arange(840) + 1000)
        np.testing.assert_array_equal(result.normalized_action[:3], [-20, 2, 20])
        np.testing.assert_allclose(result.joint_position[:3], [-5, 0.51, 5.02], atol=1e-6)

    def test_wrong_model_mode_and_joint_count_are_rejected(self):
        for attribute, shape in (("input", [1, 1640]), ("output", [1, 29])):
            session = Session()
            getattr(session, attribute).shape = shape
            with self.assertRaises(ValueError):
                policy(session)

    def test_invalid_features_do_not_call_inference(self):
        session = Session()
        model = policy(session)
        for invalid in (np.zeros(266), np.full(267, np.nan), np.full(267, 1e100)):
            with self.assertRaises(ValueError):
                model.infer(invalid, np.zeros(840))
        self.assertIsNone(session.seen)

    def test_invalid_policy_outputs_are_rejected(self):
        session = Session()
        model = policy(session)
        for output in (
            np.zeros((1, 29), np.float32),
            np.full((1, 26), np.nan, np.float32),
            np.zeros((1, 26), np.float64),
        ):
            session.action = output
            with self.assertRaises(ValueError):
                model.infer(np.zeros(267), np.zeros(840))

    def test_training_parameters_are_copied_and_scales_must_be_positive(self):
        default, scales = np.zeros(26), np.ones(26)
        model = FusedPolicy(Session(), mode="teleop", default_joint_positions=default, action_scales=scales)
        default[:] = 4
        scales[:] = 0
        np.testing.assert_array_equal(model.infer(np.zeros(267), np.zeros(840)).joint_position, np.zeros(26))
        with self.assertRaises(ValueError):
            FusedPolicy(Session(), mode="teleop", default_joint_positions=default, action_scales=scales)

    def test_loader_checks_exact_bytes_and_rejects_provider_fallback(self):
        session = Session()
        session.get_providers = lambda: ["CPUExecutionProvider"]
        loaded = []

        def create(model_bytes, **kwargs):
            loaded.append(model_bytes)
            return session

        runtime = SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
            SessionOptions=SimpleNamespace,
            InferenceSession=create,
        )
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"onnxruntime": runtime}):
            path = Path(directory) / "policy.onnx"
            path.write_bytes(b"fixed model bytes")
            arguments = dict(mode="teleop", default_joint_positions=np.zeros(26), action_scales=np.ones(26))
            with self.assertRaises(ValueError):
                FusedPolicy.from_onnx(path, expected_sha256="wrong", **arguments)
            self.assertEqual(loaded, [])
            arguments["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            FusedPolicy.from_onnx(path, **arguments)
            self.assertEqual(loaded, [b"fixed model bytes"])
            with self.assertRaises(RuntimeError):
                FusedPolicy.from_onnx(path, providers=["CUDAExecutionProvider"], **arguments)


if __name__ == "__main__":
    unittest.main()
