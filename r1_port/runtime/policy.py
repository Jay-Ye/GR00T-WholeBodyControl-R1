"""Fused R1 ONNX inference and action conversion, without a hardware transport."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

REFERENCE_WIDTHS = {"g1": 580, "teleop": 267, "smpl": 800}
PROPRIOCEPTION_WIDTH = 840


def _vector(value, width: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (width,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {width}")
    if np.any(np.abs(array) > np.finfo(np.float32).max):
        raise ValueError(f"{name} cannot be represented as float32")
    return array.astype(np.float32)


@dataclass(frozen=True)
class PolicyAction:
    """Isaac Lab joint order; positions are radians, actions are normalized.

    Feed normalized_action into the next proprioceptive sample only when this
    action was applied. joint_position is the PD target, before SDK remapping.
    """

    normalized_action: np.ndarray
    joint_position: np.ndarray


class FusedPolicy:
    """Execute one of the current 26-DOF R1 SONIC 1.1 fused encoder/decoder models.

    The caller supplies checkpoint-matched default positions and action scales,
    reference features and History output. This class owns neither history nor
    scheduling: call once per 50 Hz tick and keep the last applied action in the
    caller. All arrays use Isaac Lab order, including the two head joints.
    """

    def __init__(self, session: Any, *, mode: str, default_joint_positions, action_scales):
        if mode not in REFERENCE_WIDTHS:
            raise ValueError(f"Unsupported fused R1 mode: {mode}")
        self._reference_width = REFERENCE_WIDTHS[mode]
        self._default = _vector(default_joint_positions, 26, "default_joint_positions")
        self._scales = _vector(action_scales, 26, "action_scales")
        if np.any(self._scales <= 0):
            raise ValueError("R1 action scales must be positive")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != [1, self._reference_width + PROPRIOCEPTION_WIDTH]
            or inputs[0].type != "tensor(float)"
        ):
            raise ValueError("ONNX input does not match the selected fused R1 mode")
        if len(outputs) != 1 or outputs[0].shape != [1, 26] or outputs[0].type != "tensor(float)":
            raise ValueError("ONNX output must be one float32 tensor with shape [1, 26]")
        self._session = session
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name

    @classmethod
    def from_onnx(
        cls,
        model_path: str | Path,
        *,
        expected_sha256: str,
        mode: str,
        default_joint_positions,
        action_scales,
        providers=None,
        session_options=None,
    ) -> "FusedPolicy":
        """Load the exact model bytes identified by the export's SHA-256.

        CPU is the default. Explicit providers/session options are forwarded to
        ONNX Runtime; an unavailable requested primary provider is an error.
        Hash/shape checks establish artifact compatibility, not policy quality.
        """
        import onnxruntime as ort

        model_bytes = Path(model_path).read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != expected_sha256:
            raise ValueError("ONNX model SHA-256 differs from the expected export")
        if providers is None:
            providers = ["CPUExecutionProvider"]
        if not providers:
            raise ValueError("At least one ONNX execution provider is required")
        primary = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        if primary not in ort.get_available_providers():
            raise ValueError(f"ONNX execution provider is unavailable: {primary}")
        if session_options is None:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = 4
            session_options.inter_op_num_threads = 1
        session = ort.InferenceSession(model_bytes, sess_options=session_options, providers=providers)
        if session.get_providers()[0] != primary:
            raise RuntimeError(f"ONNX failed to initialize the requested primary provider: {primary}")
        return cls(
            session, mode=mode, default_joint_positions=default_joint_positions, action_scales=action_scales
        )

    def infer(self, reference_features, proprioception) -> PolicyAction:
        """Infer a clipped normalized action and its trained PD position target.

        Reference features precede the 840 proprioception values. Clipping is
        the trained normalized [-20, 20] range; this does not enforce physical
        joint limits or replace the actuator's effort limit and damping.
        """
        reference = _vector(reference_features, self._reference_width, "reference_features")
        proprioception = _vector(proprioception, PROPRIOCEPTION_WIDTH, "proprioception")
        inputs = np.concatenate((reference, proprioception))[None]
        output = self._session.run([self._output_name], {self._input_name: inputs})[0]
        if not isinstance(output, np.ndarray) or output.shape != (1, 26) or output.dtype != np.float32:
            raise ValueError("ONNX returned an invalid R1 action tensor")
        action = _vector(output[0], 26, "policy action")
        action = np.clip(action, -20, 20)
        # Keep the multiply and add in float32, as in the trained action term.
        with np.errstate(over="ignore", invalid="ignore"):
            target = self._default + self._scales * action
        target = _vector(target, 26, "joint position target")
        return PolicyAction(action, target)
