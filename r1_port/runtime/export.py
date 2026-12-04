"""Resolved R1 action parameters bound to the exported ONNX model bytes."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from r1_port.runtime.policy import REFERENCE_WIDTHS, FusedPolicy, _vector

JOINT_NAMES = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_yaw_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "head_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
)


def _validate(config):
    if config.get("schema_version") != 1 or config.get("robot") != "r1":
        raise ValueError("Expected version 1 R1 runtime configuration")
    if tuple(config["joint_names"]) != JOINT_NAMES:
        raise ValueError("Joint order differs from the trained R1 input layout")
    if config["action_clip"] != 20 or not np.isclose(config["control_dt_s"], 0.02, rtol=0, atol=1e-9):
        raise ValueError("Expected the trained action clip and 50 Hz control rate")
    for name in ("default_joint_positions", "action_offsets", "action_scales"):
        _vector(config[name], 26, name)
    if np.any(np.asarray(config["action_scales"]) <= 0):
        raise ValueError("Action scales must be positive")
    if set(config["models"]) != set(REFERENCE_WIDTHS):
        raise ValueError("Expected all three fused R1 policies")
    for entry in config["models"].values():
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".onnx":
            raise ValueError("Model paths must stay inside the export directory")
        digest = entry["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid model SHA-256")


def write_runtime_config(
    path, *, joint_names, default_joint_positions, action_offsets, action_scales, control_dt_s, models
):
    """Write parameters resolved from the exporting environment, not regex configs.

    models maps the three encoder mode names to existing ONNX files underneath
    the output JSON's directory. Defaults describe proprioception subtraction;
    action offsets describe PD target conversion and are stored separately.
    """
    path = Path(path)
    config = {
        "schema_version": 1,
        "robot": "r1",
        "joint_names": list(joint_names),
        "control_dt_s": float(control_dt_s),
        "action_clip": 20,
        "default_joint_positions": _vector(default_joint_positions, 26, "default_joint_positions").tolist(),
        "action_offsets": _vector(action_offsets, 26, "action_offsets").tolist(),
        "action_scales": _vector(action_scales, 26, "action_scales").tolist(),
        "models": {
            mode: {
                "path": str(Path(model).resolve().relative_to(path.parent.resolve())),
                "sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
            }
            for mode, model in models.items()
        },
    }
    _validate(config)
    path.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class PolicyExport:
    """Loaded policy and the matching proprioception defaults in Isaac Lab order."""

    policy: FusedPolicy
    default_joint_positions: np.ndarray
    joint_names: tuple[str, ...]
    control_dt_s: float


def load_policy_export(path, *, expected_config_sha256, mode, providers=None, session_options=None):
    """Verify the parameter file and selected model before initializing inference.

    Obtain expected_config_sha256 from the independently recorded export
    provenance. These checks establish artifact consistency, not policy quality,
    motor/IMU transport, actuator gains, reference generation or hardware readiness.
    """
    path = Path(path)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_config_sha256:
        raise ValueError("Runtime configuration SHA-256 differs from the expected export")
    config = json.loads(payload)
    _validate(config)
    if mode not in REFERENCE_WIDTHS:
        raise ValueError(f"Unsupported fused R1 mode: {mode}")
    entry = config["models"][mode]
    model = (path.parent / entry["path"]).resolve()
    if not model.is_relative_to(path.parent.resolve()):
        raise ValueError("Model path resolves outside the export directory")
    policy = FusedPolicy.from_onnx(
        model,
        expected_sha256=entry["sha256"],
        mode=mode,
        default_joint_positions=config["action_offsets"],
        action_scales=config["action_scales"],
        providers=providers,
        session_options=session_options,
    )
    return PolicyExport(
        policy,
        _vector(config["default_joint_positions"], 26, "default_joint_positions"),
        tuple(config["joint_names"]),
        config["control_dt_s"],
    )
