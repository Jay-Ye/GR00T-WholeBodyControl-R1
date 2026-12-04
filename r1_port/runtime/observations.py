"""Assemble the 26-DOF R1 SONIC 1.1 inputs in training order.

Quaternions use wxyz. Joint arrays use Isaac Lab order, not SDK motor order.
Reference sampling, frame calibration and policy execution belong to the caller.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

LOWER_JOINT_INDICES = (0, 3, 6, 11, 16, 20, 1, 4, 7, 12, 17, 21)
WRIST_JOINT_INDICES = (24, 25)
PROPRIOCEPTION_FIELDS = (
    ("base_ang_vel", 3),
    ("joint_pos", 26),
    ("joint_vel", 26),
    ("actions", 26),
    ("gravity_dir", 3),
)
HISTORY_LENGTH = 10


def _array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return result


def _features(parts) -> np.ndarray:
    result = np.concatenate(parts)
    if not np.isfinite(result).all() or np.any(np.abs(result) > np.finfo(np.float32).max):
        raise ValueError("Policy features must be finite and representable as float32")
    return result.astype(np.float32)


def rotation(wxyz) -> Rotation:
    """Convert one or more finite, nonzero wxyz quaternions to rotations."""
    value = np.asarray(wxyz, dtype=np.float64)
    if value.ndim not in (1, 2) or value.shape[-1] != 4 or not np.isfinite(value).all():
        raise ValueError("Expected a finite quaternion with shape (4,) or (N, 4)")
    if np.any(np.linalg.norm(value, axis=-1) < 1e-8):
        raise ValueError("Quaternion norm is zero or too small")
    return Rotation.from_quat(value[..., [1, 2, 3, 0]])


def _heading(robot_quat) -> Rotation:
    quat = _array(robot_quat, (4,), "robot_quat")
    # Match training's quaternion projection, rather than extracting Euler yaw.
    return rotation([quat[0], 0.0, 0.0, quat[3]])


def command_input(q, dq, reference_quats, robot_quat) -> np.ndarray:
    """Build 580 G1-mode features from ten R1 samples spaced 0.1 s apart."""
    q = _array(q, (10, 26), "q")
    dq = _array(dq, (10, 26), "dq")
    reference_quats = _array(reference_quats, (10, 4), "reference_quats")
    matrices = (_heading(robot_quat).inv() * rotation(reference_quats)).as_matrix()
    # All q frames precede all dq frames, despite the export's (10, 52) shape.
    return _features((q.ravel(), dq.ravel(), matrices[..., :2].ravel()))


def teleop_input(
    q,
    dq,
    reference_root_position,
    reference_root_quat,
    reference_point_positions,
    reference_point_quats,
    robot_quat,
    lower_indices: Sequence[int] = LOWER_JOINT_INDICES,
) -> np.ndarray:
    """Build 267 teleop features; point order is left wrist, right wrist, torso.

    q/dq contain ten full R1 samples spaced 0.1 s apart. Point poses are world
    poses with the trained link offsets already applied. Their local frame is
    the full reference pelvis rotation, not the robot's heading frame.
    """
    if tuple(lower_indices) != LOWER_JOINT_INDICES:
        raise ValueError("Lower-body indices differ from the R1 training order")
    q = _array(q, (10, 26), "q")
    dq = _array(dq, (10, 26), "dq")
    root_position = _array(reference_root_position, (3,), "reference_root_position")
    root_rotation = rotation(_array(reference_root_quat, (4,), "reference_root_quat"))
    points = _array(reference_point_positions, (3, 3), "reference_point_positions")
    point_quats = _array(reference_point_quats, (3, 4), "reference_point_quats")
    heading = (_heading(robot_quat).inv() * root_rotation).as_matrix()[:, :2]
    positions = root_rotation.inv().apply(points - root_position)
    quats = (root_rotation.inv() * rotation(point_quats)).as_quat()[:, [3, 0, 1, 2]]
    return _features(
        (
            heading.ravel(),
            q[:, LOWER_JOINT_INDICES].ravel(),
            dq[:, LOWER_JOINT_INDICES].ravel(),
            positions.ravel(),
            quats.ravel(),
        )
    )


def smpl_input(
    joints,
    pose,
    joint_positions,
    robot_quat,
    wrist_indices: Sequence[int] = WRIST_JOINT_INDICES,
) -> np.ndarray:
    """Build 800 SMPL features from ten samples spaced 0.02 s apart.

    joints are already relative to the SMPL root position. pose contains 24
    axis-angle rotations; only its root triplet is used here. joint_positions
    supplies the paired R1 wrist references in Isaac Lab order.
    """
    if tuple(wrist_indices) != WRIST_JOINT_INDICES:
        raise ValueError("Wrist indices differ from the R1 training order")
    joints = _array(joints, (10, 24, 3), "joints")
    pose = _array(pose, (10, 72), "pose")
    joint_positions = _array(joint_positions, (10, 26), "joint_positions")
    roots = (
        Rotation.from_rotvec([np.pi / 2, 0, 0])
        * Rotation.from_rotvec(pose[:, :3])
        * Rotation.from_quat([0.5, 0.5, 0.5, 0.5]).inv()
    )
    local = np.einsum("tij,tkj->tki", roots.inv().as_matrix(), joints)
    orientations = (_heading(robot_quat).inv() * roots).as_matrix()[..., :2]
    wrists = joint_positions[:, WRIST_JOINT_INDICES]
    return _features((local.ravel(), orientations.ravel(), wrists.ravel()))


class History:
    """840 proprioceptive features, term-major and oldest-to-newest per term.

    Values must already be in training units: pelvis-local angular velocity,
    q-default_q, dq-default_dq, previous clipped normalized action, and world
    down expressed in the pelvis frame. Reset repeats the next sample in all
    ten slots. A rejected sample does not advance any part of the history.
    """

    def __init__(self, fields: Sequence[Mapping] | None = None):
        if fields is not None:
            offset = 0
            expected = []
            for name, width in PROPRIOCEPTION_FIELDS:
                expected.append((name, width, HISTORY_LENGTH, offset, width * HISTORY_LENGTH))
                offset += width * HISTORY_LENGTH
            actual = [
                tuple(
                    field[key]
                    for key in ("name", "frame_width", "history_length", "offset", "size")
                )
                for field in fields
            ]
            if actual != expected:
                raise ValueError("Proprioception layout differs from the R1 training layout")
        self._buffers: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._buffers.clear()

    def append(self, values: Mapping[str, np.ndarray]) -> np.ndarray:
        expected = {name for name, _ in PROPRIOCEPTION_FIELDS}
        if set(values) != expected:
            raise ValueError("Proprioception must contain exactly the five trained terms")
        # Validate the entire sample before mutating state, including float32 overflow.
        sample = {}
        for name, width in PROPRIOCEPTION_FIELDS:
            value = _array(values[name], (width,), name)
            if np.any(np.abs(value) > np.finfo(np.float32).max):
                raise ValueError(f"{name} cannot be represented as float32")
            sample[name] = value.astype(np.float32)
        for name, value in sample.items():
            if name not in self._buffers:
                self._buffers[name] = np.repeat(value[None], HISTORY_LENGTH, axis=0)
            else:
                self._buffers[name][:-1] = self._buffers[name][1:]
                self._buffers[name][-1] = value
        return np.concatenate([self._buffers[name].ravel() for name, _ in PROPRIOCEPTION_FIELDS])
