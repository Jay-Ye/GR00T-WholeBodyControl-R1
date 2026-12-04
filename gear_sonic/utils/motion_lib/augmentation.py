"""Physically realizable noise for the hinge joints in motion references."""

import torch


def augment_hinge_poses(pose_aa, dof_indices, dof_axes, joint_limits, std):
    """Perturb selected joints in place, preserving axes and joint limits.

    Motion references contain the floating root followed by one body per DOF.
    ``dof_indices`` and the axis/limit tables are all in MJCF order.
    """
    body_indices = [i + 1 for i in dof_indices]
    axes = dof_axes[dof_indices].to(pose_aa)
    limits = joint_limits[dof_indices].to(pose_aa)
    angles = (pose_aa[:, body_indices] * axes).sum(dim=-1)
    angles = angles + torch.randn_like(angles) * std
    angles = angles.clamp(min=limits[:, 0], max=limits[:, 1])
    pose_aa[:, body_indices] = angles[..., None] * axes
