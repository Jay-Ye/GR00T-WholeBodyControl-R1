"""Clear old contacts between full batches of flat-ground R1 evaluation."""

from collections.abc import Callable
import math
import random
from typing import Any

import numpy as np
import torch


def _rng_state():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.random.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )


def _restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.random.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def reset_with_contact_clearance(
    env, reset: Callable[..., Any], *, clearance_height_m: float, **reset_kwargs
) -> Any:
    """Clear contacts outside scored episodes, then repeat the same initial reset.

    This requires a single robot and a contact sensor on flat ground. All robots
    take two physics substeps in their default pose above their environment
    origins. The repeated reset restores the initial state and observation noise;
    random-number progression is that of one reset. Policy, command, reward and
    episode counters do not advance during clearance.

    Only use this between full evaluation batches. A physics substep advances
    every environment, so this must not be used for partial training resets.
    """
    if not math.isfinite(clearance_height_m) or clearance_height_m <= 0:
        raise ValueError("Evaluation contact clearance must be positive and finite")
    before_reset = _rng_state()
    reset(**reset_kwargs)
    after_reset = _rng_state()
    try:
        robot = env.scene["robot"]
        robot.reset()
        joint_pos = robot.data.default_joint_pos.clone()
        zeros = torch.zeros_like(joint_pos)
        root = robot.data.root_state_w.clone()
        root[:, :3] = env.scene.env_origins
        root[:, 2] += clearance_height_m
        root[:, 3:7] = root.new_tensor([1, 0, 0, 0])
        root[:, 7:] = 0
        robot.write_joint_state_to_sim(joint_pos, zeros)
        robot.write_root_state_to_sim(root)
        robot.set_joint_position_target(joint_pos)
        robot.set_joint_velocity_target(zeros)
        robot.set_joint_effort_target(zeros)
        env.scene.write_data_to_sim()
        env.sim.forward()
        for _ in range(2):
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        forces = env.scene["contact_forces"].data.net_forces_w
        if not torch.isfinite(forces).all() or forces.norm(dim=-1).max() > 1e-3:
            raise RuntimeError("Evaluation contacts remain after clearance; do not score this batch")
        _restore_rng(before_reset)
        observations = reset(**reset_kwargs)
        robot.set_joint_position_target(robot.data.joint_pos.clone())
        robot.set_joint_velocity_target(zeros)
        robot.set_joint_effort_target(zeros)
        env.scene.write_data_to_sim()
        return observations
    finally:
        _restore_rng(after_reset)
