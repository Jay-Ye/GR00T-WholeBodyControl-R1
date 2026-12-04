"""Contact clearance must preserve the scored episode and random stream."""

import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from gear_sonic.envs.env_utils.evaluation_reset import (
    _restore_rng,
    _rng_state,
    reset_with_contact_clearance,
)


def draw():
    return [random.random(), float(np.random.random()), float(torch.rand(()))]


class EvaluationResetTest(unittest.TestCase):
    def make_env(self, *, residual_force=0, physics_error=False):
        robot = SimpleNamespace(
            data=SimpleNamespace(default_joint_pos=torch.zeros(1, 3)),
            reset=Mock(), set_joint_position_target=Mock(),
            set_joint_velocity_target=Mock(), set_joint_effort_target=Mock(),
        )
        sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(1, 2, 3)))

        class Scene(dict):
            pass

        scene = Scene(robot=robot, contact_forces=sensor)
        scene.env_origins = torch.tensor([[3.0, -2.0, 0.2]])
        scene.write_data_to_sim, scene.update = Mock(), Mock()
        snapshots = []

        def reset(*, global_rank):
            self.assertEqual(global_rank, 0)
            robot.data.joint_pos = torch.tensor([draw()])
            robot.data.joint_vel = torch.tensor([draw()])
            robot.data.root_state_w = torch.tensor([draw() + [1, 0, 0, 0] + draw() + draw()])
            sensor.data.net_forces_w.zero_()
            obs = {key: getattr(robot.data, key).clone()
                   for key in ('joint_pos', 'joint_vel', 'root_state_w')}
            snapshots.append(obs)
            return obs

        def write_joints(q, dq):
            robot.data.joint_pos, robot.data.joint_vel = q.clone(), dq.clone()

        def write_root(root):
            torch.testing.assert_close(root[:, :3], scene.env_origins + torch.tensor([0, 0, 10]))
            torch.testing.assert_close(root[:, 3:7], torch.tensor([[1., 0., 0., 0.]]))
            self.assertEqual(torch.count_nonzero(root[:, 7:]), 0)
            robot.data.root_state_w = root.clone()

        def physics_step(*, render):
            self.assertFalse(render)
            torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0],
                                       robot.data.default_joint_pos)
            robot.data.joint_pos.add_(100)
            robot.data.joint_vel.add_(100)
            robot.data.root_state_w.add_(10)
            sensor.data.net_forces_w.fill_(residual_force)
            draw()  # Incidental physics randomness must not alter the stream.
            if physics_error:
                raise RuntimeError('physics failed')

        robot.write_joint_state_to_sim = write_joints
        robot.write_root_state_to_sim = write_root
        env = SimpleNamespace(scene=scene, physics_dt=0.005,
                              sim=SimpleNamespace(step=Mock(side_effect=physics_step), forward=Mock()))
        return env, reset, snapshots

    def test_restores_episode_observations_targets_and_single_reset_random_stream(self):
        initial = _rng_state()
        try:
            _, reference_reset, _ = self.make_env()
            expected = reference_reset(global_rank=0)
            expected_next = draw()
            _restore_rng(initial)
            env, reset, snapshots = self.make_env()
            actual = reset_with_contact_clearance(env, reset, clearance_height_m=10, global_rank=0)
            self.assertEqual(len(snapshots), 2)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            self.assertEqual(draw(), expected_next)
            self.assertEqual(env.sim.step.call_count, 2)
            self.assertEqual(env.scene.update.call_count, 2)
            robot = env.scene['robot']
            torch.testing.assert_close(robot.set_joint_position_target.call_args.args[0], actual['joint_pos'])
            self.assertEqual(torch.count_nonzero(robot.set_joint_velocity_target.call_args.args[0]), 0)
            self.assertEqual(torch.count_nonzero(robot.set_joint_effort_target.call_args.args[0]), 0)
        finally:
            _restore_rng(initial)

    def test_residual_contacts_reject_batch_without_extra_random_draws(self):
        self.check_failure(residual_force=1, expected='contacts remain')

    def test_physics_failure_propagates_without_extra_random_draws(self):
        self.check_failure(physics_error=True, expected='physics failed')

    def check_failure(self, *, expected, **kwargs):
        initial = _rng_state()
        try:
            _, reference_reset, _ = self.make_env()
            reference_reset(global_rank=0)
            expected_next = draw()
            _restore_rng(initial)
            env, reset, snapshots = self.make_env(**kwargs)
            with self.assertRaisesRegex(RuntimeError, expected):
                reset_with_contact_clearance(env, reset, clearance_height_m=10, global_rank=0)
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(draw(), expected_next)
        finally:
            _restore_rng(initial)


if __name__ == '__main__':
    unittest.main()
