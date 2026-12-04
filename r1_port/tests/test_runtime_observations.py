"""Regression checks for R1 reference layouts and episode history semantics."""

import unittest

import numpy as np

from r1_port.runtime.observations import (
    PROPRIOCEPTION_FIELDS,
    History,
    command_input,
    rotation,
    smpl_input,
    teleop_input,
)


def sample(value):
    return {name: np.full(width, value, dtype=np.float64) for name, width in PROPRIOCEPTION_FIELDS}


class RuntimeObservationsTest(unittest.TestCase):
    def test_history_initialization_wraparound_and_reset(self):
        history = History()
        np.testing.assert_array_equal(history.append(sample(1)), np.ones(840))
        for step in range(2, 14):
            actual = history.append(sample(step))
        offset = 0
        for _, width in PROPRIOCEPTION_FIELDS:
            np.testing.assert_array_equal(
                actual[offset : offset + width * 10].reshape(10, width),
                np.repeat(np.arange(4, 14)[:, None], width, axis=1),
            )
            offset += width * 10
        history.reset()
        np.testing.assert_array_equal(history.append(sample(42)), np.full(840, 42))

    def test_rejected_sample_does_not_partially_advance_history(self):
        history, control = History(), History()
        history.append(sample(1))
        control.append(sample(1))
        # The final term fails after earlier terms have already been inspected.
        for bad_value in (float("nan"), float("inf"), 1e100):
            values = sample(2)
            values["gravity_dir"][0] = bad_value
            with self.assertRaises(ValueError):
                history.append(values)
        np.testing.assert_array_equal(history.append(sample(3)), control.append(sample(3)))

    def test_g1_future_positions_precede_all_velocities(self):
        q = np.arange(260).reshape(10, 26)
        dq = q + 1000
        identity = np.tile([1, 0, 0, 0], (10, 1))
        actual = command_input(q, dq, identity, [1, 0, 0, 0])
        self.assertEqual(actual.shape, (580,))
        np.testing.assert_array_equal(actual[:260], q.ravel())
        np.testing.assert_array_equal(actual[260:520], dq.ravel())
        np.testing.assert_array_equal(actual[520:], np.tile([1, 0, 0, 1, 0, 0], 10))

    def test_teleop_points_use_full_reference_frame(self):
        # Pelvis rolled 90 degrees: world +Z maps to local +Y.
        quat = np.array([2**-0.5, 2**-0.5, 0, 0])
        root = np.array([3, 4, 5])
        points = np.tile(root + [0, 0, 1], (3, 1))
        q = np.tile(np.arange(26), (10, 1))
        actual = teleop_input(q, q + 100, root, quat, points, np.tile(quat, (3, 1)), quat)
        self.assertEqual(actual.shape, (267,))
        expected_lower = [0, 3, 6, 11, 16, 20, 1, 4, 7, 12, 17, 21]
        np.testing.assert_array_equal(actual[6:126], np.tile(expected_lower, 10))
        np.testing.assert_array_equal(actual[126:246], np.tile(np.array(expected_lower) + 100, 10))
        np.testing.assert_allclose(actual[246:255], np.tile([0, 1, 0], 3), atol=1e-7)
        np.testing.assert_allclose(actual[255:], np.tile([1, 0, 0, 0], 3), atol=1e-7)

    def test_smpl_wrist_indices_and_output_layout(self):
        actual = smpl_input(
            np.zeros((10, 24, 3)),
            np.zeros((10, 72)),
            np.tile(np.arange(26), (10, 1)),
            [1, 0, 0, 0],
        )
        self.assertEqual(actual.shape, (800,))
        np.testing.assert_array_equal(actual[:720], np.zeros(720))
        np.testing.assert_array_equal(actual[780:], np.tile([24, 25], 10))

    def test_invalid_shapes_quaternions_and_float32_overflow_are_rejected(self):
        q = np.zeros((10, 26))
        identity = np.tile([1, 0, 0, 0], (10, 1))
        for bad in ([0, 0, 0, 0], [float("nan"), 0, 0, 0], [1, 0, 0]):
            with self.assertRaises(ValueError):
                rotation(bad)
        # Pitch/roll upside down has no defined projected heading.
        with self.assertRaises(ValueError):
            command_input(q, q, identity, [0, 1, 0, 0])
        with self.assertRaises(ValueError):
            command_input(q.T, q, identity, [1, 0, 0, 0])
        with self.assertRaises(ValueError):
            command_input(np.full((10, 26), 1e100), q, identity, [1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
