import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

from gear_sonic.utils.motion_lib.augmentation import augment_hinge_poses

ROOT = Path(__file__).resolve().parents[2]


class WristAugmentationTests(unittest.TestCase):
    def test_r1_and_g1_augmentation_is_confined_to_legal_wrist_axes(self):
        for name, expected_count in [("r1.xml", 2), ("g1_29dof_rev_1_0.xml", 6)]:
            with self.subTest(robot=name):
                world = (
                    ET.parse(ROOT / "gear_sonic/data/assets/robot_description/mjcf" / name)
                    .getroot()
                    .find("worldbody")
                )
                joints = [j for j in world.iter("joint") if j.get("type") != "free"]
                indices = [i for i, j in enumerate(joints) if "_wrist_" in j.get("name", "")]
                self.assertEqual(len(indices), expected_count)
                axes = torch.tensor([[float(v) for v in j.get("axis").split()] for j in joints])
                limits = torch.tensor([[float(v) for v in j.get("range").split()] for j in joints])
                pose = torch.zeros(128, len(joints) + 1, 3)
                before = pose.clone()
                torch.manual_seed(42)
                augment_hinge_poses(pose, indices, axes, limits, std=100.0)
                untouched = [i for i in range(len(joints) + 1) if i not in [j + 1 for j in indices]]
                torch.testing.assert_close(pose[:, untouched], before[:, untouched])
                wrist = pose[:, [i + 1 for i in indices]]
                angles = (wrist * axes[indices]).sum(-1)
                torch.testing.assert_close(wrist, angles[..., None] * axes[indices])
                self.assertTrue(torch.all(angles >= limits[indices, 0]))
                self.assertTrue(torch.all(angles <= limits[indices, 1]))
                self.assertGreater(torch.count_nonzero(wrist).item(), 0)

    def test_no_wrists_is_a_noop(self):
        pose = torch.randn(8, 4, 3)
        before = pose.clone()
        augment_hinge_poses(pose, [], torch.zeros(3, 3), torch.zeros(3, 2), 0.1)
        torch.testing.assert_close(pose, before)


if __name__ == "__main__":
    unittest.main()
