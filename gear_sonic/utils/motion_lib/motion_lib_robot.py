from gear_sonic.utils.motion_lib.motion_lib_base import MotionLibBase
from gear_sonic.utils.motion_lib.torch_humanoid_batch import Humanoid_Batch


class MotionLibRobot(MotionLibBase):
    def __init__(self, motion_lib_cfg, num_envs, device):
        super().__init__(motion_lib_cfg=motion_lib_cfg, num_envs=num_envs, device=device)
        self.mesh_parsers = Humanoid_Batch(motion_lib_cfg)
        # Augmentation operates on pose_aa in MJCF body order, before the
        # resulting DOFs are reordered to IsaacLab. G1's fixed six-wrist index
        # list is invalid for R1 (two wrist joints) and other embodiments.
        self.wrist_mujoco_dof_indices = [
            self.mesh_parsers.body_names.index(body) - 1
            for body, joint in self.mesh_parsers.mjcf_data["body_to_joint"].items()
            if joint and "_wrist_" in joint
        ]
        return
