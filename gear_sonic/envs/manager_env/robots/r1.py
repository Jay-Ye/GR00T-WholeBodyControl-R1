# Unitree R1 (26 DOF) robot configuration.
# Actuator gains, armature, effort limits and the default pose follow Unitree's own RL
# config for the R1 (unitree_rl_mjlab, src/assets/robots/unitree_r1/r1_constants.py).
# Velocity limits and the head joints' effort limit come from the R1 URDF.

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils

ASSET_DIR = "gear_sonic/data/assets"

# Unitree uses one reflected-inertia value for every R1 joint.
ARMATURE_R1 = 0.01

R1_ISAACLAB_JOINTS = [
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_roll_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_yaw_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "head_pitch_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_knee_link",
    "right_knee_link",
    "head_yaw_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
]
R1_ISAACLAB_TO_MUJOCO_DOF = [
    0,
    3,
    6,
    11,
    16,
    20,
    1,
    4,
    7,
    12,
    17,
    21,
    2,
    5,
    9,
    14,
    18,
    22,
    24,
    10,
    15,
    19,
    23,
    25,
    8,
    13,
]
R1_MUJOCO_TO_ISAACLAB_DOF = [
    0,
    6,
    12,
    1,
    7,
    13,
    2,
    8,
    24,
    14,
    19,
    3,
    9,
    25,
    15,
    20,
    4,
    10,
    16,
    21,
    5,
    11,
    17,
    22,
    18,
    23,
]
R1_ISAACLAB_TO_MUJOCO_BODY = [
    0,
    1,
    4,
    7,
    12,
    17,
    21,
    2,
    5,
    8,
    13,
    18,
    22,
    3,
    6,
    10,
    15,
    19,
    23,
    25,
    11,
    16,
    20,
    24,
    26,
    9,
    14,
]
R1_MUJOCO_TO_ISAACLAB_BODY = [
    0,
    1,
    7,
    13,
    2,
    8,
    14,
    3,
    9,
    25,
    15,
    20,
    4,
    10,
    26,
    16,
    21,
    5,
    11,
    17,
    22,
    6,
    12,
    18,
    23,
    19,
    24,
]

R1_ISAACLAB_TO_MUJOCO_MAPPING = {
    "isaaclab_joints": R1_ISAACLAB_JOINTS,
    "isaaclab_to_mujoco_dof": R1_ISAACLAB_TO_MUJOCO_DOF,
    "mujoco_to_isaaclab_dof": R1_MUJOCO_TO_ISAACLAB_DOF,
    "isaaclab_to_mujoco_body": R1_ISAACLAB_TO_MUJOCO_BODY,
    "mujoco_to_isaaclab_body": R1_MUJOCO_TO_ISAACLAB_BODY,
}


# R1 Robot Configuration
R1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/robot_description/urdf/r1/r1.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.35,
            ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim=60.0,
            velocity_limit_sim=18.8,
            stiffness=100.0,
            damping=2.0,
            armature=ARMATURE_R1,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=30.0,
            stiffness=40.0,
            damping=2.0,
            armature=ARMATURE_R1,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_roll_joint", "waist_yaw_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=18.8,
            stiffness=100.0,
            damping=2.0,
            armature=ARMATURE_R1,
        ),
        "shoulders": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=18.8,
            stiffness=40.0,
            damping=2.0,
            armature=ARMATURE_R1,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
            ],
            effort_limit_sim=33.0,
            velocity_limit_sim=33.4,
            stiffness=20.0,
            damping=1.0,
            armature=ARMATURE_R1,
        ),
        # Not part of Unitree's RL config (their policy leaves the head fixed); these reuse
        # the gains of the other 33 Nm joints.
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_pitch_joint", "head_yaw_joint"],
            effort_limit_sim=33.0,
            velocity_limit_sim=33.4,
            stiffness=20.0,
            damping=1.0,
            armature=ARMATURE_R1,
        ),
    },
)

# R1 Action Scale
R1_ACTION_SCALE = {}
for a in R1_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = dict.fromkeys(names, e)
    if not isinstance(s, dict):
        s = dict.fromkeys(names, s)
    for n in names:
        if n in e and n in s and s[n]:
            R1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
