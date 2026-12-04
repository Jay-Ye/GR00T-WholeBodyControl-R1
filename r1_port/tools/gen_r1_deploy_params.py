#!/usr/bin/env python3
"""Generate the R1 parameter headers for gear_sonic_deploy from the training-side robot definition.

Reads (no Isaac Sim needed):
  * gear_sonic/envs/manager_env/robots/r1.py      joint/body orders, IsaacLab<->MuJoCo tables, gains, default pose
  * gear_sonic/data/assets/robot_description/mjcf/r1.xml   MuJoCo joint order (= Unitree motor order)
Writes:
  * gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robots/r1_robot_parameters.hpp
  * gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robots/r1_policy_parameters.hpp

Hardware motor numbering and the LowCmd/LowState slot map come from Unitree's own
unitree_sdk2/example/r1/low_level/r1_ankle_swing_example.cpp (R1JointIndex, joint_idx_in_idl),
cross-checked against unitree_mujoco/unitree_robots/r1/R1_C++.xml (actuator order).
Run from the repository root:  python3 r1_port/tools/gen_r1_deploy_params.py
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R1_PY = ROOT / "gear_sonic/envs/manager_env/robots/r1.py"
R1_XML = ROOT / "gear_sonic/data/assets/robot_description/mjcf/r1.xml"
OUT_DIR = ROOT / "gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robots"

# Unitree R1 motor order (R1JointIndex) and its slot in the 35-entry hg LowCmd/LowState arrays.
# Source: unitree_sdk2 example/r1/low_level/r1_ankle_swing_example.cpp (joint_idx_in_idl).
UNITREE_MOTOR_ORDER = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
    "head_pitch_joint", "head_yaw_joint",
]
JOINT_IDX_IN_IDL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19,
                    22, 23, 24, 25, 26, 29, 30]
# The 14 bodies carried by the deploy reference-motion format, same semantic order as G1's
# [0 4 10 18 5 11 19 9 16 22 28 17 23 29] (pelvis, L hip roll, L knee, L ankle roll, R ..., chest,
# L shoulder roll, L elbow, L wrist, R ...).
DEPLOY_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "waist_yaw_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link",
]


def read_r1_py():
    tree = ast.parse(R1_PY.read_text())
    lists = {}
    actuators = []
    init_joint_pos = {}
    consts = {}
    for node in tree.body:  # module-level scalar constants such as ARMATURE_R1
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant):
            consts[node.targets[0].id] = node.value.value

    def literal(value):
        if isinstance(value, ast.Name):
            return consts[value.id]
        return ast.literal_eval(value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id.startswith("R1_") and isinstance(node.value, ast.List):
                lists[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ImplicitActuatorCfg":
            kw = {k.arg: literal(k.value) for k in node.keywords}
            actuators.append(kw)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "InitialStateCfg":
            for k in node.keywords:
                if k.arg == "joint_pos":
                    init_joint_pos = ast.literal_eval(k.value)
    return lists, actuators, init_joint_pos


def mjcf_joint_order():
    xml = R1_XML.read_text()
    names = []
    for tag in re.findall(r"<joint\b[^>]*>", xml):
        if 'type="free"' in tag:
            continue  # floating base
        names.append(re.search(r'\bname="([^"]+)"', tag).group(1))
    return names


def match_first(patterns_by_group, joint):
    for group in patterns_by_group:
        for pat in group["joint_names_expr"]:
            if re.fullmatch(pat, joint):
                return group
    raise KeyError(joint)


def cpp_list(values, fmt="{}"):
    return ", ".join(fmt.format(v) for v in values)


def main():
    lists, actuators, init_joint_pos = read_r1_py()
    bodies_il = lists["R1_ISAACLAB_JOINTS"]            # 27 bodies, IsaacLab order (pelvis first)
    joints_il = [b.replace("_link", "_joint") for b in bodies_il[1:]]
    joints_mj = mjcf_joint_order()
    assert joints_mj == UNITREE_MOTOR_ORDER, "MJCF joint order differs from Unitree's R1 motor order"
    n = len(joints_mj)
    assert n == 26 and sorted(joints_il) == sorted(joints_mj)

    # isaaclab_to_mujoco[m] = IsaacLab index of MuJoCo joint m ; mujoco_to_isaaclab[i] = MuJoCo index of IsaacLab joint i
    il_index = {j: i for i, j in enumerate(joints_il)}
    mj_index = {j: i for i, j in enumerate(joints_mj)}
    isaaclab_to_mujoco = [il_index[j] for j in joints_mj]
    mujoco_to_isaaclab = [mj_index[j] for j in joints_il]
    assert isaaclab_to_mujoco == lists["R1_ISAACLAB_TO_MUJOCO_DOF"], "mismatch with r1.py R1_ISAACLAB_TO_MUJOCO_DOF"
    assert mujoco_to_isaaclab == lists["R1_MUJOCO_TO_ISAACLAB_DOF"], "mismatch with r1.py R1_MUJOCO_TO_ISAACLAB_DOF"

    body_il_index = {b: i for i, b in enumerate(bodies_il)}
    deploy_body_indexes = [body_il_index[b] for b in DEPLOY_BODIES]
    vr_3point = [body_il_index[b] for b in ("left_wrist_roll_link", "right_wrist_roll_link", "waist_yaw_link")]
    vr_5point = [body_il_index[b] for b in ("left_wrist_roll_link", "right_wrist_roll_link", "pelvis",
                                           "left_ankle_roll_link", "right_ankle_roll_link")]

    lower_mj = list(range(12))                                   # first 12 MuJoCo joints are the legs
    assert all(("hip" in joints_mj[i] or "knee" in joints_mj[i] or "ankle" in joints_mj[i]) for i in lower_mj)
    upper_mj = list(range(12, n))
    wrist_mj = [i for i, j in enumerate(joints_mj) if "wrist" in j]

    def group(mj_ids):
        il_ids_mj_order = [isaaclab_to_mujoco[m] for m in mj_ids]
        il_sorted = sorted(il_ids_mj_order)
        return {
            "mujoco_order_in_isaaclab_index": il_ids_mj_order,
            "mujoco_order_in_mujoco_index": mj_ids,
            "isaaclab_order_in_isaaclab_index": il_sorted,
            "isaaclab_order_in_mujoco_index": [mujoco_to_isaaclab[i] for i in il_sorted],
        }

    lower, upper, wrist = group(lower_mj), group(upper_mj), group(wrist_mj)

    kps, kds, effort, scale, default = [], [], [], [], []
    for j in joints_mj:
        a = match_first(actuators, j)
        kps.append(float(a["stiffness"])); kds.append(float(a["damping"])); effort.append(float(a["effort_limit_sim"]))
        scale.append(0.25 * float(a["effort_limit_sim"]) / float(a["stiffness"]))
        d = 0.0
        for pat, val in init_joint_pos.items():
            if re.fullmatch(pat, j):
                d = float(val)
                break
        default.append(d)

    hw_names, hw_names_spaced = [], []
    for j in joints_mj:
        parts = [p.capitalize() for p in j.replace("_joint", "").split("_")]
        hw_names.append("".join(parts))
        hw_names_spaced.append(" ".join(parts))

    gen_note = ("// GENERATED by r1_port/tools/gen_r1_deploy_params.py from robots/r1.py and mjcf/r1.xml.\n"
                "// Do not edit by hand; re-run the generator and commit both.\n")

    robot_hpp = f"""{gen_note}/**
 * @file r1_robot_parameters.hpp
 * @brief Hardware-level constants for the Unitree R1 (26 DOF: 12 leg, 2 waist, 2x5 arm, 2 head).
 *
 * Motor order (index 0..25) is Unitree's R1JointIndex, which is identical to the URDF/MuJoCo
 * joint order of gear_sonic's r1.xml.  The robot's hg LowCmd_/LowState_ messages keep the
 * G1-style 35-slot motor arrays; R1 motors live in slots {{0..13, 15..19, 22..26, 29, 30}}
 * (slots 14, 20, 21, 27, 28 are the waist-pitch / wrist-pitch / wrist-yaw joints the R1
 * does not have).  Source: unitree_sdk2 example/r1/low_level/r1_ankle_swing_example.cpp.
 */
#ifndef R1_ROBOT_PARAMETERS_HPP
#define R1_ROBOT_PARAMETERS_HPP

#include <array>
#include <string>

static const std::string HG_CMD_TOPIC = "rt/lowcmd";
static const std::string HG_IMU_TORSO = "rt/secondary_imu";
static const std::string HG_STATE_TOPIC = "rt/lowstate";

/// Robot identifier used in logs.
constexpr const char* ROBOT_NAME = "r1";

/// Number of actuated joints.  The symbol keeps its G1 name because the shared deploy code
/// (observation registry, state logger, output handlers) uses it as "the robot's motor count".
const int G1_NUM_MOTOR = {n};

/// Slot of each motor (motor order) inside LowCmd_::motor_cmd / LowState_::motor_state.
const std::array<int, {n}> motor_idl_index = {{{cpp_list(JOINT_IDX_IN_IDL)}}};
/// Size of the hg IDL motor arrays.
constexpr int NUM_IDL_MOTOR_SLOTS = 35;

/// The R1 ships without Dex3 hands: hand DDS channels are not created.
constexpr bool kHasDex3Hands = false;
/// Do not stop the control loop when rt/secondary_imu is absent (not confirmed on the R1).
constexpr bool kRequireTorsoImu = false;

/// Motor names in motor (hardware) order (console / text-to-speech).
static const char* const kMotorNamesHw[{n}] = {{
{chr(10).join(f'    "{nm}",  // {i}' for i, nm in enumerate(hw_names_spaced))}
}};

/// Symbolic motor indices (motor order, NOT IDL slots).
enum R1JointIndex {{
{chr(10).join(f'  {nm} = {i},' for i, nm in enumerate(hw_names))}
}};

/// Per-joint motor command, indexed by motor order.
struct MotorCommand {{
    std::array<float, G1_NUM_MOTOR> q_target = {{}};
    std::array<float, G1_NUM_MOTOR> dq_target = {{}};
    std::array<float, G1_NUM_MOTOR> kp = {{}};
    std::array<float, G1_NUM_MOTOR> kd = {{}};
    std::array<float, G1_NUM_MOTOR> tau_ff = {{}};
}};

#endif  // R1_ROBOT_PARAMETERS_HPP
"""

    def vec(name, values):
        return f"const std::vector<int> {name} = {{{cpp_list(values)}}};"

    def arr(name, values, typ, fmt, comments):
        rows = "\n".join(f"    {fmt.format(v)},  // {c}" for v, c in zip(values, comments))
        return f"const std::array<{typ}, {n}> {name} = {{\n{rows}\n}};"

    policy_hpp = f"""{gen_note}/**
 * @file r1_policy_parameters.hpp
 * @brief Joint orderings, PD gains, action scales and default pose for the R1 SONIC policy.
 *
 * Values mirror gear_sonic/envs/manager_env/robots/r1.py (Unitree's R1 RL configuration:
 * armature 0.01, stiffness 100/40/20, damping 2/1; head joints use the 33 Nm arm gains).
 * "MuJoCo order" == motor order; "IsaacLab order" is the training/policy order.
 */
#ifndef R1_POLICY_PARAMETERS_HPP
#define R1_POLICY_PARAMETERS_HPP

#include <array>
#include <vector>

const double ONE_DEGREE = 0.0174533;

constexpr int NUM_LOWER_BODY_JOINTS = {len(lower_mj)};
constexpr int NUM_UPPER_BODY_JOINTS = {len(upper_mj)};
constexpr int NUM_WRIST_JOINTS = {len(wrist_mj)};

// IsaacLab body indices: left wrist, right wrist, pelvis, left ankle, right ankle
const std::array<int, 5> vr_5point_index = {{{cpp_list(vr_5point)}}};
// IsaacLab body indices: left wrist, right wrist, chest (waist_yaw_link)
const std::array<int, 3> vr_3point_index = {{{cpp_list(vr_3point)}}};
// IsaacLab body indices of the 14 bodies stored in deploy reference motions (metadata.txt)
const std::array<int, 14> deploy_body_indexes = {{{cpp_list(deploy_body_indexes)}}};

// Upper body (waist, arms, head)
{vec("upper_body_joint_mujoco_order_in_isaaclab_index", upper["mujoco_order_in_isaaclab_index"])}
{vec("upper_body_joint_mujoco_order_in_mujoco_index", upper["mujoco_order_in_mujoco_index"])}
{vec("upper_body_joint_isaaclab_order_in_isaaclab_index", upper["isaaclab_order_in_isaaclab_index"])}
{vec("upper_body_joint_isaaclab_order_in_mujoco_index", upper["isaaclab_order_in_mujoco_index"])}

// Wrists (one roll joint per arm)
{vec("wrist_joint_mujoco_order_in_isaaclab_index", wrist["mujoco_order_in_isaaclab_index"])}
{vec("wrist_joint_mujoco_order_in_mujoco_index", wrist["mujoco_order_in_mujoco_index"])}
{vec("wrist_joint_isaaclab_order_in_isaaclab_index", wrist["isaaclab_order_in_isaaclab_index"])}
{vec("wrist_joint_isaaclab_order_in_mujoco_index", wrist["isaaclab_order_in_mujoco_index"])}

// Lower body (legs)
{vec("lower_body_joint_mujoco_order_in_isaaclab_index", lower["mujoco_order_in_isaaclab_index"])}
{vec("lower_body_joint_mujoco_order_in_mujoco_index", lower["mujoco_order_in_mujoco_index"])}
{vec("lower_body_joint_isaaclab_order_in_isaaclab_index", lower["isaaclab_order_in_isaaclab_index"])}
{vec("lower_body_joint_isaaclab_order_in_mujoco_index", lower["isaaclab_order_in_mujoco_index"])}

// isaaclab_to_mujoco[m] = IsaacLab index of MuJoCo/motor joint m
const std::array<int, {n}> isaaclab_to_mujoco = {{{cpp_list(isaaclab_to_mujoco)}}};
// mujoco_to_isaaclab[i] = MuJoCo/motor index of IsaacLab joint i
const std::array<int, {n}> mujoco_to_isaaclab = {{{cpp_list(mujoco_to_isaaclab)}}};

// action_scale = 0.25 * effort_limit / stiffness (motor order)
{arr("g1_action_scale", scale, "double", "{:.6f}", [f"{j}  (effort {e:g} Nm / kp {k:g})" for j, e, k in zip(joints_mj, effort, kps)])}

// PD gains (motor order)
{arr("kps", kps, "float", "{:.1f}f", joints_mj)}

{arr("kds", kds, "float", "{:.1f}f", joints_mj)}

// Default standing pose (motor order), from R1_CFG.init_state
{arr("default_angles", default, "double", "{:.3f}", joints_mj)}

#endif  // R1_POLICY_PARAMETERS_HPP
"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "r1_robot_parameters.hpp").write_text(robot_hpp)
    (OUT_DIR / "r1_policy_parameters.hpp").write_text(policy_hpp)
    print("deploy_body_indexes:", deploy_body_indexes)
    print("vr_3point:", vr_3point, "vr_5point:", vr_5point)
    print("wrote", OUT_DIR / "r1_robot_parameters.hpp", "and r1_policy_parameters.hpp")


if __name__ == "__main__":
    main()
