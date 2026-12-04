#pragma once

#include <span>
#include <bit>
#include <charconv>
#include <cstdint>
#include <string_view>
#include "robot_parameters.hpp"
#include "policy_parameters.hpp"

inline bool parse_r1_head_angle(std::string_view text, double limit, double& angle) {
  const auto result = std::from_chars(text.data(), text.data() + text.size(), angle);
  // Bit check remains valid under the deployment target's -ffast-math.
  const bool finite = (std::bit_cast<uint64_t>(angle) & 0x7ff0000000000000ULL)
                      != 0x7ff0000000000000ULL;
  return result.ec == std::errc{} && result.ptr == text.data() + text.size()
         && finite && angle >= -limit && angle <= limit;
}

inline void hold_r1_head_neutral(MotorCommand& command,
                                 std::span<double, G1_NUM_MOTOR> last_action,
                                 const std::array<double, 2>& target = {0.0, 0.0}) {
#if defined(DEPLOY_ROBOT_R1)
  for (int j = 0; j < 2; ++j) {
    const int motor = j == 0 ? HeadPitch : HeadYaw;
    command.q_target.at(motor) = static_cast<float>(target[j]);
    command.dq_target.at(motor) = 0.0f;
    command.tau_ff.at(motor) = 0.0f;
    last_action[isaaclab_to_mujoco[motor]] =
        (target[j] - default_angles[motor]) / g1_action_scale[motor];
  }
#endif
}
