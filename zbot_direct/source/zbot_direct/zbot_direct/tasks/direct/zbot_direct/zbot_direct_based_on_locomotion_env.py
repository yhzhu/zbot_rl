# # Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# # All rights reserved.
# #
# # SPDX-License-Identifier: BSD-3-Clause

# from __future__ import annotations

# import math
# import gymnasium as gym
# import torch
# import isaaclab.sim as sim_utils
# import isaaclab.utils.math as math_utils

# from collections.abc import Sequence
# from isaaclab.assets import Articulation
# from isaaclab.envs import DirectRLEnv
# from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
# from isaaclab.utils.math import sample_uniform
# from isaaclab.sensors import ContactSensor, RayCaster



# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# from __future__ import annotations

# from isaaclab_assets.robots.ant import ANT_CFG

# import isaaclab.sim as sim_utils
# from isaaclab.assets import ArticulationCfg
# from isaaclab.envs import DirectRLEnvCfg
# from isaaclab.scene import InteractiveSceneCfg
# from isaaclab.sim import SimulationCfg
# from isaaclab.terrains import TerrainImporterCfg
# from isaaclab.utils import configclass

import torch
import isaacsim.core.utils.torch as torch_utils
from isaacsim.core.utils.torch.rotations import compute_heading_and_up, compute_rot, quat_conjugate
from isaaclab_tasks.direct.locomotion.locomotion_env import LocomotionEnv
from .zbot_direct_based_on_locomotion_env_cfg import ZbotDirectEnvCfg
# from .zbot_direct_env_cfg import ZbotDirectEnvCfg

# @configclass
# class ZbotDirectEnvCfg(DirectRLEnvCfg):
#     # env
#     episode_length_s = 15.0
#     decimation = 2
#     action_scale = 0.5
#     action_space = 8
#     observation_space = 36
#     state_space = 0

#     # simulation
#     sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)
#     terrain = TerrainImporterCfg(
#         prim_path="/World/ground",
#         terrain_type="plane",
#         collision_group=-1,
#         physics_material=sim_utils.RigidBodyMaterialCfg(
#             friction_combine_mode="average",
#             restitution_combine_mode="average",
#             static_friction=1.0,
#             dynamic_friction=1.0,
#             restitution=0.0,
#         ),
#         debug_vis=False,
#     )

#     # scene
#     scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

#     # robot
#     robot: ArticulationCfg = ANT_CFG.replace(prim_path="/World/envs/env_.*/Robot")
#     joint_gears: list = [15, 15, 15, 15, 15, 15, 15, 15]

#     heading_weight: float = 0.5
#     up_weight: float = 0.1

#     energy_cost_scale: float = 0.05
#     actions_cost_scale: float = 0.005
#     alive_reward_scale: float = 0.5
#     dof_vel_scale: float = 0.2

#     death_cost: float = -2.0
#     termination_height: float = 0.31

#     angular_velocity_scale: float = 1.0
#     contact_force_scale: float = 0.1


class ZbotDirectEnv(LocomotionEnv):
    cfg: ZbotDirectEnvCfg

    def __init__(self, cfg: ZbotDirectEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.base_body_idx = self.robot.find_bodies("base")[0]
        self.feet_body_idx = self.robot.find_bodies("foot.*")[0]

#     def _compute_intermediate_values(self):
#         self.torso_position, self.torso_rotation = self.robot.data.body_pos_w[:, self.base_body_idx].squeeze(), self.robot.data.body_quat_w[:, self.base_body_idx].squeeze()
#         self.velocity, self.ang_velocity = self.robot.data.body_lin_vel_w[:, self.base_body_idx].squeeze(), self.robot.data.body_ang_vel_w[:, self.base_body_idx].squeeze()
#         self.dof_pos, self.dof_vel = self.robot.data.joint_pos, self.robot.data.joint_vel

#         (
#             self.up_proj,
#             self.heading_proj,
#             self.up_vec,
#             self.heading_vec,
#             self.vel_loc,
#             self.angvel_loc,
#             self.roll,
#             self.pitch,
#             self.yaw,
#             self.angle_to_target,
#             self.dof_pos_scaled,
#             self.prev_potentials,
#             self.potentials,
#         ) = compute_intermediate_values(
#             self.targets,
#             self.torso_position,
#             self.torso_rotation,
#             self.velocity,
#             self.ang_velocity,
#             self.dof_pos,
#             self.robot.data.soft_joint_pos_limits[0, :, 0],
#             self.robot.data.soft_joint_pos_limits[0, :, 1],
#             self.inv_start_rot,
#             self.basis_vec0,
#             self.basis_vec1,
#             self.potentials,
#             self.prev_potentials,
#             self.cfg.sim.dt,
#         )

#     def _apply_action(self):
#         forces = 0*self.action_scale * self.joint_gears * self.actions
#         self.robot.set_joint_effort_target(forces, joint_ids=self._joint_dof_idx)

# @torch.jit.script
# def compute_intermediate_values(
#     targets: torch.Tensor,
#     torso_position: torch.Tensor,
#     torso_rotation: torch.Tensor,
#     velocity: torch.Tensor,
#     ang_velocity: torch.Tensor,
#     dof_pos: torch.Tensor,
#     dof_lower_limits: torch.Tensor,
#     dof_upper_limits: torch.Tensor,
#     inv_start_rot: torch.Tensor,
#     basis_vec0: torch.Tensor,
#     basis_vec1: torch.Tensor,
#     potentials: torch.Tensor,
#     prev_potentials: torch.Tensor,
#     dt: float,
# ):
#     to_target = targets - torso_position
#     to_target[:, 2] = 0.0

#     torso_quat, up_proj, heading_proj, up_vec, heading_vec = compute_heading_and_up(
#         torso_rotation, inv_start_rot, to_target, basis_vec0, basis_vec1, 2
#     )

#     vel_loc, angvel_loc, roll, pitch, yaw, angle_to_target = compute_rot(
#         torso_quat, velocity, ang_velocity, targets, torso_position
#     )

#     dof_pos_scaled = torch_utils.maths.unscale(dof_pos, dof_lower_limits, dof_upper_limits)

#     to_target = targets - torso_position
#     to_target[:, 2] = 0.0
#     prev_potentials[:] = potentials
#     potentials = -torch.norm(to_target, p=2, dim=-1) / dt

#     return (
#         up_proj,
#         heading_proj,
#         up_vec,
#         heading_vec,
#         vel_loc,
#         angvel_loc,
#         roll,
#         pitch,
#         yaw,
#         angle_to_target,
#         dof_pos_scaled,
#         prev_potentials,
#         potentials,
#     )
# class ZbotDirectEnv(DirectRLEnv):
#     cfg: ZbotDirectEnvCfg

#     def __init__(self, cfg: ZbotDirectEnvCfg, render_mode: str | None = None, **kwargs):
#         super().__init__(cfg, render_mode, **kwargs)

#         # Joint position command (deviation from default joint positions)
#         self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
#         self._previous_actions = torch.zeros(
#             self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
#         )

#         # X/Y linear velocity and yaw angular velocity commands
#         self._commands = torch.zeros(self.num_envs, 3, device=self.device)

#         # # Logging
#         # self._episode_sums = {
#         #     key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
#         #     for key in [
#         #         # "track_lin_vel_xy_exp",
#         #         # "track_ang_vel_z_exp",
#         #         # "lin_vel_z_l2",
#         #         # "ang_vel_xy_l2",
#         #         # "dof_torques_l2",
#         #         # "dof_acc_l2",
#         #         # "action_rate_l2",
#         #         # "feet_air_time",
#         #         # "undesired_contacts",
#         #         # "flat_orientation_l2",
#         #         "base_vel_forward",
#         #         "feet_downward",
#         #     ]
#         # }
#         # Get specific body indices
#         self._base_id, _ = self._contact_sensor.find_bodies("base")
#         self._feet_ids, _ = self._contact_sensor.find_bodies("foot.*")
#         self._undesired_contact_body_ids, _ = self._contact_sensor.find_bodies("a.*|b.*")
#         self.base_body_idx = self._robot.find_bodies("base")[0]
#         self.feet_body_idx = self._robot.find_bodies("foot.*")[0]
#         self.feet_contact_forces_last = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float)
#         self.feet_down_pos_last = torch.zeros((self.num_envs, 2, 2), device=self.device, dtype=torch.float)
#         self.feet_step_length = torch.zeros((self.num_envs,2),device=self.device)
#         # self.base_lin_vel_forward_b = torch.zeros(self.num_envs, 1, device=self.device)
#         # self.base_lin_vel_side_b = torch.zeros(self.num_envs, 1, device=self.device)
#         # self.base_ang_vel_b = torch.zeros(self.num_envs, 1, device=self.device)
#         # self.base_projected_gravity_b = torch.zeros(self.num_envs, 3, device=self.device)
#         # self.base_dir_forward_b = torch.zeros(self.num_envs, 3, device=self.device)
#         self.base_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
#         self.joint_speed_limit = (0.1+0.9*torch.pi*torch.rand(self.num_envs, 1, device=self.device))
#         self.p_delta = self._robot.data.default_joint_pos.clone()
#         self.reward_scales = cfg.reward_cfg["reward_scales"]
#         # print('************************************************************ self.reward_scales = ', cfg.reward_cfg, cfg.reward_cfg["reward_scales"])
#         # prepare reward functions and multiply reward scales by dt
#         self.reward_functions, self._episode_sums = dict(), dict()
#         for name in self.reward_scales.keys():
#             self.reward_scales[name] *= self.step_dt
#             self.reward_functions[name] = getattr(self, "_reward_" + name)
#             self._episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float)

#         # print('some indiex : ', self.base_body_idx, self.feet_body_idx, self.p_delta.shape,self.p_delta[0])

#     def _setup_scene(self):
#         self._robot = Articulation(self.cfg.robot)
#         self.scene.articulations["robot"] = self._robot
#         self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
#         self.scene.sensors["contact_sensor"] = self._contact_sensor
#         # if isinstance(self.cfg, AnymalCRoughEnvCfg):
#         #     # we add a height scanner for perceptive locomotion
#         #     self._height_scanner = RayCaster(self.cfg.height_scanner)
#         #     self.scene.sensors["height_scanner"] = self._height_scanner
#         self.cfg.terrain.num_envs = self.scene.cfg.num_envs
#         self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
#         self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
#         # clone and replicate
#         self.scene.clone_environments(copy_from_source=False)
#         # add lights
#         light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
#         light_cfg.func("/World/Light", light_cfg)

#     def _pre_physics_step(self, actions: torch.Tensor):
#         self._actions = torch.tanh(actions.clone())
#         # print(torch.max(self._actions,dim=0),torch.min(self._actions,dim=0))
#         # self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos
#         self.p_delta += torch.pi*self.joint_speed_limit * self.cfg.action_scale * self._actions * self.step_dt
#         self._processed_actions =  self.p_delta

#     def _apply_action(self):
#         self._robot.set_joint_position_target(self._processed_actions)

#     # def _compute_intermediate_values(self):
#     #     self.torso_position, self.torso_rotation = self.robot.data.root_pos_w, self.robot.data.root_quat_w
#     #     self.velocity, self.ang_velocity = self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w
#     #     self.dof_pos, self.dof_vel = self.robot.data.joint_pos, self.robot.data.joint_vel

#     #     (
#     #         self.base_lin_vel_forward_b,
#     #         self.base_lin_vel_side_b,
#     #         self.base_ang_vel_b,
#     #         self.base_projected_gravity_b,
#     #     ) = compute_intermediate_values(
#     #         self._robot.data.body_quat_w,
#     #         self._robot.data.GRAVITY_VEC_W,
#     #         self.cfg.sim.dt,
#     #     )

#     def _get_observations(self) -> dict:
#         self._previous_actions = self._actions.clone()
#         height_data = None
#         # if isinstance(self.cfg, AnymalCRoughEnvCfg):
#         #     height_data = (
#         #         self._height_scanner.data.pos_w[:, 2].unsqueeze(1) - self._height_scanner.data.ray_hits_w[..., 2] - 0.5
#         #     ).clip(-1.0, 1.0)
#         self.base_pos_w = self._robot.data.body_pos_w[:, self.base_body_idx]
#         self.base_quat_w = self._robot.data.body_quat_w[:, self.base_body_idx]
#         self.feet_quat_w = self._robot.data.body_quat_w[:, self.feet_body_idx]
#         self.feet_pos_w = self._robot.data.body_pos_w[:,self.feet_body_idx, 0:2]
#         axis_z = torch.tensor([0,0,1], device=self.sim.device, dtype=torch.float32).repeat((self.num_envs, 1))
#         self.base_projected_gravity_b = math_utils.quat_apply_inverse(self.base_quat_w, self._robot.data.GRAVITY_VEC_W)
#         self.base_dir_forward_b = torch.cross(axis_z, self.base_projected_gravity_b)
#         self.base_dir_forward_w = math_utils.quat_apply(self.base_quat_w, self.base_dir_forward_b)
#         self.base_heading_x_err = torch.abs(self.base_dir_forward_w[...,1]).unsqueeze(-1)
#         self.base_dir_side_b = -axis_z
#         self.base_lin_vel_w = self._robot.data.body_lin_vel_w[:, self.base_body_idx, :]
#         base_lin_vel_b = (math_utils.quat_apply_inverse(self.base_quat_w, self.base_lin_vel_w)).squeeze()
#         self.base_lin_vel_forward_b = (torch.sum(( base_lin_vel_b * self.base_dir_forward_b), dim=-1)).unsqueeze(-1)
#         self.base_lin_vel_side_b = (torch.sum(( base_lin_vel_b * self.base_dir_side_b), dim=-1)).unsqueeze(-1)
#         self.base_ang_vel_b = self._robot.data.body_ang_vel_w[:, self.base_body_idx, 2]

#         axis_x_feet = torch.tensor([1,0,0], device=self.sim.device, dtype=torch.float32).repeat((self.num_envs, 2, 1))
#         axis_z_feet = torch.tensor([0,0,1], device=self.sim.device, dtype=torch.float32).repeat((self.num_envs, 2, 1))
#         self.feet_z_w= math_utils.quat_apply(self.feet_quat_w, axis_z_feet)
#         self.feet_x_w = math_utils.quat_apply(self.feet_quat_w, axis_x_feet)
        
#         # print(base_quat_w.shape, feet_quat_w.shape)
#         # print(self._robot.data.body_quat_w[:, :, :])
#         # input()
#         self.feet_x_b = math_utils.quat_apply_inverse(self.base_quat_w.repeat(1,2,1), self.feet_x_w)
#         # self.feet_forward_b = self.feet_x_b*(self.base_dir_forward_b.unsqueeze(1).repeat(1,2,1))
#         # print(base_lin_vel_b.shape,  self.base_dir_forward_b.shape, self.base_lin_vel_forward_b.shape,self.base_ang_vel_b.shape)
#         # print(self.base_projected_gravity_b[0],self.base_dir_forward_b[0], self.base_lin_vel_forward_b[0])
#         self.speed_ratio = float(torch.abs(torch.tanh(5.0*torch.mean(self.base_lin_vel_forward_b,dim=0))))


#         obs = torch.cat(
#             [
#                 tensor
#                 for tensor in (
#                     self.base_ang_vel_b,
#                     self.base_projected_gravity_b,
#                     self.base_heading_x_err,
#                     # self._commands,
#                     self._robot.data.joint_pos - self._robot.data.default_joint_pos,
#                     self._robot.data.joint_vel,
#                     # height_data,
#                     self._actions,
#                     self.joint_speed_limit,
#                 )
#                 if tensor is not None
#             ],
#             dim=-1,
#         )
#         # print(obs.shape)
#         observations = {"policy": obs}
#         return observations

#     def _get_rewards(self) -> torch.Tensor:
#         # # linear velocity tracking
#         # lin_vel_error = torch.sum(torch.square(self._commands[:, :2] - self._robot.data.root_lin_vel_b[:, :2]), dim=1)
#         # lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.25)
#         # # yaw rate tracking
#         # yaw_rate_error = torch.square(self._commands[:, 2] - self._robot.data.root_ang_vel_b[:, 2])
#         # yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)
#         # # z velocity tracking
#         # z_vel_error = torch.square(self._robot.data.root_lin_vel_b[:, 2])
#         # # angular velocity x/y
#         # ang_vel_error = torch.sum(torch.square(self._robot.data.root_ang_vel_b[:, :2]), dim=1)
#         # # joint torques
#         # joint_torques = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
#         # # joint acceleration
#         # joint_accel = torch.sum(torch.square(self._robot.data.joint_acc), dim=1)
#         # # action rate
#         # action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)
#         # # feet air time
#         # first_contact = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._feet_ids]
#         # last_air_time = self._contact_sensor.data.last_air_time[:, self._feet_ids]
#         # air_time = torch.sum((last_air_time - 0.5) * first_contact, dim=1) * (
#         #     torch.norm(self._commands[:, :2], dim=1) > 0.1
#         # )
#         # # undesired contacts
#         # net_contact_forces = self._contact_sensor.data.net_forces_w_history
#         # is_contact = (
#         #     torch.max(torch.norm(net_contact_forces[:, :, self._undesired_contact_body_ids], dim=-1), dim=1)[0] > 1.0
#         # )
#         # contacts = torch.sum(is_contact, dim=1)
#         # # flat orientation
#         # flat_orientation = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)

#         # rewards = {
#         #     "track_lin_vel_xy_exp": lin_vel_error_mapped * self.cfg.lin_vel_reward_scale * self.step_dt,
#         #     "track_ang_vel_z_exp": yaw_rate_error_mapped * self.cfg.yaw_rate_reward_scale * self.step_dt,
#         #     "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
#         #     "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
#         #     "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
#         #     "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
#         #     "action_rate_l2": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
#         #     "feet_air_time": air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
#         #     "undesired_contacts": contacts * self.cfg.undesired_contact_reward_scale * self.step_dt,
#         #     "flat_orientation_l2": flat_orientation * self.cfg.flat_orientation_reward_scale * self.step_dt,
#         # }
#         # base_vel_forward = self.base_lin_vel_forward_b.squeeze()
#         # feet_downward = torch.abs(self.feet_z_dir[:, 0, 2] - 1) + torch.abs(self.feet_z_dir[:, 1, 2] + 1)
#         # print(self.feet_z_dir[0, 0, 2], self.feet_z_dir[0, 1, 2],feet_downward[0])

#         # compute reward
#         reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
#         for name, reward_func in self.reward_functions.items():
#             rew = reward_func() * self.reward_scales[name]
#             reward += rew
#             self._episode_sums[name] += rew
#         terminated_ids = self.reset_terminated.nonzero(as_tuple=False).squeeze(-1)
#         reward[terminated_ids] = -10.0  # vip to Penalize rew when reset

#         # rewards = {
#         #     "base_vel_forward": base_vel_forward * self.cfg.base_vel_forward_scale * self.step_dt,
#         #     "feet_downward": feet_downward * self.cfg.feet_downward_scale * self.step_dt,
#         # }

        
#         # reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
#         # terminated_ids = self.reset_terminated.nonzero(as_tuple=False).squeeze(-1)
#         # reward[terminated_ids] = -10.0
#         # # Logging
#         # for key, value in rewards.items():
#         #     self._episode_sums[key] += value
#         return reward

#     def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
#         # self._compute_intermediate_values()
#         time_out = self.episode_length_buf >= self.max_episode_length - 1
#         net_contact_forces = self._contact_sensor.data.net_forces_w_history
#         self.feet_contact_forces = self._contact_sensor.data.net_forces_w[:, self._feet_ids, 2].squeeze()
#         died = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._base_id], dim=-1), dim=1)[0] > 1.0, dim=1)
#         died_height = (self.base_pos_w[:, :, 2] < self.cfg.termination_height).squeeze()
#         # print(died.shape, died_height.shape)
#         died |= died_height
#         return died, time_out

#     def _reset_idx(self, env_ids: torch.Tensor | None):
#         if env_ids is None or len(env_ids) == self.num_envs:
#             env_ids = self._robot._ALL_INDICES
#         self._robot.reset(env_ids)
#         super()._reset_idx(env_ids)
#         if len(env_ids) == self.num_envs:
#             # Spread out the resets to avoid spikes in training when many environments reset at a similar time
#             self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
#         self._actions[env_ids] = 0.0
#         self._previous_actions[env_ids] = 0.0
#         # Sample new commands
#         self._commands[env_ids] = torch.zeros_like(self._commands[env_ids]).uniform_(-1.0, 1.0)
#         # Reset robot state
#         joint_pos = self._robot.data.default_joint_pos[env_ids]
#         joint_vel = self._robot.data.default_joint_vel[env_ids]
#         default_root_state = self._robot.data.default_root_state[env_ids]
#         default_root_state[:, :3] += self._terrain.env_origins[env_ids]
#         self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
#         self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
#         self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
#         self.p_delta[env_ids] = self._robot.data.default_joint_pos[env_ids]
#         # self._compute_intermediate_values()

#         # Logging
#         extras = dict()
#         for key in self._episode_sums.keys():
#             episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
#             extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
#             self._episode_sums[key][env_ids] = 0.0
        
#         self.extras["log"] = dict()
#         self.extras["log"].update(extras)
#         extras = dict()
#         extras["Episode_Termination/body_contact"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
#         extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
#         self.extras["log"].update(extras)

#     def _reward_base_vel_forward(self):
#         return -torch.tanh(4.0*self.base_lin_vel_forward_b / self.joint_speed_limit).squeeze()

#     def _reward_feet_downward(self):
#         feet_downward = torch.sum(torch.norm(self.feet_z_w[:,:,:2],dim=-1),dim=-1)
#         # print('feet_downward = ', feet_downward[0])
#         return feet_downward

#     def _reward_feet_forward(self):
#         # Reward z axis base linear velocity
#         feet_forward = torch.sum(torch.norm((self.feet_x_b - self.base_dir_forward_b.unsqueeze(1).repeat(1,2,1)),dim=-1),dim=-1)
#         # print('feet_forward = ', feet_forward[0])
#         return feet_forward

#     def _reward_similar_to_default(self):
#         # Penalize joint poses far away from default pose
#         return torch.sum(torch.abs(self._robot.data.joint_pos - self._robot.data.default_joint_pos), dim=1)

#     def _reward_base_heading_x(self):
#         # Penalize joint poses far away from default pose
#         # print(self.speed_ratio.shape,self.base_heading_x_err.shape)
#         # print(self.speed_ratio[0])
#         return self.base_heading_x_err.squeeze()

#     def _reward_base_ang_vel_z(self):
#         # Penalize joint poses far away from default pose
#         # print(self.speed_ratio.shape,self.base_heading_x_err.shape)
#         # print(self.speed_ratio[0])
#         return torch.abs(self.speed_ratio*self.base_ang_vel_b.squeeze())

#     def _reward_undesired_contact(self):
#         net_contact_forces = self._contact_sensor.data.net_forces_w_history
#         is_contact = (
#             torch.max(torch.norm(net_contact_forces[:, :, self._undesired_contact_body_ids], dim=-1), dim=1)[0] > 1.0
#         )
#         contacts = torch.sum(is_contact, dim=1)
#         return contacts

#     def _reward_step_length(self):
#         # Reward z axis base linear velocity
        
#         force_c = 10.0
#         # feet_just_down
#         feet_down_idx = torch.logical_and(
#             (self.feet_contact_forces > force_c), (self.feet_contact_forces_last < force_c)
#         )  # feet_just_down
#         # feet_up_idx = torch.logical_and((feet_contact_force < force_c),(self.feet_contact_force_last > force_c)) # feet_just_up

#         # feet_down_pos = feet_pos

#         # feet_down_time[feet_down_idx] = feet_time[feet_down_idx]
#         # feet_up_time[feet_up_idx] = feet_time[feet_up_idx]

#         # feet_step_frequency[feet_down_idx] = 1.0 / (feet_time[feet_down_idx] - feet_down_time_last[feet_down_idx])
#         self.feet_step_length[feet_down_idx] = torch.norm((self.feet_pos_w - self.feet_down_pos_last), dim=-1).squeeze(
#             -1
#         )[feet_down_idx]

#         expanded_mask = feet_down_idx.unsqueeze(-1).expand_as(self.feet_down_pos_last)
#         self.feet_down_pos_last[expanded_mask] = self.feet_pos_w[expanded_mask]
#         self.feet_contact_forces_last[:] = self.feet_contact_forces  # refresh last
#         # print(self.feet_step_length[0], torch.mean(self.feet_step_length,dim=0))
#         return torch.sum(self.feet_step_length, dim=-1)
# # @torch.jit.script
# # def compute_intermediate_values(
# #     body_quat_w: torch.Tensor,
# #     body_lin_vel_w: torch.Tensor,
# #     body_ang_vel_w: torch.Tensor,
# #     GRAVITY_VEC_W: torch.Tensor,
# #     num_envs: int,
# #     dt: float,
# #     sim_device: int,
# # ):
    
# #     base_quat_w = body_quat_w[:, base_body_idx, :]
# #     feet_quat_w = body_quat_w[:, feet_body_idx, :]
# #     axis_z = torch.tensor([0,0,1], device=sim_device, dtype=torch.float32).repeat((num_envs, 1))
# #     base_projected_gravity_b = math_utils.quat_apply_inverse(base_quat_w, GRAVITY_VEC_W)
# #     base_dir_forward_b = torch.cross(axis_z, base_projected_gravity_b)
# #     base_dir_forward_w = math_utils.quat_apply(base_quat_w, base_dir_forward_b)
# #     base_heading_x_err = torch.abs(base_dir_forward_w[...,1]).unsqueeze(-1)
# #     base_dir_side_b = -axis_z
# #     base_lin_vel_w = body_lin_vel_w[:, base_body_idx, :]
# #     base_lin_vel_b = (math_utils.quat_apply_inverse(base_quat_w, base_lin_vel_w)).squeeze()
# #     base_lin_vel_forward_b = (torch.sum(( base_lin_vel_b * base_dir_forward_b), dim=-1)).unsqueeze(-1)
# #     base_lin_vel_side_b = (torch.sum(( base_lin_vel_b * base_dir_side_b), dim=-1)).unsqueeze(-1)
# #     base_ang_vel_b = body_ang_vel_w[:, base_body_idx, 2]

# #     axis_x_feet = torch.tensor([1,0,0], device=sim_device, dtype=torch.float32).repeat((num_envs, 2, 1))
# #     axis_z_feet = torch.tensor([0,0,1], device=sim_device, dtype=torch.float32).repeat((num_envs, 2, 1))
# #     feet_z_w = math_utils.quat_apply(feet_quat_w, axis_z_feet)
# #     feet_x_w = math_utils.quat_apply(feet_quat_w, axis_x_feet)
# #     # print(base_quat_w.shape, feet_quat_w.shape)
# #     # print(self._robot.data.body_quat_w[:, :, :])
# #     # input()
# #     feet_x_b = math_utils.quat_apply_inverse(base_quat_w.repeat(1,2,1), feet_x_w)

# #     return (
# #         base_lin_vel_w,
# #         base_dir_forward_w,
# #         base_lin_vel_forward_b,
# #         base_lin_vel_side_b,
# #         base_ang_vel_b,
# #         base_dir_forward_b,
# #         base_dir_side_b,
# #         base_heading_x_err,
# #         feet_z_w,
# #         feet_x_w,
# #         feet_x_b,
# #     )

# # @torch.jit.script
# # def get_z(quat):
# #     num_envs = quat.shape[0]
# #     z_0 = (torch.tensor([0.0,0.0,1.0]).to('cuda')).repeat(num_envs,1)
# #     z_1 = quat_apply(quat,z_0)
# #     return z_1

# # @torch.jit.script
# # def get_y(quat):
# #     num_envs = quat.shape[0]
# #     y_0 = (torch.tensor([0.0,1.0,0.0]).to('cuda')).repeat(num_envs,1)
# #     y_1 = quat_apply(quat,y_0)
# #     return y_1

# # @torch.jit.script
# # def get_x(quat):
# #     num_envs = quat.shape[0]
# #     x_0 = (torch.tensor([1.0,0.0,0.0]).to('cuda')).repeat(num_envs,1)
# #     x_1 = quat_apply(quat,x_0)
# #     return x_1
