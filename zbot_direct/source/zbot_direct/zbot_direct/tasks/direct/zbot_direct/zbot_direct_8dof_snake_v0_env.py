# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import gymnasium as gym
import torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils

from collections.abc import Sequence
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.sensors import ContactSensor, RayCaster

from .zbot_direct_8dof_snake_v0_env_cfg import ZbotDirectEnvCfg
import numpy as np
import math


class ZbotDirectEnv(DirectRLEnv):
    cfg: ZbotDirectEnvCfg

    def __init__(self, cfg: ZbotDirectEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Joint position command (deviation from default joint positions)
        self._actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(self.single_action_space),
            device=self.device,
        )
        self._previous_actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(self.single_action_space),
            device=self.device,
        )

        # X/Y linear velocity and yaw angular velocity commands
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)

        # # Logging
        # self._episode_sums = {
        #     key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        #     for key in [
        #         # "track_lin_vel_xy_exp",
        #         # "track_ang_vel_z_exp",
        #         # "lin_vel_z_l2",
        #         # "ang_vel_xy_l2",
        #         # "dof_torques_l2",
        #         # "dof_acc_l2",
        #         # "action_rate_l2",
        #         # "feet_air_time",
        #         # "undesired_contacts",
        #         # "flat_orientation_l2",
        #         "base_vel_forward",
        #         "feet_downward",
        #     ]
        # }
        # Get specific body indices
        self._base_id, _ = self._contact_sensor.find_bodies("base|a.*|b.*")
        self._feet_ids, _ = self._contact_sensor.find_bodies("foot.*")
        self._undesired_contact_body_ids, _ = self._contact_sensor.find_bodies(
            "a.*|b.*"
        )
        self.base_body_idx = self._robot.find_bodies("base")[0]
        self.feet_body_idx = self._robot.find_bodies("foot.*")[0]
        self.feet_contact_forces_last = torch.zeros(
            (self.num_envs, 2), device=self.device, dtype=torch.float
        )
        self.base_pos_w = self._robot.data.body_pos_w[:, self.feet_body_idx]
        self.feet_down_pos_last = self.base_pos_w.clone()
        self.feet_step_length = torch.zeros((self.num_envs, 2), device=self.device)
        self.feet_air_times = torch.zeros((self.num_envs, 2), device=self.device)
        self.base_heading_x_sum = torch.zeros((self.num_envs, 1), device=self.device)
        self.dead_time = torch.zeros(self.num_envs, device=self.device)
        self.feet_force_sum = torch.zeros(self.num_envs, device=self.device)

        # print('body_mass = ', self.body_mass[0])
        self.robot_com = torch.zeros(self.num_envs, 3, device=self.device)
        # print(self.COM.shape, self.COM[0])
        # self.base_lin_vel_forward_b = torch.zeros(self.num_envs, 1, device=self.device)
        # self.base_lin_vel_side_b = torch.zeros(self.num_envs, 1, device=self.device)
        # self.base_ang_vel_b = torch.zeros(self.num_envs, 1, device=self.device)
        # self.base_projected_gravity_b = torch.zeros(self.num_envs, 3, device=self.device)
        # self.base_dir_forward_b = torch.zeros(self.num_envs, 3, device=self.device)

        self.joint_speed_limit = 2.0 + 0.0 * torch.rand(
            self.num_envs, 1, device=self.device
        )
        self.p_delta = torch.zeros_like(self._robot.data.default_joint_pos)
        self.reward_scales = cfg.reward_cfg["reward_scales"]
        self.loop_count = 0
        # print('************************************************************ self.reward_scales = ', cfg.reward_cfg, cfg.reward_cfg["reward_scales"])
        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self._episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.step_dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self._episode_sums[name] = torch.zeros(
                (self.num_envs,), device=self.device, dtype=torch.float
            )

        # amp = 0.35*np.pi
        # phi = 0.35*np.pi
        # n_dof = gym.spaces.flatdim(self.single_action_space)
        # for i in range(n_dof):
        #     dir = -1 if (i%2) else 1
        #     p0 = amp*dir*np.sin(i*phi)
        #     self._robot.data.default_joint_pos[:,i]= p0

        # print('some indiex : ', self.base_body_idx, self.feet_body_idx, self.p_delta.shape,self.p_delta[0])
        # input()

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        # if isinstance(self.cfg, AnymalCRoughEnvCfg):
        #     # we add a height scanner for perceptive locomotion
        #     self._height_scanner = RayCaster(self.cfg.height_scanner)
        #     self.scene.sensors["height_scanner"] = self._height_scanner
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        # #mode 1
        self._actions = torch.tanh(actions.clone())
        self.p_delta[:] += (
            1.0
            * torch.pi
            * self.joint_speed_limit
            * self.cfg.action_scale
            * self._actions
            * self.step_dt
        )
        self.p_delta = torch.clip(self.p_delta, -1.0 * torch.pi, 1.0 * torch.pi)
        self._processed_actions = self.p_delta + self._robot.data.default_joint_pos

        # # mode 2
        # self.num_dof = 6
        # self._actions = torch.tanh(actions.clone())
        # ctl_d = self._actions.view(self.num_envs, self.num_dof, 4)
        # vmax = 2 * np.pi * self.joint_speed_limit
        # off = (ctl_d[..., 0] + 0) * vmax
        # amp = (1 - torch.abs(ctl_d[..., 0])) * (ctl_d[..., 1] + 0) * vmax
        # phi = (ctl_d[..., 2] + 0) * 2 * np.pi
        # omg = (ctl_d[..., 3] + 1.0) * np.pi
        # # omg = 2*np.pi
        # t = (self.loop_count * self.step_dt) * torch.ones(
        #     self.num_envs, self.num_dof, device=self.device
        # )
        # v_d = off + amp * torch.sin(omg * t + phi)
        # self.p_delta += v_d * self.step_dt
        # self.p_delta = torch.clip(self.p_delta, -1.0 * torch.pi, 1.0 * torch.pi)
        # self._processed_actions = self.p_delta + self._robot.data.default_joint_pos

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions)

    # def _compute_intermediate_values(self):
    #     self.torso_position, self.torso_rotation = self.robot.data.root_pos_w, self.robot.data.root_quat_w
    #     self.velocity, self.ang_velocity = self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w
    #     self.dof_pos, self.dof_vel = self.robot.data.joint_pos, self.robot.data.joint_vel

    #     (
    #         self.base_lin_vel_forward_b,
    #         self.base_lin_vel_side_b,
    #         self.base_ang_vel_b,
    #         self.base_projected_gravity_b,
    #     ) = compute_intermediate_values(
    #         self._robot.data.body_quat_w,
    #         self._robot.data.GRAVITY_VEC_W,
    #         self.cfg.sim.dt,
    #     )

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        height_data = None
        # if isinstance(self.cfg, AnymalCRoughEnvCfg):
        #     height_data = (
        #         self._height_scanner.data.pos_w[:, 2].unsqueeze(1) - self._height_scanner.data.ray_hits_w[..., 2] - 0.5
        #     ).clip(-1.0, 1.0)
        self.base_pos_w = self._robot.data.body_pos_w[:, self.base_body_idx].squeeze()
        self.base_quat_w = self._robot.data.body_quat_w[:, self.base_body_idx].squeeze()
        self.feet_quat_w = self._robot.data.body_quat_w[:, self.feet_body_idx]
        self.feet_pos_w = self._robot.data.body_pos_w[:, self.feet_body_idx]

        axis_z = torch.tensor(
            [0, 0, 1], device=self.sim.device, dtype=torch.float32
        ).repeat(
            (self.num_envs, 1)
        )  # base body axis z point to world Y
        self.base_projected_gravity_b = math_utils.quat_apply_inverse(
            self.base_quat_w, self._robot.data.GRAVITY_VEC_W
        )
        self.base_dir_forward_b = torch.cross(self.base_projected_gravity_b, axis_z)
        self.base_dir_forward_w = math_utils.quat_apply(
            self.base_quat_w, self.base_dir_forward_b
        )
        self.base_dir_z_w = math_utils.quat_apply(self.base_quat_w, axis_z)
        self.base_heading_x_err = torch.norm(
            self.base_dir_z_w[..., 1:3], dim=-1
        ).unsqueeze(-1)
        self.head_dir_z_w = math_utils.quat_apply(self.feet_quat_w[:, 0], axis_z)
        self.head_heading_x_err = torch.norm(
            self.head_dir_z_w[..., 1:3], dim=-1
        ).unsqueeze(-1)
        self.base_dir_side_b = axis_z
        self.base_lin_vel_w = self._robot.data.body_lin_vel_w[:, self.base_body_idx, :]
        self.head_lin_vel_w = self._robot.data.body_lin_vel_w[
            :, self.feet_body_idx[0], :
        ]
        base_lin_vel_b = (
            math_utils.quat_apply_inverse(self.base_quat_w, self.base_lin_vel_w)
        ).squeeze()
        self.base_lin_vel_forward_b = (
            torch.sum((base_lin_vel_b * self.base_dir_forward_b), dim=-1)
        ).unsqueeze(-1)
        self.base_lin_vel_side_b = (
            torch.sum((base_lin_vel_b * self.base_dir_side_b), dim=-1)
        ).unsqueeze(-1)
        self.base_ang_vel_w = self._robot.data.body_ang_vel_w[
            :, self.base_body_idx, :
        ].squeeze()
        self.base_ang_vel_z_b = self.base_ang_vel_w[..., 2].unsqueeze(-1)

        axis_x_feet = torch.tensor(
            [1, 0, 0], device=self.sim.device, dtype=torch.float32
        ).repeat((self.num_envs, 2, 1))
        axis_z_feet = torch.tensor(
            [0, 0, 1], device=self.sim.device, dtype=torch.float32
        ).repeat((self.num_envs, 2, 1))
        self.feet_z_w = math_utils.quat_apply(self.feet_quat_w, axis_z_feet)
        self.feet_x_w = math_utils.quat_apply(self.feet_quat_w, axis_x_feet)

        # print(base_quat_w.shape, feet_quat_w.shape)
        # print(self._robot.data.body_quat_w[:, :, :])
        # input()
        self.feet_x_b = math_utils.quat_apply_inverse(
            self.base_quat_w.repeat(1, 2, 1), self.feet_x_w
        )
        # root_com_pos_w = self._robot.data.root_com_pos_w
        # root_pos_w = self._robot.data.root_pos_w
        # print(root_com_pos_w[0],root_pos_w[0])
        # self.feet_forward_b = self.feet_x_b*(self.base_dir_forward_b.unsqueeze(1).repeat(1,2,1))
        # print(base_lin_vel_b.shape,  self.base_dir_forward_b.shape, self.base_lin_vel_forward_b.shape,self.base_ang_vel_b.shape)
        # print(self.base_projected_gravity_b[0],self.base_dir_forward_b[0], self.base_lin_vel_forward_b[0])
        self.speed_ratio = np.clip(
            float(
                torch.tanh(
                    5.0
                    * torch.mean(
                        self.cfg.moving_direction * self.base_lin_vel_forward_b, dim=0
                    )
                )
            ),
            0,
            1,
        )
        body_com = self._robot.data.body_com_pos_w
        body_mass = self._robot.data.default_mass.to(device="cuda")
        self.robot_com = compute_com(body_com, body_mass)
        feet_com_vec = self.feet_pos_w - self.robot_com.unsqueeze(1).repeat(1, 2, 1)
        self.feet_com_distance = torch.norm(feet_com_vec[:, :, :2], dim=-1).squeeze()
        self.base_pos_y_err = self.base_pos_w[:, 1] - self._terrain.env_origins[:, 1]
        self.feet_pos_y_err = (
            self.feet_pos_w[:, :, 1]
            - (self._terrain.env_origins.unsqueeze(1)).repeat(1, 2, 1)[..., 1]
        )
        # print(self.robot_com[0])
        # print(self.feet_x_b[0], self.base_dir_forward_b[0],self.base_dir_forward_w[0],self.base_dir_z_w[0],self._robot.data.GRAVITY_VEC_W[0])
        self.loop_count += 1
        obs = torch.cat(
            [
                tensor
                for tensor in (
                    # self.base_lin_vel_forward_b,
                    # self.base_lin_vel_side_b,
                    self.base_ang_vel_z_b,
                    self.base_projected_gravity_b,
                    self.base_heading_x_err,
                    # self._commands,
                    self._robot.data.joint_pos - self._robot.data.default_joint_pos,
                    self._robot.data.joint_vel,
                    # height_data,
                    self._actions,
                    self.joint_speed_limit,
                    # self.feet_com_distance,
                    # self.feet_force_sum.unsqueeze(-1),
                )
                if tensor is not None
            ],
            dim=-1,
        )
        # print(obs.shape)
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # # linear velocity tracking
        # lin_vel_error = torch.sum(torch.square(self._commands[:, :2] - self._robot.data.root_lin_vel_b[:, :2]), dim=1)
        # lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.25)
        # # yaw rate tracking
        # yaw_rate_error = torch.square(self._commands[:, 2] - self._robot.data.root_ang_vel_b[:, 2])
        # yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)
        # # z velocity tracking
        # z_vel_error = torch.square(self._robot.data.root_lin_vel_b[:, 2])
        # # angular velocity x/y
        # ang_vel_error = torch.sum(torch.square(self._robot.data.root_ang_vel_b[:, :2]), dim=1)
        # # joint torques
        # joint_torques = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
        # # joint acceleration
        # joint_accel = torch.sum(torch.square(self._robot.data.joint_acc), dim=1)
        # # action rate
        # action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)
        # # feet air time
        # first_contact = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._feet_ids]
        # last_air_time = self._contact_sensor.data.last_air_time[:, self._feet_ids]
        # air_time = torch.sum((last_air_time - 0.5) * first_contact, dim=1) * (
        #     torch.norm(self._commands[:, :2], dim=1) > 0.1
        # )
        # # undesired contacts
        # net_contact_forces = self._contact_sensor.data.net_forces_w_history
        # is_contact = (
        #     torch.max(torch.norm(net_contact_forces[:, :, self._undesired_contact_body_ids], dim=-1), dim=1)[0] > 1.0
        # )
        # contacts = torch.sum(is_contact, dim=1)
        # # flat orientation
        # flat_orientation = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)

        # rewards = {
        #     "track_lin_vel_xy_exp": lin_vel_error_mapped * self.cfg.lin_vel_reward_scale * self.step_dt,
        #     "track_ang_vel_z_exp": yaw_rate_error_mapped * self.cfg.yaw_rate_reward_scale * self.step_dt,
        #     "lin_vel_z_l2": z_vel_error * self.cfg.z_vel_reward_scale * self.step_dt,
        #     "ang_vel_xy_l2": ang_vel_error * self.cfg.ang_vel_reward_scale * self.step_dt,
        #     "dof_torques_l2": joint_torques * self.cfg.joint_torque_reward_scale * self.step_dt,
        #     "dof_acc_l2": joint_accel * self.cfg.joint_accel_reward_scale * self.step_dt,
        #     "action_rate_l2": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
        #     "feet_air_time": air_time * self.cfg.feet_air_time_reward_scale * self.step_dt,
        #     "undesired_contacts": contacts * self.cfg.undesired_contact_reward_scale * self.step_dt,
        #     "flat_orientation_l2": flat_orientation * self.cfg.flat_orientation_reward_scale * self.step_dt,
        # }
        # base_vel_forward = self.base_lin_vel_forward_b.squeeze()
        # feet_downward = torch.abs(self.feet_z_dir[:, 0, 2] - 1) + torch.abs(self.feet_z_dir[:, 1, 2] + 1)
        # print(self.feet_z_dir[0, 0, 2], self.feet_z_dir[0, 1, 2],feet_downward[0])

        # compute reward
        reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            reward += rew
            self._episode_sums[name] += rew
        terminated_ids = self.reset_terminated.nonzero(as_tuple=False).squeeze(-1)
        reward[terminated_ids] -= 20.0  # vip to Penalize rew when reset

        # rewards = {
        #     "base_vel_forward": base_vel_forward * self.cfg.base_vel_forward_scale * self.step_dt,
        #     "feet_downward": feet_downward * self.cfg.feet_downward_scale * self.step_dt,
        # }

        # reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        # terminated_ids = self.reset_terminated.nonzero(as_tuple=False).squeeze(-1)
        # reward[terminated_ids] = -10.0
        # # Logging
        # for key, value in rewards.items():
        #     self._episode_sums[key] += value
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # self._compute_intermediate_values()
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        self.feet_contact_forces = torch.mean(
            self._contact_sensor.data.net_forces_w_history[:, :, self._feet_ids, 2],
            dim=1,
        ).squeeze()
        self.feet_air_times = self._contact_sensor.data.last_air_time[:, self._feet_ids]
        self.feet_contact_times = self._contact_sensor.data.current_contact_time[
            :, self._feet_ids
        ]
        # # self.feet_contact_forces = self._contact_sensor.data.net_forces_w[:, self._feet_ids, 2].squeeze()
        # died = torch.any(
        #     torch.max(
        #         torch.norm(net_contact_forces[:, :, self._base_id], dim=-1), dim=1
        #     )[0]
        #     > 1.0,
        #     dim=1,
        # )
        # died_1 = (self.base_pos_w[:, 2] < self.cfg.termination_height).squeeze()
        # died_2 = (
        #     torch.norm((self.feet_pos_w[:, 0, :2] - self.feet_pos_w[:, 1, :2]), dim=-1)
        #     < 0.10
        # ).squeeze()
        # died_3 = (self.base_heading_x_err > 0.75).squeeze()
        # died_4 = (self.dead_time > 5.0).squeeze()
        # died_5 = (torch.abs(self.feet_force_sum) > 0.9).squeeze()
        # died_6 = (self.base_pos_y_err.abs() > 0.5).squeeze()
        # # print(died.shape, died_height.shape)
        # died |= died_1
        # # died |= died_2
        # # died |= died_3
        # # died |= died_4
        # # died |= died_5
        # died |= died_6
        died = torch.zeros_like(time_out)
        # died |= (self.base_pos_y_err.abs() > 0.2).squeeze()

        # if(torch.any(died_4[1])):
        #     print(died_4[1])
        # print('base height = ', self.base_pos_w[0, 2].item())

        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        # Sample new commands
        self._commands[env_ids] = torch.zeros_like(self._commands[env_ids]).uniform_(
            -1.0, 1.0
        )
        # Reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        self.p_delta[env_ids] = 0.0
        self.feet_down_pos_last[env_ids] = (
            self._robot.data.body_pos_w[:, self.base_body_idx]
        )[env_ids]
        self.base_heading_x_sum[env_ids] = 0
        self.dead_time[env_ids] = 0
        self.feet_force_sum[env_ids] = 0
        # self._compute_intermediate_values()

        # Logging
        extras = dict()
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = (
                episodic_sum_avg / self.max_episode_length_s
            )
            self._episode_sums[key][env_ids] = 0.0

        self.extras["log"] = dict()
        self.extras["log"].update(extras)
        extras = dict()
        extras["Episode_Termination/body_contact"] = torch.count_nonzero(
            self.reset_terminated[env_ids]
        ).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(
            self.reset_time_outs[env_ids]
        ).item()
        self.extras["log"].update(extras)

    def _reward_base_vel_forward(self):
        # return self.cfg.moving_direction*torch.tanh(100.0*self.base_lin_vel_forward_b / self.joint_speed_limit).squeeze()
        # base_vel_forward = 1 - torch.tanh(
        #     torch.abs(
        #         20.0 * (self.cfg.moving_direction * self.base_lin_vel_forward_b - 0.1)
        #     )
        # )
        base_vel_forward = torch.tanh(
            5.0
            * self.cfg.moving_direction
            * self.base_lin_vel_side_b
            / self.joint_speed_limit
        )
        # print(self.base_lin_vel_forward_b[0], self.joint_speed_limit[0])
        return base_vel_forward.squeeze()
    
    def _reward_base_vel_side(self):
        # return self.cfg.moving_direction*torch.tanh(100.0*self.base_lin_vel_forward_b / self.joint_speed_limit).squeeze()
        # base_vel_forward = 1 - torch.tanh(
        #     torch.abs(
        #         20.0 * (self.cfg.moving_direction * self.base_lin_vel_forward_b - 0.1)
        #     )
        # )
        base_vel_side = torch.tanh(
            5.0
            * self.cfg.moving_direction
            * self.base_lin_vel_forward_b
            / self.joint_speed_limit
        )
        # print(self.base_lin_vel_forward_b[0], self.joint_speed_limit[0])
        return base_vel_side.squeeze()
    
    def _reward_base_vel_x(self):
        # return self.cfg.moving_direction*torch.tanh(100.0*self.base_lin_vel_forward_b / self.joint_speed_limit).squeeze()
        # base_vel_forward = 1 - torch.tanh(
        #     torch.abs(
        #         20.0 * (self.cfg.moving_direction * self.base_lin_vel_forward_b - 0.1)
        #     )
        # )
        # print(self.base_lin_vel_w.shape)
        base_vel_x = torch.tanh(
            2.0
            * self.cfg.moving_direction
            * self.base_lin_vel_w[..., 0]
            / self.joint_speed_limit
        )
        # print(self.base_lin_vel_forward_b[0], self.joint_speed_limit[0])
        return base_vel_x.squeeze()

    def _reward_head_vel_x(self):
        # return self.cfg.moving_direction*torch.tanh(100.0*self.base_lin_vel_forward_b / self.joint_speed_limit).squeeze()
        head_vel_x = torch.tanh(
            5.0 * (self.cfg.moving_direction * self.head_lin_vel_w[:, 0])
        )
        # print(self.head_lin_vel_w.shape)
        # head_vel_x = self.cfg.moving_direction * self.head_lin_vel_w[:, 0]
        # print(head_vel_x.shape)
        # print(self.base_lin_vel_forward_b[0], self.joint_speed_limit[0])
        return head_vel_x.squeeze()

    def _reward_base_vel_side(self):
        # Penalize joint poses far away from default pose
        # print(self.speed_ratio.shape,self.base_heading_x_err.shape)
        # print(self.speed_ratio[0])
        return torch.abs(self.base_lin_vel_side_b.squeeze())

    def _reward_close_ground(self):
        return torch.tanh(-50.0 * (self.robot_com[:, 2] - 0.04))

    def _reward_feet_downward(self):
        feet_downward = torch.sum(torch.norm(self.feet_z_w[:, :, :2], dim=-1), dim=-1)
        # print('feet_downward = ', feet_downward[0])
        return feet_downward

    def _reward_feet_forward(self):
        # Reward z axis base linear velocity
        feet_forward = torch.sum(
            torch.norm(
                (self.feet_x_b - self.base_dir_forward_b.unsqueeze(1).repeat(1, 2, 1)),
                dim=-1,
            ),
            dim=-1,
        )
        # print('feet_forward = ', feet_forward[0])
        return feet_forward

    def _reward_similar_to_default(self):
        # Penalize joint poses far away from default pose
        return torch.sum(
            torch.abs(self._robot.data.joint_pos - self._robot.data.default_joint_pos),
            dim=1,
        )

    def _reward_not_single_leg(self):
        contacts = self.feet_contact_forces > 1.0
        not_single_leg = 1.0 - 1.0 * (torch.sum(1.0 * contacts, dim=1) == 1)
        return not_single_leg

    def _reward_single_leg(self):
        contacts = self.feet_contact_forces > 1.0
        single_leg = 1.0 * (torch.sum(1.0 * contacts, dim=1) == 1)
        return single_leg

    def _reward_base_heading_x(self):
        return torch.abs(self.base_heading_x_err.squeeze())

    def _reward_head_heading_x(self):
        return torch.abs(self.head_heading_x_err.squeeze())

    def _reward_base_heading_x_sum(self):
        # Penalize joint poses far away from default pose
        # print(self.speed_ratio.shape,self.base_heading_x_err.shape)
        # print(self.speed_ratio[0])
        self.base_heading_x_sum += 0.01 * (self.base_heading_x_err)
        self.base_heading_x_sum = torch.clip(self.base_heading_x_sum, -1, 1)
        return torch.abs(self.base_heading_x_sum.squeeze())

    def _reward_base_pos_y_err(self):
        y_err = 10.0 * (
            torch.abs(
                self.feet_pos_w[:, 0, 1]
                + self.feet_pos_w[:, 1, 1]
                - 2.0 * self._terrain.env_origins[:, 1]
            )
            + torch.abs(self.base_pos_w[:, 1] - self._terrain.env_origins[:, 1])
        )
        return y_err

    def _reward_feet_pos_y_err(self):
        y_err = 10.0 * (
            torch.abs(self.feet_pos_w[:, 0, 1] - self._terrain.env_origins[:, 1])
            + torch.abs(self.feet_pos_w[:, 1, 1] - self._terrain.env_origins[:, 1])
        )
        return y_err

    def _reward_base_ang_vel_z(self):
        # Penalize joint poses far away from default pose
        # print(self.speed_ratio.shape,self.base_heading_x_err.shape)
        # print(self.speed_ratio[0])
        return torch.abs(self.base_ang_vel_b.squeeze())

    def _reward_feet_distance_side_b(self):
        feet_disvec_w = self.feet_pos_w[:, 0, :] - self.feet_pos_w[:, 1, :]
        feet_disvec_w[..., 2] = 0.0
        feet_disvec_b = math_utils.quat_apply_inverse(self.base_quat_w, feet_disvec_w)
        feet_distance_b = torch.abs(
            torch.abs(torch.sum(feet_disvec_b * self.base_dir_side_b, dim=-1)) - 0.12
        )
        return feet_distance_b

    def _reward_undesired_contact(self):
        net_contact_forces = self._contact_sensor.data.net_forces_w_history
        is_contact = (
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self._undesired_contact_body_ids], dim=-1
                ),
                dim=1,
            )[0]
            > 1.0
        )
        contacts = torch.sum(is_contact, dim=1)
        return contacts

    def _reward_action_rate(self):
        # action rate
        action_rate = torch.sum(
            torch.square(self._actions - self._previous_actions), dim=1
        )
        return action_rate

    def _reward_joint_acc(self):
        joint_accel = 0.0001 * torch.sum(
            torch.square(self._robot.data.joint_acc), dim=1
        )
        return joint_accel

    def _reward_step_length(self):
        # Reward z axis base linear velocity

        force_c = 10.0
        # feet_just_down
        feet_down_idx = torch.logical_and(
            (self.feet_contact_forces > force_c),
            (self.feet_contact_forces_last < force_c),
        )  # feet_just_down

        # feet_down_idx = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._feet_ids]

        # feet_up_idx = torch.logical_and((feet_contact_force < force_c),(self.feet_contact_force_last > force_c)) # feet_just_up

        # feet_down_pos = feet_pos

        # feet_down_time[feet_down_idx] = feet_time[feet_down_idx]
        # feet_up_time[feet_up_idx] = feet_time[feet_up_idx]

        # feet_step_frequency[feet_down_idx] = 1.0 / (feet_time[feet_down_idx] - feet_down_time_last[feet_down_idx])
        feet_step_vec_w = self.feet_pos_w - self.feet_down_pos_last
        feet_step_vec_b = math_utils.quat_apply_inverse(
            self.base_quat_w.repeat(1, 2, 1), feet_step_vec_w
        )
        # print(feet_step_vec_b.shape,self.base_dir_forward_b.shape)
        # input()
        feet_step_length_b = (
            self.cfg.moving_direction
            * torch.sum(
                feet_step_vec_b
                * (self.base_dir_forward_b.unsqueeze(1).repeat(1, 2, 1)),
                dim=-1,
            ).squeeze()
        )
        self.feet_step_length[feet_down_idx] = feet_step_length_b[feet_down_idx]
        # self.feet_step_length[feet_down_idx] = torch.norm((self.feet_pos_w - self.feet_down_pos_last), dim=-1).squeeze(
        #     -1
        # )[feet_down_idx]

        # print(self.feet_contact_forces[0])
        # print(self._contact_sensor.data.pos_w[0, :, :])
        # print(self._contact_sensor.data.pos_w[0, self._feet_ids, :])

        # rew_feet_step_length = torch.tanh(10.0*torch.min(self.feet_step_length, dim=-1)[0])
        rew_feet_step_length = torch.min(self.feet_step_length, dim=-1)[0]
        # print('feet_contact_forces = ', self.feet_contact_forces[0])
        # print('feet_step_length = ', self.feet_step_length[0])

        # if(feet_down_idx[0,0]):
        #     print('left feet contact = ', feet_down_idx[0], '\n foot position now = ', self.feet_pos_w[0], '\n foot position last = ', self.feet_down_pos_last[0])
        #     # print('left feet contact = ', feet_down_idx[0], '\n foot position now = ', self.feet_pos_w[0], '\n foot position last = ', self.feet_down_pos_last[0])

        # if(feet_down_idx[0,1]):
        #     print('right feet contact = ', feet_down_idx[0], '\n foot position now = ', self.feet_pos_w[0], '\n foot position last = ', self.feet_down_pos_last[0])

        # if(self.loop_count % 10 == 0): print('feet first conact[0] = ',  feet_down_idx[0],
        #                                       'feet_step_length[0] = \n', self.feet_step_length[0],
        #                                       '\n feet_step_vec_w[0] = \n', feet_step_vec_w[0],
        #                                       '\n feet_step_vec_b[0] = \n', feet_step_vec_b[0],
        #                                       '\n mean rew_feet_step_length = \n', torch.mean(rew_feet_step_length,dim=0))
        # expanded_mask = feet_down_idx.unsqueeze(-1).expand_as(self.feet_down_pos_last)
        self.feet_down_pos_last[feet_down_idx, :] = self.feet_pos_w[feet_down_idx, :]
        # self.feet_down_pos_last[expanded_mask] = self.feet_pos_w[expanded_mask]
        self.feet_contact_forces_last[:] = self.feet_contact_forces[:]  # refresh last
        # return torch.tanh(5.0 * rew_feet_step_length)
        return 5.0 * rew_feet_step_length

    def _reward_airtime_balance(self):
        airtime_balance = torch.abs(
            self.feet_air_times[:, 0] - self.feet_air_times[:, 1]
        )
        # print('feet_air_times = ', self.feet_air_times[0])
        # print(
        #     "current_air_time = ",
        #     self._contact_sensor.data.current_air_time[0, self._feet_ids],
        #     "last_air_time = ",
        #     self.feet_air_times[0],
        # )
        return airtime_balance

    def _reward_airtime_sum(self):
        airtime_sum = torch.tanh(torch.sum(self.feet_air_times, dim=-1))
        return airtime_sum

    def _reward_feet_force_diff(self):
        feet_force_diff = (
            1.0
            * torch.sign(self.feet_force_sum)
            * (self.feet_contact_forces[:, 1] - self.feet_contact_forces[:, 0])
        )

        return feet_force_diff

    def _reward_feet_force_max(self):
        feet_force_max = torch.max(self.feet_contact_forces, dim=-1)[0]

        return feet_force_max

    def _reward_feet_force_sum(self):
        self.feet_force_sum += 0.001 * (
            self.feet_contact_forces[:, 0] - self.feet_contact_forces[:, 1]
        )

        # self.feet_force_sum = torch.clip(self.feet_force_sum, -1.0, 1.0)
        # print(self.feet_contact_forces[0], self.feet_force_sum[0])
        # print(self.feet_force_sum[1])
        return torch.abs(self.feet_force_sum)

    def _reward_feet_slide(self):
        """Penalize feet sliding.

        This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
        norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
        agent is penalized only when the feet are in contact with the ground.
        """
        # Penalize feet sliding
        contacts = self.feet_contact_forces > 1.0
        feet_vel = self._robot.data.body_lin_vel_w[:, self.feet_body_idx, :2]
        # feet_ang_vel = self._robot.data.body_ang_vel_w[:, self.feet_body_idx, :]
        # feet_vel_all = feet_vel.norm(dim=-1) + feet_ang_vel.norm(dim=-1)
        feet_slide = 1.0 * torch.sum(feet_vel.norm(dim=-1) * contacts, dim=1)
        return feet_slide

    def _reward_dead_time(self):
        mask_0 = torch.norm(self._robot.data.joint_vel, dim=-1) < 1.0
        mask_1 = torch.logical_not(mask_0)
        self.dead_time[mask_1] = 0
        self.dead_time[mask_0] += self.step_dt
        self.dead_time = torch.clip(self.dead_time, 0, 10)
        # print(self.dead_time[1],torch.norm(self._robot.data.joint_vel,dim=-1)[1])
        return self.dead_time

    def _reward_com_in_feet(self):
        # com_in_feet = torch.sigmoid(-20.0*torch.min(self.feet_com_distance,dim=-1)[0])
        # com_in_left_foot = 2.0*torch.sigmoid(-40.0*self.feet_com_distance[:,0])
        # com_in_lright_foot = 2.0*torch.sigmoid(-40.0*self.feet_com_distance[:,1])
        com_in_feet = 10.0 * torch.min(self.feet_com_distance[:, 0], dim=-1)[0]
        # com_in_left_foot = 10.0*self.feet_com_distance[:,0]
        # com_in_right_foot = 10.0*self.feet_com_distance[:,1]
        # print(self.feet_com_distance[0])
        return com_in_feet

    def _reward_shape_symmetry(self):
        jp = self.p_delta
        symmetry_err = (
            torch.abs(jp[:, 0] - jp[:, 5])
            + torch.abs(jp[:, 1] - jp[:, 4])
            + torch.abs(jp[:, 2] - jp[:, 3])
        )
        return symmetry_err

    # def _reward_alive_time(self):
    #     self.alive_sum[:] += 0.1*self.step_dt
    #     return self.alive_sum.squeeze()

    def _reward_torques(self):
        # Penalize torques
        # joint torques
        joint_torques = 0.002 * torch.sum(
            torch.square(self._robot.data.applied_torque), dim=1
        )
        return joint_torques


# @torch.jit.script
# def compute_intermediate_values(
#     body_quat_w: torch.Tensor,
#     body_lin_vel_w: torch.Tensor,
#     body_ang_vel_w: torch.Tensor,
#     GRAVITY_VEC_W: torch.Tensor,
#     num_envs: int,I
#     dt: float,
#     sim_device: int,
# ):

#     base_quat_w = body_quat_w[:, base_body_idx, :]
#     feet_quat_w = body_quat_w[:, feet_body_idx, :]
#     axis_z = torch.tensor([0,0,1], device=sim_device, dtype=torch.float32).repeat((num_envs, 1))
#     base_projected_gravity_b = math_utils.quat_apply_inverse(base_quat_w, GRAVITY_VEC_W)
#     base_dir_forward_b = torch.cross(axis_z, base_projected_gravity_b)
#     base_dir_forward_w = math_utils.quat_apply(base_quat_w, base_dir_forward_b)
#     base_heading_x_err = torch.abs(base_dir_forward_w[...,1]).unsqueeze(-1)
#     base_dir_side_b = -axis_z
#     base_lin_vel_w = body_lin_vel_w[:, base_body_idx, :]
#     base_lin_vel_b = (math_utils.quat_apply_inverse(base_quat_w, base_lin_vel_w)).squeeze()
#     base_lin_vel_forward_b = (torch.sum(( base_lin_vel_b * base_dir_forward_b), dim=-1)).unsqueeze(-1)
#     base_lin_vel_side_b = (torch.sum(( base_lin_vel_b * base_dir_side_b), dim=-1)).unsqueeze(-1)
#     base_ang_vel_b = body_ang_vel_w[:, base_body_idx, 2]

#     axis_x_feet = torch.tensor([1,0,0], device=sim_device, dtype=torch.float32).repeat((num_envs, 2, 1))
#     axis_z_feet = torch.tensor([0,0,1], device=sim_device, dtype=torch.float32).repeat((num_envs, 2, 1))
#     feet_z_w = math_utils.quat_apply(feet_quat_w, axis_z_feet)
#     feet_x_w = math_utils.quat_apply(feet_quat_w, axis_x_feet)
#     # print(base_quat_w.shape, feet_quat_w.shape)
#     # print(self._robot.data.body_quat_w[:, :, :])
#     # input()
#     feet_x_b = math_utils.quat_apply_inverse(base_quat_w.repeat(1,2,1), feet_x_w)

#     return (
#         base_lin_vel_w,
#         base_dir_forward_w,
#         base_lin_vel_forward_b,
#         base_lin_vel_side_b,
#         base_ang_vel_b,
#         base_dir_forward_b,
#         base_dir_side_b,
#         base_heading_x_err,
#         feet_z_w,
#         feet_x_w,
#         feet_x_b,
#     )

# @torch.jit.script
# def get_z(quat):
#     num_envs = quat.shape[0]
#     z_0 = (torch.tensor([0.0,0.0,1.0]).to('cuda')).repeat(num_envs,1)
#     z_1 = quat_apply(quat,z_0)
#     return z_1

# @torch.jit.script
# def get_y(quat):
#     num_envs = quat.shape[0]
#     y_0 = (torch.tensor([0.0,1.0,0.0]).to('cuda')).repeat(num_envs,1)
#     y_1 = quat_apply(quat,y_0)
#     return y_1

# @torch.jit.script
# def get_x(quat):
#     num_envs = quat.shape[0]
#     x_0 = (torch.tensor([1.0,0.0,0.0]).to('cuda')).repeat(num_envs,1)
#     x_1 = quat_apply(quat,x_0)
#     return x_1


@torch.jit.script
def compute_com(body_com, body_mass):
    # n_envs, n_bodies, _ = body_pos.shape
    # n = body_pos.shape[1]
    # print('****************************************************')
    # print(body_pos.shape,body_mass.shape)
    # print(body_com.get_device(), body_mass.get_device())
    total_mass = float(torch.sum(body_mass, dim=1)[0])
    mass = body_mass.unsqueeze(-1).repeat(1, 1, 3)
    res = body_com * mass
    res = res / total_mass
    com = torch.sum(res, dim=1).squeeze()
    # print('body_pos*mass = ',res[0],'mass = ',mass[0], 'body_pos = ', body_pos[0], 'com = ', com[0], com.shape, res.shape,  body_pos.shape,mass.shape)
    return com
