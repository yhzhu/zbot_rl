# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.actuators import ImplicitActuatorCfg  # DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.terrains import TerrainImporterCfg 


usd_dir_path = "assets/zbot_usd/zbot/"

robot_usd = "zbot_6s_v03.usd"
robot_8_usd = "zbot_8s_v0.usd"
robot_6s_usd = "zbot_6s_new.usd"  # body renamed to a*, b*, foot*, base
robot_6w_usd = "zbot_6w_v1.usd"  # change pivot_b's frame
robot_2_usd = "zbot_2s_v0.usd"

##
# Configuration
##

ZBOT_D_6S_CFG = ArticulationCfg(
    # prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_dir_path + robot_6s_usd,
        activate_contact_sensors=True,  # True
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
            enabled_self_collisions=True,  # True
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.06, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),  # (w, x, y, z); y-axis -90; if y-axis 90, rot = (0.707, 0.0, 0.707, 0.0),
        # rot = (0.707, 0.0, 0.707, 0.0),
        # joint_pos={
        #     "joint1": 0.0,
        #     "joint2": 0.785398,  # 45 degrees
        #     "joint3": -1.570796,
        #     "joint4": -1.570796,
        #     "joint5": 0.785398,
        #     "joint6": 0.0,
        # },
        joint_pos={
            "joint1": 0.312,
            "joint2": 0.837,
            "joint3": -2.02,
            "joint4": 2.02,
            "joint5": -0.837,
            "joint6": -0.312,
        },
        joint_vel={
            "joint[1-6]": 0.0,
        },

        # joint_pos={
        #     "joint[1-6]": 0.0,
        #     # "z1/a1/joint1": 0.0,
        #     # "z2/a2/joint2": 0.785398,  # 45 degrees
        #     # "z3/a3/joint3": 0.0,
        #     # "z4/a4/joint4": 0.0,
        #     # "z5/a5/joint5": 0.0,
        #     # "z6/a6/joint6": 0.0,
        # },
        # joint_vel={
        #     "joint[1-6]": 0.0,
        #     # "z0/a/joint": 0.0,
        #     # "z1/a/joint": 0.0,
        #     # "z2/a/joint": 0.0,
        #     # "z3/a/joint": 0.0,
        #     # "z4/a/joint": 0.0,
        #     # "z5/a/joint": 0.0,
        # },
    ),
    soft_joint_pos_limit_factor=1.0,
    # self._data.soft_joint_pos_limits[..., 0] = joint_pos_mean - 0.5 * joint_pos_range * soft_limit_factor
    # self._data.soft_joint_pos_limits[..., 1] = joint_pos_mean + 0.5 * joint_pos_range * soft_limit_factor
    # self._data.joint_limits = self._data.default_joint_limits.clone() = self.root_physx_view.get_dof_limits().to(device=self.device).clone()
    actuators={
        "zbot_six": ImplicitActuatorCfg(
            # joint_names_expr=[".*joint"],
            joint_names_expr=["joint.*"],
            effort_limit=20,
            velocity_limit=10,
            stiffness=20,  # kp
            damping=0.5,  # kd
            friction=0.0,
        ),
    },
)

ZBOT_D_8S_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_dir_path + robot_8_usd,
        activate_contact_sensors=True,  # True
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
            enabled_self_collisions=True,  # True
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.05),
        rot=(0.707, 0.0, 0.707, 0.0),
        # rot=(1.0, 0.0, 0.0, 0.0),  # (w, x, y, z)
        joint_pos={
            "joint[1-8]": 0.0,
        },
        joint_vel={
            "joint[1-8]": 0.0,
        },
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "zbot_eight": ImplicitActuatorCfg(
            joint_names_expr=["joint.*"],
            effort_limit=20,
            velocity_limit=10,
            stiffness=20,
            damping=0.5,
            friction=0.0,
        ),
    },
)

ZBOT_D_6W_CFG = ArticulationCfg(
    # prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_dir_path + robot_6w_usd,
        activate_contact_sensors=True,  # True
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
            enabled_self_collisions=True,  # True
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.05),
        rot=(1.0, 0.0, 0.0, 0.0),  # (w, x, y, z)
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.785398,  # 45 degrees
            "joint3": -1.570796,
            "joint4": 1.570796,
            "joint5": -0.785398,
            "joint6": 0.0,
        },
        joint_vel={
            "joint[1-6]": 0.0,
        },
    ),
    actuators={
        "zbot_six_w": ImplicitActuatorCfg(
            joint_names_expr=["joint.*"],
            effort_limit=18.0,
            velocity_limit=2.0,
            stiffness=20.0,
            damping=0.5,
            friction=0.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

ZBOT_D_2S_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_dir_path + robot_2_usd,
        activate_contact_sensors=False,  # True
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
            enabled_self_collisions=True,  # True
            solver_position_iteration_count=4, 
            solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # pos=(0.0, 0.0, 0.05),
        # rot=(0.707, 0.0, -0.707, 0.0),
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),  # (w, x, y, z)
        joint_pos={
            # "joint[1-2]": 0.0,
            "joint1": 3.141593,
            "joint2": -3.141593,  # -180 degrees
        },
        joint_vel={
            "joint[1-2]": 0.0,
        },
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "zbot_two": ImplicitActuatorCfg(
            joint_names_expr=["joint.*"],
            effort_limit=20,
            velocity_limit=10,
            stiffness=20,
            damping=0.5,
            friction=0.0,
        ),
    },
)

# @configclass
# class ZbotDirectEnvCfg(DirectRLEnvCfg):
#     # robot
#     robot: ArticulationCfg = ZBOT_D_6S_CFG.replace(prim_path="/World/envs/env_.*/Robot")
#     contact_sensor: ContactSensorCfg = ContactSensorCfg(
#         prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.0, track_air_time=False)
    
#     # num_dof = 6
#     # num_module = 6

#     # env
#     episode_length_s = 20.0
#     decimation = 2
#     action_scale = 1.0
#     action_space = 6
#     observation_space = 24
#     state_space = 0
#     termination_height = 0.25

#     # simulation
#     sim: SimulationCfg = SimulationCfg(
#         dt=1 / 100.0,
#         render_interval=decimation,
#         physics_material=sim_utils.RigidBodyMaterialCfg(
#             friction_combine_mode="multiply",
#             restitution_combine_mode="multiply",
#             static_friction=1.0,
#             dynamic_friction=1.0,
#             restitution=0.0,
#         ),
#     )
#     terrain = TerrainImporterCfg(
#         prim_path="/World/ground",
#         terrain_type="plane",
#         collision_group=-1,
#         physics_material=sim_utils.RigidBodyMaterialCfg(
#             friction_combine_mode="multiply",
#             restitution_combine_mode="multiply",
#             static_friction=1.0,
#             dynamic_friction=1.0,
#             restitution=0.0,
#         ),
#         debug_vis=False,
#     )

#     # scene
#     scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

#     # # events
#     # events: EventCfg = EventCfg()

#     # reward scales
#     # lin_vel_reward_scale = 1.0
#     # yaw_rate_reward_scale = 0.5
#     # z_vel_reward_scale = -2.0
#     # ang_vel_reward_scale = -0.05
#     # joint_torque_reward_scale = -2.5e-5
#     # joint_accel_reward_scale = -2.5e-7
#     # action_rate_reward_scale = -0.01
#     # feet_air_time_reward_scale = 0.5
#     # undesired_contact_reward_scale = -1.0
#     # flat_orientation_reward_scale = -5.0
#     reward_cfg = {
#         "reward_scales": {
#             "base_vel_forward": 1.0,
#             "feet_downward": -0.5,
#             "feet_forward": -0.5,
#             # "similar_to_default": -0.1,
#             # "base_heading_x": -0.5,
#             "base_ang_vel_z": -0.1,
#             # "step_length": 2.0,
#             # "undesired_contact": -1.0,
#         },
#     }

from isaaclab_assets.robots.ant import ANT_CFG

@configclass
class ZbotDirectEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 15.0
    decimation = 2
    action_scale = 0.5
    action_space = 6
    observation_space = 24
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="average",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # robot
    robot: ArticulationCfg = ZBOT_D_6S_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    joint_gears: list = [15, 15, 15, 15, 15, 15]

    heading_weight: float = 0.5
    up_weight: float = 0.1

    energy_cost_scale: float = 0.05
    actions_cost_scale: float = 0.005
    alive_reward_scale: float = 0.5
    dof_vel_scale: float = 0.2

    death_cost: float = -2.0
    termination_height: float = 0.25

    angular_velocity_scale: float = 1.0
    contact_force_scale: float = 0.1