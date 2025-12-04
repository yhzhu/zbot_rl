# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##
# 6自由度仿人双足
gym.register(
    id="Zbot-Direct-8dof-bipedal-temp",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 6自由度仿人双足
gym.register(
    id="Zbot-Direct-6dof-bipedal-v0",
    entry_point=f"{__name__}.zbot_direct_6dof_bipedal_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_6dof_bipedal_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 6自由度仿人双足 - 四元数 + 角速度 观测
gym.register(
    id="Zbot-Direct-6dof-bipedal-quat-v0",
    entry_point=f"{__name__}.zbot_direct_6dof_bipedal_quat_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_6dof_bipedal_quat_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 6自由度仿人双足 - 四元数 + 角速度 观测, 原地踏步
gym.register(
    id="Zbot-Direct-6dof-bipedal-stepping-v0",
    entry_point=f"{__name__}.zbot_direct_6dof_bipedal_stepping_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_6dof_bipedal_stepping_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 6自由度仿人双足 - 变 - 蛇形
gym.register(
    id="Zbot-Direct-6dof-bipedal-to-snake-v0",
    entry_point=f"{__name__}.zbot_direct_6dof_bipedal_to_snake_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_6dof_bipedal_to_snake_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 6自由度仿人双足 - 变 - 蛇形
gym.register(
    id="Zbot-Direct-6dof-bipedal-to-snake-v1",
    entry_point=f"{__name__}.zbot_direct_6dof_bipedal_to_snake_1_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_6dof_bipedal_to_snake_1_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - human - v0
gym.register(
    id="Zbot-Direct-8dof-bipedal-human-v0",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_human_0_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_human_0_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - human -v1 
gym.register(
    id="Zbot-Direct-8dof-bipedal-human-v1",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_human_1_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_human_1_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - v0
gym.register(
    id="Zbot-Direct-8dof-bipedal-v0",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_0_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_0_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - v1
gym.register(
    id="Zbot-Direct-8dof-bipedal-v1",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_1_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_1_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - v2
gym.register(
    id="Zbot-Direct-8dof-bipedal-v2",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_2_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_2_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - v3
gym.register(
    id="Zbot-Direct-8dof-bipedal-v3",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_3_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_3_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿人双足 - v4
gym.register(
    id="Zbot-Direct-8dof-bipedal-v4",
    entry_point=f"{__name__}.zbot_direct_8dof_bipedal_4_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bipedal_4_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿鸟双足
gym.register(
    id="Zbot-Direct-8dof-bird-v0",
    entry_point=f"{__name__}.zbot_direct_8dof_bird_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_bird_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
# # 8自由度仿蛇
# gym.register(
#     id="Zbot-Direct-8dof-snake-v0",
#     entry_point=f"{__name__}.zbot_direct_8dof_snake_env:ZbotDirectEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_snake_env_cfg:ZbotDirectEnvCfg",
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
#     },
# )

# 8自由度仿蛇 - v0
gym.register(
    id="Zbot-Direct-8dof-snake-v0",
    entry_point=f"{__name__}.zbot_direct_8dof_snake_v0_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_snake_v0_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿蛇 - v1
gym.register(
    id="Zbot-Direct-8dof-snake-v1",
    entry_point=f"{__name__}.zbot_direct_8dof_snake_v1_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_snake_v1_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 8自由度仿虫滚动
gym.register(
    id="Zbot-Direct-8dof-wheel-v0",
    entry_point=f"{__name__}.zbot_direct_8dof_wheel_env:ZbotDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.zbot_direct_8dof_wheel_env_cfg:ZbotDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# gym.register(
#     id="Zbot-Direct-v0",
#     entry_point=f"{__name__}.zbot_direct_based_on_locomotion_env:ZbotDirectEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.zbot_direct_based_on_locomotion_env_cfg:ZbotDirectEnvCfg",
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_based_on_locomotion_cfg:PPORunnerCfg",
#     },
# )

# gym.register(
#     id="Zbot-Direct-v0",
#     entry_point=f"{__name__}.zbot_direct_cpg_env:ZbotDirectEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.zbot_direct_cpg_env_cfg:ZbotDirectEnvCfg",
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
#     },
# )

# gym.register(
#     id="Zbot-Direct-v0",
#     entry_point=f"{__name__}.zbot_direct_based_on_locomotion_env:ZbotDirectEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.zbot_direct_based_on_locomotion_env_cfg:ZbotDirectEnvCfg",
#         "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_based_on_locomotion_cfg:PPORunnerCfg",
#     },
# )