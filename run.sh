# python wheeled_quadruped/scripts/rsl_rl/play.py --task Template-Wheeled-Quadruped-Direct-v0 --num_envs=32
# python wheeled_quadruped/scripts/rsl_rl/play.py --task Template-Wheeled-Quadruped-v0 --num_envs=32
# python zbot/scripts/rsl_rl/play.py --task=Template-Zbot-Direct-v0 --num_envs=32
# python zbot_rl/scripts/rsl_rl/play.py --task=Zbot-Bipedal-v0 --num_envs=32
# ~/isaaclab2.0/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-v0 --num_envs=32



# python zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-v0 --num_envs=64  --load_run=2025-06-16_15-06-16 #慢速行走一组最好的结果

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py  --task=Zbot-Direct-v0 --num_envs=32 --load_run=2025-07-10_11-51-33 #原地踏步,这可以作为训练行走的基础

# 6自由度仿人双足变速走路最好的结果
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-6dof-bipedal-v0 --num_envs=64  --real-time  --load_run ./pth/Zbot-Direct-6dof-bipedal-v0 

# #8 dof bird leg 8自由度鸟腿行走，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bird-v0  --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-bird-v0

# # 8自由度仿人双足,- v0，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-v0  --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-bipedal-v0

# # 8自由度仿人双足 - v1,，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-v1  --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-bipedal-v1

# # 8自由度仿人双足 - v2,，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-v2  --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-bipedal-v2

# # 8自由度仿人双足 - v3,，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-temp --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-bipedal-v3

# # 8自由度仿虫滚动，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-wheel-v0 --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-wheel-v0

# # 8自由度侧向滚动，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-snake-v0 --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-8dof-snake-v0

# ~/isaaclab/isaaclab.sh -p zbot_managed/scripts/rsl_rl/play.py --task=Template-Zbot-Managed-v0 --num_envs=32

# ~/isaaclab/isaaclab.sh -p ~/isaaclab/scripts/reinforcement_learning/rsl_rl/play.py --task=Isaac-Velocity-Flat-Anymal-C-v0 --num_envs=32

# ~/isaaclab/isaaclab.sh -p ~/isaaclab/scripts/reinforcement_learning/skrl/play.py --task=Isaac-Velocity-Flat-Anymal-C-v0 --num_envs=32

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-snake-v1 --num_envs=32 --real-time --load_run  2025-07-31_08-36-23

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-temp --num_envs=32 --real-time

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-6dof-bipedal-v0 --num_envs=32 --real-time --load_run 2025-11-01_18-33-11

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-6dof-bipedal-quat-v0 --num_envs=32 --real-time --load_run ./pth/Zbot-Direct-6dof-bipedal-quat-v0

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-8dof-bipedal-human --num_envs=32 --real-time --load_run  ./pth/Zbot_Direct_8dof_bipedal_human

# # 6自由度人性 - 蛇形 - 变形，成功！
~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-6dof-bipedal-to-snake-v0 --real-time --load_run ./pth/Zbot-Direct-6dof-bipedal-to-snake-v0 --num_envs=32 
# # 6自由度人性 - 蛇形 - 变形 - 运动，成功！
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/play.py --task=Zbot-Direct-6dof-bipedal-to-snake-v1 --real-time --load_run ./pth/Zbot-Direct-6dof-bipedal-to-snake-v1 --num_envs=32 