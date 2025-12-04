# python ZBotBase/scripts/rsl_rl/train.py --task Template-Zbotbase-Direct-v0 --headless
# python wheeled_quadruped/scripts/rsl_rl/train.py --task Template-Wheeled-Quadruped-Direct-v0 --headless
# python wheeled_quadruped/scripts/rsl_rl/train.py --task Template-Wheeled-Quadruped-v0 --num_envs=1024 --headless
# python wheeled/scripts/rsl_rl/train.py --task=Template-Wheeled-v0
# python zbot/scripts/rsl_rl/train.py --task=Template-Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --headless
# python zbot_rl/scripts/rsl_rl/train.py --task=Zbot-Bipedal-v0 --max_iterations=2000 --num_envs=4096 --headless
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-08_22-12-20 --checkpoint=model_200.pt
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-09_13-15-40 --checkpoint=model_1200.pt
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-09_13-15-40 --checkpoint=model_200.pt
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-09_16-06-37
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-09_13-15-40 --checkpoint=model_200.pt
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-10_09-46-39 --checkpoint=model_2500.pt
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 # --resume --load_run=2025-06-10_15-58-10


#--load_run=2025-06-12_07-39-49  这是一个双脚原地他不的基础步态，是训练其他步态的基础

# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-12_07-39-49 
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-12_09-18-56
# python zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=1024 --max_iterations=5000 --resume --load_run=2025-06-12_07-39-49 


#--load_run=2025-06-12_13-59-15  这是另外一个双脚原地他不的基础步态（正弦曲线），是训练其他步态的基础
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=8192 --max_iterations=5000 --resume --load_run=2025-06-13_14-17-22

#变化速度 步态训练
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=4096 --max_iterations=15000 --resume --load_run=2025-07-10_20-05-52
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --num_envs=4096 --max_iterations=15000 --resume --load_run=2025-07-20_14-47-15

# ~/isaaclab/isaaclab.sh -p ~/isaaclab/scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Tracking-Flat-Digit-v0 --headless

# ~/isaaclab2.0/isaaclab.sh -p ~/isaaclab2.0/scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Tracking-Flat-Digit-v0 --headless

# ~/isaaclab/isaaclab.sh -p zbot_multiagent/scripts/skrl/train.py --task=Template-Zbot-Multiagent-Marl-Direct-v0 --num_envs=4096 --algorithm=IPPO

# ~/isaaclab/isaaclab.sh -p zbot_managed/scripts/rsl_rl/train.py --task=Template-Zbot-Managed-v0 --num_envs=4096 --headless

# ~/isaaclab/isaaclab.sh -p ~/isaaclab/scripts/reinforcement_learning/rsl_rl/train.py --task=Isaac-Humanoid-v0 --num_envs=8192 --headless

# ~/isaaclab/isaaclab.sh -p ~/isaaclab/scripts/reinforcement_learning/skrl/train.py --task=Isaac-Velocity-Flat-Anymal-C-v0 --num_envs=8192 --headless

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-v0 --max_iterations=15000 --resume --load_run 2025-07-26_13-34-33

# 8自由度人腿行走
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v0 --max_iterations=15000

# 8自由度人腿行走 - v1
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v1 --max_iterations=15000

# 8自由度人腿行走 - v2
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v2 --max_iterations=15000

# 8自由度人腿行走 - v3
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v3 --max_iterations=15000

#8 dof bird leg 8自由度鸟腿行走
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bird-v0 --max_iterations=15000 --resume --load_run 2025-07-28_09-18-14

#8自由度蛇形运动 v0
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-snake-v0 --max_iterations=15000

#8自由度蛇形运动 v1
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-snake-v1 --max_iterations=15000

#8自由度轮子运动
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-wheel-v0 --max_iterations=15000 --resume --load_run 2025-07-29_17-31-019

# 8自由度人腿行走 - temp
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-temp --max_iterations=15000 --resume --load_run 2025-11-09_14-09-54

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-human --max_iterations=15000 --resume  --load_run 2025-07-30_14-56-07
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-human --max_iterations=15000  --resume  --load_run 2025-11-10_19-58-21

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-6dof-bipedal-v0 --max_iterations=15000 --resume --load_run=2025-11-01_18-29-10

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-6dof-bipedal-quat-v0 --max_iterations=15000 --resume --load_run=2025-11-02_16-20-

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-human-v1 --max_iterations=15000 --resume --load_run=2025-11-10_22-28-14

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v4 --max_iterations=15000

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bipedal-v4 --max_iterations=15000
# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-8dof-bird-v0 --max_iterations=15000

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-6dof-bipedal-quat-v0 --max_iterations=15000 --resume --load_run=2025-11-11_18-07-12

# ~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-6dof-bipedal-to-snake-v0 --max_iterations=15000 --resume --load_run=2025-11-12_11-09-19

~/isaaclab/isaaclab.sh -p zbot_direct/scripts/rsl_rl/train.py --task=Zbot-Direct-6dof-bipedal-stepping-v0 --max_iterations=15000 --resume --load_run=2025-11-12_20-09-46