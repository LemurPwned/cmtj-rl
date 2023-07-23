from multiprocessing import freeze_support
from typing import Callable

import gym
import numpy as np
import wandb
from stable_baselines3 import DQN, HER, PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.noise import (NormalActionNoise,
                                            OrnsteinUhlenbeckActionNoise)
from stable_baselines3.common.vec_env import (SubprocVecEnv, VecMonitor,
                                              VecNormalize)
from wandb.integration.sb3 import WandbCallback
import os 

# os.environ['WANDB_MODE'] = 'offline'
simple_env = True
MAX_STEPS = 300
LOG_INTERVAL = 100
DEVICE = 'cpu'
net_config = {
    "gamma": 0.9999,
    # "exploration_fraction": 0.05,
    # "exploration_final_eps": 0.07,
    # "target_update_interval": 600,
    # "learning_starts": 1000,
    # "buffer_size": 10000,
    "batch_size": 512,
    "learning_rate": 1e-4,
    "policy_kwargs": dict(net_arch=[64, 64]),
    "seed": 2,
    "device": DEVICE,
}

num_cpu = 1  # Number of processes to use
config = {"max_steps": MAX_STEPS, **net_config, "eval_episodes": 50}
num_episodes = int(1.2e8)
if __name__ == '__main__':
    freeze_support()
    # if simple_env:
    #     from simple_env import SynchronisationEnvironment
    #     proj = 'RL-cmtj'

    #     env_cls = SynchronisationEnvironment
    #     env_kwrags = {"size": 500, 
    #                   "include_derivative": True,
    #                     "phase_action": True,
    #                   "obs_noise_std": 0.08, "max_steps": MAX_STEPS}
    #     config["eval_episodes"] = 100
    #     eval_period = 5*LOG_INTERVAL
    if simple_env:
        from single_mtj_env import SingleOscillatorEnv
        proj = 'Coupling-RL'
        num_episodes = int(1.2e6)
        env_cls = SingleOscillatorEnv
        env_kwrags = {"int_time": 1e-12,
                        "sim_time": 8e-9,
                        "fdiff_eps": 0.1,
                        "continuous_action": False,
                        "shape_reward": True,
                        "max_steps": MAX_STEPS}
        eval_period = 5*LOG_INTERVAL
    else:
        from osc_env import OscillatorEnv
        proj = "Coupling-RL"
        num_episodes = int(1.2e6)
        # Create the vectorized environment
        env_cls = OscillatorEnv
        env_kwrags = {"int_time": 1e-12,
                        "sim_time": 12e-9,
                        "encode": False,
                        "fdiff_eps": 0.1,
                        "continuous_action": False,
                        "shape_reward": True,
                        "max_steps": MAX_STEPS}
        eval_period = 5*LOG_INTERVAL
    env = make_vec_env(env_cls, n_envs=num_cpu, env_kwargs=env_kwrags)
        
    env = VecMonitor(env, filename=None)
    env = VecNormalize(env)
    
    # n_actions = env.action_space.sha  pe[-1]
    # action_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))


    run = wandb.init(project=proj,
                     config=config,
                     sync_tensorboard=True,
                     save_code=True)

    model = DQN(
        "MlpPolicy",
        env,
        verbose=1,
        train_freq=1,
        # action_noise=action_noise,
        # train_freq=16,
        gradient_steps=-1,
        tensorboard_log=f"runs/{run.id}",
        **net_config,
    )
    print("STARTING TRAINING")
    mean_reward, std_reward = evaluate_policy(
        model,
        model.get_env(),
        deterministic=True,
        n_eval_episodes=config["eval_episodes"],
    )
    print("Before Training")
    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
    eval_callback = EvalCallback(
        model.get_env(),
        best_model_save_path="./logs/",
        log_path="./logs/",
        n_eval_episodes=config["eval_episodes"],
        eval_freq=eval_period,
        deterministic=True,
        render=False)
    model.learn(
        num_episodes,
        callback=[
            eval_callback,
            WandbCallback(
                model_save_path=f"models/{run.id}",
                verbose=2,
            )
        ],
        log_interval=LOG_INTERVAL,
    )
    print("DONE TRAINING")
    mean_reward, std_reward = evaluate_policy(
        model,
        model.get_env(),
        deterministic=True,
        n_eval_episodes=config["eval_episodes"])

    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
    run.finish()