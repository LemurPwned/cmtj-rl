import argparse
import yaml
import os
from multiprocessing import freeze_support

import wandb

from envs.single_oscillator import SingleOscillatorEnv
from envs.forced_oscillator import ForcedOscillatorEnv
from stable_baselines3 import DQN, HerReplayBuffer, PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy
from wandb.integration.sb3 import WandbCallback


parser = argparse.ArgumentParser(description='Reinforcement learning for MTJ oscillators')
parser.add_argument('exp-name', type=str, help='Experiment name')
# parser.add_argument('--env', choices=['forced', 'single', 'coupled', 'toy'], default='single', help='Environment type (default: single)')
# parser.add_argument('--algo', choices=['ppo', 'sac'], default='sac', help='Algorithm (default: sac)')
parser.add_argument('--config-path', type=str, default=None, help='Path to config file (default: None)')



def get_default_bounds(env_type: str):
    # switch case 
    if env_type == "forced":
        control_bounds = {
        "current_density": {
            "min": 1e10,
            "max": 6e10,
        },
        "field_magnitude": {
            "min": 5e3,
            "max": 850e3,
        },
        "theta": {
            "min": 5,
            "max": 90,
        },
        "phi": {
            "min": 0,
            "max": 45,
        },
    }   
        observation_bounds = {**control_bounds,         "fsync": {
            "min": 0,
            "max": 60e9,
        },
        "approx_q": {
            "min": 0,
            "max": 100,
        },}
    elif env_type == "single":
        target_bounds = {
        "min": 8e9,
        "max": max_freq,
    }
        control_bounds = {
        "current_density": {
            "min": 2e10,
            "max": 15e10,
        },
        "field_magnitude": {
            "min": 50e3,
            "max": 850e3,
        },
        "theta": {
            "min": 0,
            "max": 85,
        },
        "phi": {
            "min": 0,
            "max": 90,
        },
    }
        # observation bounds
        der_bounds = {
            f"der_{k}": {
                "min": -MAX_F,
                "max": MAX_F,
            }
            for k in control_bounds
        }
        observation_bounds = {
        **control_bounds,
        **der_bounds,
        "df1": {
            "min": 0,
            "max": MAX_F,
        },
        "fmax": {
            "min": 0,
            "max": MAX_F,
        },
        "fdiff": {
            "min": 0,
            "max": MAX_F,
        },
    }

def parse_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_model(net_config):
    ...

def run_experiment(args):
    config = parse_config(args.config_path)
    print(config)
    print(args)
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
        render=False,
    )
    model.learn(
        num_episodes,
        callback=[
            eval_callback,
            WandbCallback(
                model_save_path=f"models/{run.id}",
                verbose=2,
            ),
        ],
        log_interval=LOG_INTERVAL,
    )
    print("DONE TRAINING")
    mean_reward, std_reward = evaluate_policy(
        model,
        model.get_env(),
        deterministic=True,
        n_eval_episodes=config["n_eval_episodes"],
    )

    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
    run.finish()
