import argparse
import yaml
from multiprocessing import freeze_support

import wandb
from envs.toy_env import ToyEnv
from envs.single_oscillator import SingleOscillatorEnv
from envs.forced_oscillator import ForcedOscillatorEnv
from stable_baselines3 import DQN, HerReplayBuffer, PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy
from wandb.integration.sb3 import WandbCallback


parser = argparse.ArgumentParser(
    description="Reinforcement learning for MTJ oscillators"
)
parser.add_argument("exp_name", type=str, help="Experiment name")
parser.add_argument("group_name", type=str, help="Group name")
parser.add_argument(
    "-c",
    "--config-path",
    type=str,
    default=None,
    help="Path to config file (default: None)",
)


def configure_toy_env(env_config: dict):
    init_config = {
        "size": 500,
        "include_derivative": True,
        "phase_action": True,
        "harmonics": 3,
        "obs_noise_std": 0.08,
        "max_steps": 100,
    }
    return (ToyEnv, init_config | env_config)


def configure_single_env(env_config: dict):
    MAX_F = 30e9
    target_bounds = {
        "min": 8e9,
        "max": MAX_F,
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
    init_config = {
        "max_frequency": MAX_F,
        "fdiff_eps": 0.1,
        "control_bounds": control_bounds,
        "observation_bounds": observation_bounds,
        "target_bounds": target_bounds,
    }
    return SingleOscillatorEnv, init_config | env_config


def configure_forced_env(env_config: dict):
    MAX_F = 60e9
    target_bounds = {
        "min": 3e9,
        "max": 12e9,
    }
    # control bounds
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

    # observation bounds
    observation_bounds = {
        **control_bounds,
        "fsync": {
            "min": 0,
            "max": MAX_F,
        },
        "approx_q": {
            "min": 0,
            "max": 100,
        },
    }
    init_config = {
        "max_frequency": MAX_F,
        "control_bounds": control_bounds,
        "observation_bounds": observation_bounds,
        "target_bounds": target_bounds,
    }
    return ForcedOscillatorEnv, init_config | env_config


def parse_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_model(net_config, env, run_id):
    net_type = net_config.pop("type").lower()
    extra_args = net_config.pop("extra_args", {})
    if net_type == "dqn":
        net_cls = DQN
    elif net_type == "sac":
        net_cls = SAC
    elif net_type == "td3":
        net_cls = TD3
    elif net_type == "ppo":
        net_cls = PPO
    else:
        raise ValueError(f"Invalid network type: {net_type}")
    for k in ("learning_rate", "gamma"):
        if k in net_config:
            net_config[k] = float(net_config[k])
    return net_cls(
        **net_config,
        **extra_args,
        env=env,
        tensorboard_log=f"runs/{run_id}",
    )


def init_wandb(group_name: str, exp_name: str, config: dict):
    run = wandb.init(
        project="RL-MTJ",
        group=group_name,
        name=exp_name,
        config=config,
        sync_tensorboard=True,
        save_code=True,
        settings=wandb.Settings(code_dir=".")
    )
    return run


def create_env(config: dict):
    env_config = config["env"]
    env_type = env_config.pop("type")
    if env_type == "toy":
        env_cls, env_kwargs = configure_toy_env(env_config)
    if env_type == "single":
        env_cls, env_kwargs = configure_single_env(env_config)
    elif env_type == "forced":
        env_cls, env_kwargs = configure_forced_env(env_config)
    else:
        raise ValueError(f"Invalid environment type: {env_type}")
    for k in ("int_time", "sim_time", "delay_time"):
        env_kwargs[k] = float(env_kwargs[k])
    print(env_kwargs)
    env = make_vec_env(
        env_cls, n_envs=config["runtime"].get("num_cpu", 1), env_kwargs=env_kwargs
    )
    env = VecMonitor(env, filename=None)
    env = VecNormalize(env)
    return env


def run_experiment(args):
    config = parse_config(args.config_path)
    env = create_env(config)
    run = init_wandb(args.group_name, args.exp_name, config)
    model = create_model(config["net"], env=env, run_id=run.id)
    mean_reward, std_reward = evaluate_policy(
        model,
        model.get_env(),
        deterministic=True,
        n_eval_episodes=config["evaluation"]["n_eval_episodes"],
    )
    print("Before Training")
    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")

    eval_cfg = config.get("evaluation", None)
    if eval_cfg is None:
        raise ValueError("Evaluation config not found")

    eval_callback = EvalCallback(
        model.get_env(),
        best_model_save_path="./logs/",
        log_path="./logs/",
        n_eval_episodes=eval_cfg["n_eval_episodes"],
        eval_freq=eval_cfg["eval_freq"],
        deterministic=True,
        render=False,
    )
    model.learn(
        int(float(config["runtime"]["num_episodes"])),
        callback=[
            eval_callback,
            WandbCallback(
                model_save_path=f"models/{run.id}",
                verbose=2,
            ),
        ],
        log_interval=eval_cfg["log_interval"],
    )
    print("DONE TRAINING")
    mean_reward, std_reward = evaluate_policy(
        model,
        model.get_env(),
        deterministic=True,
        n_eval_episodes=eval_cfg["n_eval_episodes"],
    )

    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
    run.finish()


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    print(args)
    run_experiment(args)
