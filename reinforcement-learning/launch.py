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

# os.environ["WANDB_MODE"] = "offline"

# GROUP_NAME = "SAC-baseline"
# NAME = "SAC-varfield-new-dervs-larger-angles-no-shape"
ALG= 'SAC'
ALG = 'PPO'
GROUP_NAME = f"{ALG}-baseline-test-single"
NAME = f"{ALG}-new-env-test"
# env_type = "forced"
env_type = "single"


ENABLE_HER = False
goal_selection_strategy = GoalSelectionStrategy.FUTURE

MAX_STEPS = 100
LOG_INTERVAL = 100
DEVICE = "cpu"
env_kwargs = {
    "int_time": 1e-12,
    "sim_time": 8e-9,
    "fdiff_eps": 0.1,
    # "discrete_action_agent": False,
    "shape_reward": False,
    "max_steps": MAX_STEPS,
}
if env_type == "single":
    PROJECT = "RL-mtj"
    max_freq = 28e9
    MAX_F = 30e9
    target_bounds = {
        "min": 8e9,
        "max": max_freq,
    }
    # control bounds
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

    env_cls = SingleOscillatorEnv
    env_kwargs["max_frequency"] = MAX_F
    env_kwargs["fdiff_eps"] = 0.1
    env_kwargs["control_bounds"] = control_bounds
    env_kwargs["observation_bounds"] = observation_bounds
    env_kwargs["target_bounds"] = target_bounds
    env_kwargs["delay_time"] = 0.1 * env_kwargs["sim_time"]

elif env_type == "forced":
    PROJECT = "RL-mtj"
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
            "max": 60e9,
        },
        "approx_q": {
            "min": 0,
            "max": 100,
        },
    }

    env_cls = ForcedOscillatorEnv
    env_kwargs["max_frequency"] = 60e9
    env_kwargs["fdiff_eps"] = 0.1
    env_kwargs["control_bounds"] = control_bounds
    env_kwargs["observation_bounds"] = observation_bounds
    env_kwargs["target_bounds"] = target_bounds
    env_kwargs["delay_time"] = 0.1 * env_kwargs["sim_time"]


elif env_type == "coupled":
    PROJECT = "RL-mtj-coupled"
    env_cls = CoupledOscillatorEnv
elif env_type == "toy":
    PROJECT = "RL-mtj-toy"
    env_kwargs = {
        "size": 500,
        "include_derivative": True,
        "phase_action": True,
        "harmonics": 3,
        "obs_noise_std": 0.08,
        "max_steps": MAX_STEPS,
    }
else:
    raise ValueError(f"Unknown env type {env_type}")
if ALG == "SAC":
    net_config = {
        "gamma": 0.98,
        "learning_rate": 2e-3,
        # "learning_rate": 0.006261087280821228,
        # "batch_size": 128,
        # "buffer_size": 100000,
        "buffer_size": 50000,
        # "exploration_final_eps": 0.007400665335309409,
        # "exploration_fraction": 0.4680459255361782,
        "target_update_interval": 1000,
        "learning_starts": 1000,
        # "learning_starts": 0,
        "policy_kwargs": dict(net_arch=[64, 64]),
        # "exploration_fraction": 0.08,
        # "exploration_final_eps": 0.07,
        # "target_update_interval": 600,
        # "learning_starts": 1000,
        # "buffer_size": 10000,
        # "gamma": 0.9999,
        # "batch_size": 512,
        # "learning_rate": 1e-4,
        # "policy_kwargs": dict(net_arch=[64, 64]),
        "tau": 0.01,
        "seed": 2,
        "device": DEVICE,
    }
elif ALG == "PPO":
    net_config = {
        "gamma": 0.98,
        "learning_rate": 2e-3,
                "seed": 2,
                        "policy_kwargs": dict(net_arch=[64, 64]),

        "device": DEVICE,
    }
train_freq = 1
gradient_steps = -1

num_cpu = 1  # Number of processes to use
config = {
    "max_steps": MAX_STEPS,
    **net_config,
    "eval_episodes": 50,
    "env_kwargs": env_kwargs,
    "env_cls": str(env_cls),
}
num_episodes = int(1.2e6)
if __name__ == "__main__":
    freeze_support()

    config["eval_episodes"] = 30
    eval_period = 5 * LOG_INTERVAL

    env = make_vec_env(env_cls, n_envs=num_cpu, env_kwargs=env_kwargs)
    # env = env_cls(**env_kwargs)
    env = VecMonitor(env, filename=None)
    env = VecNormalize(env)

    run = wandb.init(
        project=PROJECT,
        group=GROUP_NAME,
        name=NAME,
        config=config,
        sync_tensorboard=True,
        save_code=True,
    )
    extra_args = {}
    policy = "MlpPolicy"
    policy = "MultiInputPolicy"
    if ENABLE_HER:
        extra_args = dict(
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=4,
                goal_selection_strategy=goal_selection_strategy,
            ),
        )
    # switch case 
    model = None 
    if ALG == "SAC":
        model = SAC(
            policy,
            env,
            verbose=1,
            tensorboard_log=f"runs/{run.id}",
            **net_config,
            **extra_args,
        )
    elif ALG == "PPO":
        model = PPO(
            policy,
            env,
            verbose=1,
            tensorboard_log=f"runs/{run.id}",
            **net_config,
            **extra_args,
        )
    else:
        raise ValueError(f"Underspecified algorithm: {ALG}")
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
        n_eval_episodes=config["eval_episodes"],
    )

    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
    run.finish()
