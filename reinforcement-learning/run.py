import argparse
import signal
import sys
from multiprocessing import freeze_support

import numpy as np
import yaml
from stable_baselines3 import DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tqdm import tqdm
from utils.configuration import *
from wandb.integration.sb3 import WandbCallback

import wandb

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
parser.add_argument("-d", "--dry", action="store_true", help="Dry run")
parser.add_argument(
    "-b", "--batch-run", type=int, default=1, help="Set off a batch of randomised runs"
)
parser.add_argument(
    "-s", "--serial", action="store_true", help="Run a batch sequentially"
)


def parse_config(config_path):
    with open(config_path) as f:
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
    seed = net_config.pop("seed", np.random.randint(2**32))
    if seed == "None":
        seed = np.random.randint(2**32)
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
        settings=wandb.Settings(code_dir="."),
    )
    return run


def create_env(config: dict):
    env_config = config["env"]
    env_type = env_config.pop("type")
    if env_type == "toy":
        env_cls, env_kwargs = configure_toy_env(env_config)
    elif env_type == "qfactor":
        env_cls, env_kwargs = configure_qfactor_env(env_config)
    elif env_type == "sto":
        env_cls, env_kwargs = configure_sto_env(env_config)
    elif env_type == "single":
        env_cls, env_kwargs = configure_single_env(env_config)
    elif env_type == "forced":
        env_cls, env_kwargs = configure_forced_env(env_config)
    elif env_type == "sensortoy":
        env_cls, env_kwargs = configure_sensor_toy_env(env_config)
    elif env_type == "sensor":
        env_cls, env_kwargs = configure_sensor_env(env_config)
    elif env_type == "cims":
        env_cls, env_kwargs = configure_cims_env(env_config)
    elif env_type == "message":
        env_cls, env_kwargs = configure_message_env(env_config)
    elif env_type == "calibration":
        env_cls, env_kwargs = configure_calibration_env(env_config)
    elif env_type == "trajectory":
        env_cls, env_kwargs = configure_trajectory_env(env_config)
    elif env_type == "perp_switching":
        env_cls, env_kwargs = configure_perp_switching_env(env_config)
    elif env_type == "perp_switching_no_vcma":
        env_cls, env_kwargs = configure_perp_switching_env_no_vcma(env_config)
    else:
        raise ValueError(f"Invalid environment type: {env_type}")
    for k in ("int_time", "sim_time", "delay_time"):
        if k in env_kwargs:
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
    if args.dry:
        import os

        os.environ["WANDB_MODE"] = "offline"

    if args.batch_run > 1:
        print("Running batch experiments...")
        if not args.serial:
            print("Running experiments in parallel...")
            from multiprocess import Process

            # generate seeds and run experiments
            batch_run_size = args.batch_run
            base_exp_name = args.exp_name
            args.batch_run = 1
            processes = []
            for i in range(batch_run_size):
                config["net"]["seed"] = np.random.randint(2**32)
                args.exp_name = f"{base_exp_name}-{i}-{config['net']['seed']}"
                # run the experiment in a separate process
                print("*" * 30)
                print(f"Running experiment with seed {config['net']['seed']}")
                p = Process(target=run_experiment, args=(args,))
                print("*" * 30)
                p.start()
            for p in tqdm(processes, desc="Running experiments..."):
                p.join()
        else:
            print("Running experiments serially...")
            batch_run_size = args.batch_run
            base_exp_name = args.exp_name
            args.batch_run = 1
            for i in range(batch_run_size):
                config["net"]["seed"] = np.random.randint(2**32)
                args.exp_name = f"{base_exp_name}-{i}-{config['net']['seed']}"
                print("*" * 30)
                print(f"Running experiment with seed {config['net']['seed']}")
                run_experiment(args)
                print("*" * 30)
        return

    env = create_env(config)
    run = init_wandb(args.group_name, args.exp_name, config)
    model = create_model(config["net"], env=env, run_id=run.id)

    # Set up signal handler for graceful shutdown
    def signal_handler(signum, frame):
        print("\nReceived interrupt signal. Saving model before exit...")
        try:
            model.save(f"models/{run.id}_interrupted.model")
            print(f"Model saved as models/{run.id}_interrupted.model")
        except Exception as e:
            print(f"Error saving model: {e}")
        finally:
            print("Exiting...")
            run.finish()
            sys.exit(0)

    # Register the signal handler
    signal.signal(signal.SIGINT, signal_handler)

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
        best_model_save_path=f"./logs/{run.id}/",
        log_path=f"./logs/{run.id}/",
        n_eval_episodes=eval_cfg["n_eval_episodes"],
        eval_freq=eval_cfg["eval_freq"],
        deterministic=True,
        render=True,
    )

    try:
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

        _is_success_buffer = []

        def _log_success_callback(locals_, globals_) -> None:
            """
            Callback passed to the  ``evaluate_policy`` function
            in order to log the success rate (when applicable),
            for instance when using HER.

            :param locals_:
            :param globals_:
            """
            info = locals_["info"]

            if locals_["done"]:
                maybe_is_success = info.get("is_success")
                if maybe_is_success is not None:
                    _is_success_buffer.append(maybe_is_success)

        mean_reward, std_reward = evaluate_policy(
            model,
            env,
            deterministic=True,
            n_eval_episodes=eval_cfg["n_eval_episodes"],
            callback=_log_success_callback,
        )
        print("-" * 30)
        print("After Training")
        print(f"Success Rate: {np.mean(_is_success_buffer)}")
        print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
        model.save(f"models/{run.id}.model")

        _is_success_buffer = []
        loaded_model = model.load(f"models/{run.id}.model")
        mean_reward, std_reward = evaluate_policy(
            loaded_model,
            env,
            deterministic=True,
            n_eval_episodes=eval_cfg["n_eval_episodes"],
            callback=_log_success_callback,
        )

        print("-" * 30)
        print("After Training -- loaded")
        print(f"Success Rate: {np.mean(_is_success_buffer)}")
        print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
        run.finish()

    except KeyboardInterrupt:
        # This shouldn't be reached due to signal handler, but keeping as backup
        print("\nTraining interrupted by user.")
        model.save(f"models/{run.id}_interrupted.model")
        print(f"Model saved as models/{run.id}_interrupted.model")
        run.finish()
        return


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    print(args)
    run_experiment(args)
