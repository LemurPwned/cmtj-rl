import argparse
import copy
import os
import signal
import sys
from multiprocessing import freeze_support

import numpy as np
import utils.configuration as configuration
import yaml
from callbacks.skyrmion_callback import SkyrmionTrajectoryCollectionCallback
from callbacks.skyrmion_mumax_callback import SkyrmionMumaxTrajectoryCollectionCallback
from callbacks.trajectory_callback import SwitchingTrajectoryCollectionCallback
from envs.perp_switching_SOT import collect_n_successful_trajectories, plot_trajectories
from stable_baselines3 import DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tqdm import tqdm
from wandb.integration.sb3 import WandbCallback

import wandb

parser = argparse.ArgumentParser(
    description="Reinforcement learning for spintronic devices"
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
parser.add_argument(
    "-p", "--project", type=str, default="RL-STO", help="W&B project name"
)
parser.add_argument(
    "--entity", type=str, default=None, help="W&B entity (team or username)"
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


def init_wandb(
    group_name: str, exp_name: str, config: dict, project: str = "RL-STO", entity: str = None
):
    run = wandb.init(
        project=project,
        entity=entity,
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
    if env_type == "sto":
        env_cls, env_kwargs = configuration.configure_sto_env(env_config)
    elif env_type == "sensor":
        env_cls, env_kwargs = configuration.configure_sensor_env(env_config)
    elif env_type == "message":
        env_cls, env_kwargs = configuration.configure_message_env(env_config)
    elif env_type == "perp_switching":
        env_cls, env_kwargs = configuration.configure_perp_switching_env(env_config)
    elif env_type == "sot_switching":
        env_cls, env_kwargs = configuration.configure_sot_switching_env(env_config)
    elif env_type == "perp_switching_no_vcma":
        env_cls, env_kwargs = configuration.configure_perp_switching_env_no_vcma(
            env_config
        )
    elif env_type == "skyrmion_box":
        env_cls, env_kwargs = configuration.configure_skyrmion_box_env(env_config)
    elif env_type == "skyrmion_box_mumax":
        env_cls, env_kwargs = configuration.configure_skyrmion_box_env_mumax(env_config)
    else:
        raise ValueError(f"Invalid environment type: {env_type}")
    for k in ("int_time", "sim_time", "delay_time", "per_sample_time"):
        if k in env_kwargs:
            env_kwargs[k] = float(env_kwargs[k])
    # print(env_kwargs)
    env = make_vec_env(
        env_cls, n_envs=config["runtime"].get("num_cpu", 1), env_kwargs=env_kwargs
    )
    env = VecMonitor(env, filename=None)
    env = VecNormalize(env)
    return env


def run_experiment(args):
    config = parse_config(args.config_path)
    config_save_cpy = copy.deepcopy(config)
    if args.dry:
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

    eval_env = create_env(copy.deepcopy(config))
    eval_env.training = False
    eval_env.norm_reward = False
    env = create_env(config)
    run = init_wandb(
        args.group_name, args.exp_name, config, project=args.project, entity=args.entity
    )
    model = create_model(config["net"], env=env, run_id=run.id)

    # Set up signal handler for graceful shutdown
    def signal_handler(signum, frame):
        print(
            "\nReceived interrupt signal. Saving model and environment before exit..."
        )
        try:
            model.save(f"./logs/{run.id}/interrupted.model")
            env.save(f"./logs/{run.id}/interrupted_env.pkl")
            print(f"Model saved as ./logs/{run.id}/interrupted.model")
            print(f"Environment saved as ./logs/{run.id}/interrupted_env.pkl")
        except Exception as e:
            print(f"Error saving model/environment: {e}")
        finally:
            print("Exiting...")
            run.finish()
            sys.exit(0)

    # Register the signal handler
    signal.signal(signal.SIGINT, signal_handler)

    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        deterministic=True,
        n_eval_episodes=config["evaluation"]["n_eval_episodes"],
    )
    print("Before Training")
    print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")

    eval_cfg = config.get("evaluation", None)
    if eval_cfg is None:
        raise ValueError("Evaluation config not found")

    extra_callback = None
    if config_save_cpy["env"]["type"] == "sot_switching":
        extra_callback = SwitchingTrajectoryCollectionCallback(
            run_id=run.id,
            collect_freq=5 * eval_cfg["eval_freq"],
            n_trajectories=100,
            max_attempts=150,
        )
    elif config_save_cpy["env"]["type"] == "skyrmion_box":
        extra_callback = SkyrmionTrajectoryCollectionCallback(
            run_id=run.id,
            collect_freq=eval_cfg["eval_freq"],
            n_trajectories=1,
        )
    elif config_save_cpy["env"]["type"] == "skyrmion_box_mumax":
        extra_callback = SkyrmionMumaxTrajectoryCollectionCallback(
            run_id=run.id,
            collect_freq=eval_cfg["eval_freq"],
            n_trajectories=1,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"./logs/{run.id}/",
        log_path=f"./logs/{run.id}/",
        n_eval_episodes=eval_cfg["n_eval_episodes"],
        eval_freq=eval_cfg["eval_freq"],
        deterministic=True,
        render=eval_cfg.get("render", True),
        callback_after_eval=extra_callback,
    )

    # Save the environment statistics (important for VecNormalize)
    os.makedirs(f"./logs/{run.id}", exist_ok=True)
    env.save(f"./logs/{run.id}/env.pkl")
    # save env config
    config_save_path = f"./logs/{run.id}/env_config.yaml"
    with open(config_save_path, "w") as f:
        yaml.dump(config_save_cpy, f)

    try:
        model = model.learn(
            int(float(config["runtime"]["num_timestamps"])),
            callback=[
                eval_callback,
                WandbCallback(
                    model_save_path=f"./logs/{run.id}",
                    verbose=2,
                ),
            ],
            log_interval=eval_cfg["log_interval"],
        )
        print("DONE TRAINING")

        # Load the best model saved by EvalCallback instead of saving current state
        best_model_path = f"./logs/{run.id}/best_model.zip"
        try:
            loaded_model = model.load(best_model_path, env=env)
            print(f"Loaded best model from {best_model_path}")
        except (FileNotFoundError, ValueError) as e:
            print(f"Could not load best model from {best_model_path} ({e}), using current model")
            loaded_model = model

        # Save the best model to the models directory for consistency
        loaded_model.save(f"models/{run.id}.model")

        _is_success_buffer = []

        def _log_success_callback(locals_, globals_) -> None:
            """
            Callback passed to the `evaluate_policy` function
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
            loaded_model,
            eval_env,
            deterministic=True,
            n_eval_episodes=eval_cfg["n_eval_episodes"],
            callback=_log_success_callback,
        )
        print("-" * 30)
        print("After Training")
        print(f"Success Rate: {np.mean(_is_success_buffer)}")
        print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")

        # if we are in sot mode, collect n successful trajectories
        if config_save_cpy["env"]["type"] == "sot_switching":
            try:
                trajectories = collect_n_successful_trajectories(
                    loaded_model, eval_env, n_trajectories=100, max_attempts=150
                )
                fig = plot_trajectories(trajectories, alpha=0.05)
                # save the figure
                fig.savefig(f"./logs/{run.id}/assembled_trajectories.png")
                wandb.log(
                    {
                        "assembled_trajectories": wandb.Image(
                            f"./logs/{run.id}/assembled_trajectories.png"
                        )
                    }
                )
            except Exception as e:
                print(f"Trajectory collection/plotting failed (non-fatal): {e}")

        _is_success_buffer = []

        def _log_success_callback(locals_, globals_) -> None:
            """
            Callback passed to the `evaluate_policy` function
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

        _is_success_buffer = []
        try:
            # Test loading both model and environment
            test_eval_env_config = yaml.safe_load(open(config_save_path))
            test_eval_env_config["env"]["dry"] = True
            test_env = create_env(test_eval_env_config)
            # test_env = VecNormalize.load(f"./logs/{run.id}/env.pkl", test_eval_env)
            # Set to not update stats during evaluation
            test_env.training = False
            test_env.norm_reward = False

            bare_model = create_model(
                test_eval_env_config["net"], env=test_env, run_id="XXXX"
            )
            test_model = bare_model.load(f"./logs/{run.id}/best_model")

            mean_reward, std_reward = evaluate_policy(
                test_model,
                test_env,
                deterministic=True,
                n_eval_episodes=eval_cfg["n_eval_episodes"],
                callback=_log_success_callback,
            )

            print("-" * 30)
            print("After Training -- loaded with saved env")
            print(f"Success Rate: {np.mean(_is_success_buffer)}")
            print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
        except Exception as e:
            # Best-effort secondary sanity check (main eval above already ran and logged) -
            # not all env classes support every kwarg this reload path assumes (e.g. `dry`),
            # and model reload can hit environment-specific pickling issues.
            print(f"Saved-env reload sanity check failed (non-fatal): {e}")
        run.finish()

    except KeyboardInterrupt:
        # This shouldn't be reached due to signal handler, but keeping as backup
        print("\nTraining interrupted by user.")
        model.save(f"./logs/{run.id}/interrupted.model")
        # Also save environment on interruption
        env.save(f"./logs/{run.id}/interrupted_env.pkl")
        print(f"Model saved as ./logs/{run.id}/interrupted.model")
        print(f"Environment saved as ./logs/{run.id}/interrupted_env.pkl")
        run.finish()
        return


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    print(args)
    run_experiment(args)
