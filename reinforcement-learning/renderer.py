from collections import defaultdict
from typing import Any, Dict

import gym
import matplotlib.pyplot as plt
from envs.single_oscillator import SingleOscillatorEnv
from stable_baselines3 import DQN, PPO, SAC, TD3, HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from tqdm import tqdm
from utils.configuration import configure_single_env
from utils.env_utils import unnormalise_action

"""
For now do offline rendering, but later we can do online rendering.

"""


class SingleOscillatorRenderer:

    def __init__(self, run_path: str = None):
        self.model = self.load_model(run_path)
        self.env, self.env_args = self.load_env("single")

    def load_env(self, env_id: str) -> gym.Env:
        env_cls, env_args = configure_single_env(
            dict(
                int_time=1e-12,
                sim_time=8e-9,
                delay_time=1e-13,
                fdiff_eps=0.1,
                shape_reward=False,
                max_steps=100,
            )
        )

        env = make_vec_env(env_cls, n_envs=1, env_kwargs=env_args)
        env = VecMonitor(env, filename=None)
        env = VecNormalize(env)
        return env, env_args

    def load_model(self, run_path: str):
        # model_file = wandb.restore("model.zip", run_path=run_path)
        return SAC.load(run_path)

    def single_episode(self):
        obs = self.env.reset()
        data = defaultdict(list)
        while True:
            action, _ = self.model.predict(observation=obs, deterministic=True)
            unaction = unnormalise_action(action[0], self.env_args["control_bounds"])
            obs, reward, done, info = self.env.step(action)
            delta_f = obs["achieved_goal"][0] - obs["desired_goal"][0]
            data["delta_f"].append(delta_f[0])
            for i, k in enumerate(self.env_args["control_bounds"]):
                data[k].append(unaction[i])
            if done:
                break
        return data, info

    def evaluate_model(self, n_eps: int = 50):
        successes = 0
        steps = []
        for _ in tqdm(range(n_eps)):
            _, info = self.single_episode()
            successes += int(info["is_success"])()
            steps.append(info["step"])

        print(f"Success rate: {successes/n_eps}")
        print(f"Mean steps: {sum(steps)/n_eps}")


if __name__ == "__main__":
    renderer = SingleOscillatorRenderer(run_path="cmtj-team/RL-mtj/6kvnd3z3")
    renderer.render_episode()
