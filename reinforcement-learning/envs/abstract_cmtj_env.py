import gym
import numpy as np
from typing import Dict, Any, Callable
import warnings
from utils.env_utils import create_bins


class AbstractEnv(gym.Env):
    def __init__(self, max_steps: int, control_params: Dict[str, Any]) -> None:
        super().__init__()
        self.counter = 0
        self.max_steps = max_steps
        self.control_params = control_params
        self.params = create_bins(self.control_params)
        self.device = None  # type: ignore
        self.reset_device: Callable = lambda device: device.clearLog()

    def continuous_action(self, action):
        raise NotImplementedError

    def compute_reward(self, achieved_goal, desired_goal, info):
        raise NotImplementedError

    def compute_observation(self, *args, **kwargs):
        ...

    def sample_device_params(self):
        raise NotImplementedError

    def create_device(self, device_params):
        raise NotImplementedError

    def step(self, action):
        self.counter += 1
        action_derivatives = self.continuous_action(action)
        self.set_controls(self.control_params)
        self.simulate()
        achieved, obs = self.compute_observation(*action_derivatives)
        obs_vector = self._get_obs(obs, achieved, self.target)
        info = self.create_info()
        reward = self.compute_reward(
            obs_vector["achieved_goal"], obs_vector["desired_goal"], info
        )
        done, truncated = self._get_system_state(reward=reward)
        info = {
            **info,
            "is_success": done and not truncated,
            "TimeLimit.truncated": truncated,
        }
        return obs_vector, reward, done, info

    def simulate(self) -> None:
        self.reset_device(self.device)
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)

    def _get_obs(self, normed_obs, achieved, target):
        return {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": target,
        }

    def _get_system_state(self, reward):
        raise NotImplementedError

    def sample_control_params(self):
        return {
            k: self.rng.uniform(
                low=self.control_params[k]["min"], high=self.control_params[k]["max"]
            )
            for k in self.control_params
        }

    def sample_target(self):
        return self.rng.uniform(low=self.target["min"], high=self.target["max"])

    def set_controls(self, current_control_params):
        raise NotImplementedError

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed=seed)

    def create_info(self):
        info = {
            **self.control_parameters,
            "step": self.counter,
            "max_steps": self.max_steps,
        }
        return info

    def reset(self):
        self.device_params = self.sample_device_params()
        self.device = self.create_device(self.device_params)
        self.target = self.sample_target()
        info = self.create_info()
        info = {**info, "target": self.target}
        achieved, obs = self.compute_observation(0, 0, 0, 0)
        obs_vector = self._get_obs(obs, achieved, self.target)
        reward = self.compute_reward(
            obs_vector["achieved_goal"], obs_vector["desired_goal"], info
        )
        done, truncated = self._get_system_state(reward=reward)
        if done or truncated:
            warnings.warn("Reset simulation failed: done or truncated")
        return obs_vector
