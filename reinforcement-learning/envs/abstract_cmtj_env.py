import warnings
from abc import abstractmethod
from typing import Any, Dict, Tuple

import gym
import numpy as np
from utils.env_utils import compute_action_derivatives, unnormalise_action


class AbstractEnv(gym.Env):

    def __init__(
        self,
        max_steps: int,
        control_bounds: dict[str, dict[str, float]],
        observation_bounds: dict[str, dict[str, float]],
        target_bounds: dict[str, float],
        sim_time: float,
        int_time: float,
        delay_time: float,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.counter = 0
        self.max_steps = max_steps

        # time controls
        self.sim_time = sim_time
        self.int_time = int_time
        self.target = target_bounds
        self.start_time = delay_time
        assert self.start_time < self.sim_time, "Delay time must be less than sim time"

        # device controls
        # assert isinstance(control_bounds, OrderedDict)
        self.control_bounds = control_bounds
        self.device = None  # type: ignore

        # action space
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )

        # observation space
        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(observation_bounds),), dtype=np.float32
        )
        self.observation_bounds = observation_bounds
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=self.target["min"],
                    high=self.target["max"],
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=self.target["min"],
                    high=self.target["max"],
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

        # history
        self.current_controls = np.zeros_like(self.action_space.low)  # type: ignore
        self.past_obs = np.zeros_like(obs_vector_space.low)
        self.rng = np.random.default_rng(seed=seed)
        self.previous_action = np.zeros_like(self.action_space.low)

    @abstractmethod
    def reset_device(self, device):
        device.clearLog()

    def continuous_action(self, action):
        """
        Converts the bounded action to the unbounded action.
        Sets control parameters using the unbounded action.
        :param action: bounded action
        :return: unbounded action derivatives
        """
        assert np.logical_and(action >= -1, action <= 1).all()
        unnormalised_action = unnormalise_action(action, self.control_bounds)
        action_ders = compute_action_derivatives(
            list(self.current_controls.values()), unnormalised_action
        )
        self.current_controls = {
            k: unnormalised_action[i] for i, k in enumerate(self.control_bounds)
        }
        return action_ders

    @abstractmethod
    def compute_reward(self, achieved_goal, desired_goal, info):
        raise NotImplementedError

    @abstractmethod
    def compute_observation(self, *args, **kwargs) -> tuple[np.ndarray, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def sample_device_params(self):
        raise NotImplementedError

    @abstractmethod
    def create_device(self, device_params: dict[str, Any]):
        raise NotImplementedError

    @abstractmethod
    def _get_system_state(self, reward):
        raise NotImplementedError

    @abstractmethod
    def set_controls(self, current_control_params):
        raise NotImplementedError

    def render(self, mode="human"): ...

    def step(self, action):
        self.counter += 1
        action_derivatives = self.continuous_action(action)
        self.simulate()
        obs, meta = self.compute_observation(*action_derivatives)
        self.past_obs = obs
        obs_vector = self._get_obs(obs, meta["achieved_goal"], self.target_sample)
        info = self.create_info(meta)
        # enhance for reward
        info = {
            **info,
            "action": action,
            "previous_action": self.previous_action,
        }
        reward = self.compute_reward(
            obs_vector["achieved_goal"], obs_vector["desired_goal"], info
        )
        done, truncated = self._get_system_state(reward=reward)
        # enhance for full info
        info = {
            **info,
            "is_success": done and not truncated,
            "TimeLimit.truncated": truncated,
        }
        self.previous_action = action
        return obs_vector, reward, done, info

    def simulate(self) -> None:
        self.set_controls(self.current_controls)
        self.reset_device(self.device)
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)

    def _get_obs(self, normed_obs, achieved, target):
        return {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": target,
        }

    def sample_control_params(self):
        return {
            k: self.rng.uniform(
                low=self.control_bounds[k]["min"], high=self.control_bounds[k]["max"]
            )
            for k in self.control_bounds
        }

    def sample_target(self):
        return self.rng.uniform(low=self.target["min"], high=self.target["max"])

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed=seed)

    def create_info(self, meta={}):
        info = {
            **self.current_controls,
            "step": self.counter,
            "max_steps": self.max_steps,
            **meta,
        }
        return info

    def reset(self, seed=None, options=None) -> np.ndarray:
        super().reset(seed=seed, options=options)
        self.counter = 0
        self.device_params = self.sample_device_params()
        self.device = self.create_device(self.device_params)
        self.target_sample = self.sample_target()

        # sample initial control parameters
        self.current_controls = self.sample_control_params()
        self.simulate()
        info = self.create_info()
        info = {**info, "target_sample": self.target_sample, **self.device_params}
        # set initial derivatives to 0 for the first step
        init_ders = np.zeros_like(self.action_space.low)
        obs, meta = self.compute_observation(*init_ders)
        info = {
            **info,
            **meta,
            "action": np.zeros_like(init_ders),  # it's 0
            "previous_action": np.zeros_like(init_ders),
        }
        self.past_obs = obs
        obs_vector = self._get_obs(obs, meta["achieved_goal"], self.target_sample)
        reward = self.compute_reward(
            obs_vector["achieved_goal"], obs_vector["desired_goal"], info
        )
        done, truncated = self._get_system_state(reward=reward)
        if done or truncated:
            warnings.warn("Reset simulation failed: done or truncated")
        return obs_vector
