from typing import Any

import gym
import numpy as np
from cmtj import *
from cmtj.utils import FieldScan
from parameters.mtj_params import create_junction_single
from utils.env_utils import normalise_observation, unnormalise_action
from utils.processing import compute_normalized_qfactor, postprocess_log

import wandb


class QfactorEnv(gym.Env):

    def __init__(
        self,
        max_steps: int,
        int_time: float = 1e-12,
        sim_time: float = 20e-9,
        start_time: float = 10e-9,
        debug: bool = False,
    ):
        self.max_steps = max_steps
        self.int_time = int_time
        self.sim_time = sim_time
        self.counter = 0
        self.device = None
        self.start_time = start_time

        self.debug = debug
        self.device_bounds = {
            "K": {"min": 0.3e6, "max": 0.5e6},
            "Ms": {"min": 0.9, "max": 1.2},
        }

        self.control_bounds = {
            "current_density": {"min": 1e8, "max": 1e11},
            "field_magnitude": {"min": 15e3, "max": 300e3},
            "theta": {"min": 1, "max": 89},
            "phi": {"min": 1, "max": 89},
        }
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )
        self.observation_bounds = {
            "qfactor": {"min": 0, "max": 10000},
            "d_qfactor": {"min": -10000, "max": 10000},
        }

        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.observation_bounds),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=0,
                    high=10000,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=0,
                    high=10000,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.prev_qfactor = 0

    def run_simulation(self, reset_init_condition=False):
        self.device.clearLog()
        self.set_controls(self.current_controls)
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)
        return self.device.getLog()

    def continuous2real(self, action: np.ndarray) -> dict[str, float]:
        unnormalised_action = unnormalise_action(action, self.control_bounds)
        return {
            "current_density": unnormalised_action[0],
            "field_magnitude": unnormalised_action[1],
            "theta": unnormalised_action[2],
            "phi": unnormalised_action[3],
        }

    def set_controls(self, current_control_params):
        self.device.setLayerCurrentDriver(
            "all",
            ScalarDriver.getConstantDriver(
                -current_control_params["current_density"],
            ),
        )
        H = FieldScan.angle2vector(
            theta=current_control_params["theta"],
            phi=current_control_params["phi"],
            amplitude=current_control_params["field_magnitude"],
        )
        self.device.setLayerExternalFieldDriver(
            "all",
            AxialDriver(
                ScalarDriver.getConstantDriver(H.x),
                ScalarDriver.getConstantDriver(H.y),
                ScalarDriver.getConstantDriver(H.z),
            ),
        )

    def step(self, action: Any) -> tuple[Any, float, bool, dict]:
        self.current_controls = self.continuous2real(action)
        action_mag_punishment = np.power(action, 2).sum() / self.action_space.shape[0]
        normed_obs, q_factor = self.compute_observation(True)
        extra_info = {
            "step_action_mag_punishment": action_mag_punishment,
            "step_qfactor": q_factor,
        }
        try:
            wandb.log(extra_info)
        except Exception:
            ...

        reward = -0.0 * action_mag_punishment + 10 * q_factor

        obs = {
            "observation": normed_obs,
            "achieved_goal": np.array([q_factor]),
            "desired_goal": np.array([1e10]),
        }
        self.counter += 1
        done, truncated = False, False
        if self.counter > self.max_steps:
            done = True

        return (
            obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "steps": self.counter,
                **extra_info,
            },
        )

    def compute_observation(self, return_params=False):
        log = self.run_simulation()
        # compute frequency difference
        amp, _, freqs = postprocess_log(log, self.start_time, self.int_time, 50e9, "R")
        try:
            q_factor = compute_normalized_qfactor(freqs, amp)
            if np.isnan(q_factor):
                q_factor = 0
        except Exception:
            q_factor = 0

        d_qfactor = 0
        if self.prev_qfactor is not None:
            d_qfactor = q_factor - self.prev_qfactor
        self.prev_qfactor = q_factor
        obs = np.array(
            [
                np.clip(
                    q_factor,
                    self.observation_bounds["qfactor"]["min"],
                    self.observation_bounds["qfactor"]["max"],
                ),
                np.clip(
                    d_qfactor,
                    self.observation_bounds["d_qfactor"]["min"],
                    self.observation_bounds["d_qfactor"]["max"],
                ),
            ],
            dtype=np.float32,
        )
        normed_obs = normalise_observation(obs, self.observation_bounds)
        if return_params:
            return normed_obs, q_factor
        return normed_obs

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0
        self.current_controls = {
            "current_density": 0,
            "field_magnitude": 0,
            "theta": 0,
            "phi": 0,
        }
        self.Ms = self.np_random.uniform(
            self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
        )
        self.K = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )

        self.device = create_junction_single(self.Ms, self.K)
        normed_obs, q_factor = self.compute_observation(True)
        return {
            "observation": normed_obs,
            "achieved_goal": np.array([q_factor]),
            "desired_goal": np.array([1e10]),
        }
