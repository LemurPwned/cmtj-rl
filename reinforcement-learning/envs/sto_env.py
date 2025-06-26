from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from cmtj import *
from cmtj.utils import *
from envs.abstract_cmtj_env import AbstractEnv
from parameters.mtj_params import (
    Ku1_range,
    Ku1_range_sto,
    Ms1_range,
    create_junction_single,
)
from utils.env_utils import *
from utils.processing import compute_normalized_qfactor, postprocess_log

import wandb

"""
See if
1. it learns to synchronise
2. it learns to synchronise at lowest possible energy
"""


@dataclass
class QFactorRewardWeight:
    qfactor_scale: float = 1e6  # if enabled
    punish_reward: float = 1  # is subtracted
    low_frequency_punishment: float = -10
    synch_reward: float = 100
    timeout_punishment: float = -200
    action_der_ratio: float = 1


@dataclass
class SynchOnlyRewardWeight:
    qfactor_scale: float = 0  # if enabled
    punish_reward: float = 0  # is subtracted
    low_frequency_punishment: float = -10
    synch_reward: float = 100
    timeout_punishment: float = -200
    action_der_ratio: float = 0


@dataclass
class ShapedRewardWeight:
    qfactor_scale: float = 0  # if enabled
    punish_reward: float = 1  # is subtracted
    low_frequency_punishment: float = -10
    synch_reward: float = 100
    timeout_punishment: float = -200
    action_der_ratio: float = 10


class STOEnv(AbstractEnv):
    def __init__(
        self,
        max_steps: int,
        control_bounds: dict[str, dict[str, float]],
        observation_bounds: dict[str, dict[str, float]],
        target_bounds: dict[str, float],
        sim_time: float,
        int_time: float,
        delay_time: float,
        fdiff_eps: float = 0.1,
        ratio: float = 0.2,
        reward_type: Literal["synch", "shaped", "qfactor"] = "synch",
        max_frequency: float = 40e9,
        verbose_return: bool = False,
    ) -> None:
        super().__init__(
            max_steps=max_steps,
            control_bounds=control_bounds,
            target_bounds=target_bounds,
            observation_bounds=observation_bounds,
            sim_time=sim_time,
            int_time=int_time,
            delay_time=delay_time,
        )
        self.ratio = ratio
        self.fdiff_eps = fdiff_eps
        self.max_frequency = max_frequency

        # reward parameters
        self.prev_shaping = None
        self.prev_fdiff = None
        if reward_type in ("shaped", "qfactor"):
            self.shape_reward = True
        else:
            self.shape_reward = False
        self.target_norm_fn = np.abs
        self.verbose_return = verbose_return
        self.hidden_state = {
            "f1": 0,
        }
        self.DONE_SIGNAL = False
        if reward_type == "synch":
            self.reward_weights = SynchOnlyRewardWeight()
        elif reward_type == "shaped":
            self.reward_weights = ShapedRewardWeight()
        elif reward_type == "qfactor":
            self.reward_weights = QFactorRewardWeight()
        else:
            raise NotImplementedError(f"Reward type {reward_type} not implemented")

    def sample_device_params(self) -> dict[str, float]:
        return {
            "Ms1": self.rng.choice(Ms1_range),
            "Ku1": self.rng.choice(Ku1_range),
        }

    def _get_system_state(self, reward):
        done, truncated = False, False
        if (reward == self.reward_weights.synch_reward) or self.DONE_SIGNAL:
            done = True
        elif reward == self.reward_weights.timeout_punishment:
            truncated = True
            done = True
        return done, truncated

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Same as gym FetchReach environment.
        Both achieved and desired are to be passed in Hz
        """
        self.DONE_SIGNAL = False
        agoal = achieved_goal / 1e9
        dgoal = desired_goal / 1e9
        abs_dif = np.abs(agoal - dgoal)
        if isinstance(achieved_goal, float):
            # action_mag = np.asarray([info.get("action_magnitude", 0)])
            action = np.asarray([info["action"]])
            action_prev = np.asarray([info["previous_action"]])
            step = np.asarray([info.get("step", 0)])
            qfactor = np.asarray([info.get("qfactor", 0)])
            # we need to make sure that the shapes are the same
            # otherwise argwhere won't work correctly
            abs_dif = np.asarray([abs_dif])
            N = 1
        else:
            # action_mag = np.asarray([dat.get("action_magnitude", 0) for dat in info])
            action = np.asarray([dat["action"] for dat in info])
            action_prev = np.asarray([dat["previous_action"] for dat in info])
            step = np.asarray([dat.get("step", 0) for dat in info])
            qfactor = np.asarray([dat.get("qfactor", 0) for dat in info])
            N = len(achieved_goal)
        action_der = action - action_prev
        action_der_mag_punishment = np.power(action_der, 2).sum(axis=1)
        reward_vec = (
            np.zeros(N, dtype=np.float32)
            - self.reward_weights.action_der_ratio * action_der_mag_punishment
        )
        indx_synch = np.argwhere(abs_dif <= self.fdiff_eps).ravel()
        indx_timeout = np.argwhere(step >= self.max_steps).ravel()
        indx_low_freq = np.argwhere(agoal < self.fdiff_eps).ravel()
        reward_vec[indx_synch] = self.reward_weights.synch_reward
        reward_vec[indx_timeout] = self.reward_weights.timeout_punishment
        reward_vec[indx_low_freq] = self.reward_weights.low_frequency_punishment
        remaining_indx = np.setdiff1d(
            np.arange(N), np.concatenate([indx_synch, indx_low_freq, indx_timeout])
        )
        d = self.target_norm_fn(agoal - dgoal)
        if indx_synch.size > 0:
            reward_vec[indx_synch] += (
                self.reward_weights.qfactor_scale * qfactor[indx_synch]
            )
            # todo fix later for batching
            self.DONE_SIGNAL = True
        if isinstance(d, float):
            d = np.asarray([d])
        else:
            d = d.ravel()

        if self.shape_reward:
            reward_vec[remaining_indx] -= d[remaining_indx]
        else:
            reward_vec[
                remaining_indx
            ] -= self.reward_weights.punish_reward * np.ones_like(remaining_indx)

        if isinstance(achieved_goal, float):
            return reward_vec[0]
        return reward_vec

    def step(self, action):
        obs, reward, done, info = super().step(action)
        extra_info = {
            "qfactor": self.hidden_state["qfactor"],
            "freq": self.hidden_state["f1"] / 1e9,
            "target": self.target_sample / 1e9,
        }

        try:
            wandb.log(extra_info)
        except Exception:
            ...
        return obs, reward, done, info

    def compute_observation(
        self, *action_derivatives
    ) -> tuple[np.ndarray, float, dict]:
        """Args are action derivatives"""
        log = self.device.getLog()
        # compute frequency difference
        amp, fmax1, freqs = postprocess_log(
            log, self.start_time, self.int_time, self.max_frequency, "R"
        )
        try:
            q_factor = compute_normalized_qfactor(freqs, amp)
        except Exception:
            q_factor = 0
        fdiff = abs(fmax1 - self.target_sample)
        der_fdiff = 0
        if self.prev_fdiff is not None:
            der_fdiff = fdiff - self.prev_fdiff
        self.prev_fdiff = fdiff

        df1 = abs(fmax1 - self.hidden_state["f1"])
        self.hidden_state["f1"] = fmax1
        self.hidden_state["qfactor"] = q_factor
        # compute the derivatves wrt the action parameters
        derivatives = [
            der_fdiff / dparam if dparam != 0 else 0 for dparam in action_derivatives
        ]

        # update hidden state
        obs = np.asarray(
            [
                *list(self.current_controls.values()),
                *derivatives,
                df1,
                fmax1,
                fdiff,
            ],
            dtype=np.float32,
        ).squeeze()
        meta = {
            "achieved_goal": fmax1,
            "fdiff": fdiff,
            "f1": fmax1,
            "qfactor": q_factor,
            "desired_goal": self.target_sample,
        }
        obs = normalise_observation(obs, self.observation_bounds)
        if self.verbose_return:
            meta["amp"] = amp
            meta["freqs"] = freqs
            meta["params"] = self.device_params
        return obs, meta

    def reset_device(self, device):
        device.setLayerMagnetisation("free", CVector(0.1, 0.1, 0.9))
        device.clearLog()

    def continuous_action(self, action):
        return super().continuous_action(action)

    def create_device(self, device_params: dict[str, Any]) -> Any:
        self.device = create_junction_single(**device_params)
        return self.device

    def set_controls(self, current_control_params):
        self.device.setLayerCurrentDriver(
            "all",
            constantDriver(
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
                constantDriver(H.x),
                constantDriver(H.y),
                constantDriver(H.z),
            ),
        )
