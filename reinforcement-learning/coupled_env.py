import warnings
from typing import Tuple, Union

import gym
import numpy as np
from cmtj import AxialDriver, CVector, ScalarDriver
from cmtj.stack import SeriesStack
from cmtj.utils import FieldScan
from single_mtj_env import (
    ActionSpace,
    Ku1_range,
    Ms1_range,
    SingleOscillatorEnv,
    create_bins,
    create_junction,
    opt_params,
    opt_params2,
)
from utils.rewards import qfactor_reward
from utils.processing import postprocess_log
from copy import deepcopy

CURRENT_DISC = 100
FIELD_DISC = 100
COUPLING_DISC = 100
ANGLE_DISC = 100
control_params = {
    "coupling": {"min": -0.1, "max": 0.1, "disc": COUPLING_DISC},
    "current": {"min": 1e10, "max": 15e10, "disc": CURRENT_DISC},
    "field": {"min": 50e3, "max": 800e3, "disc": FIELD_DISC},
    "theta": {
        "min": 0,
        "max": 90,
        "disc": ANGLE_DISC,
    },
    "phi": {
        "min": 0,
        "max": 90,
        "disc": ANGLE_DISC,
    },
}

N = 100
Ms1_range = np.concatenate(
    (
        np.linspace(0.88, opt_params["Ms1"], N),
        np.linspace(opt_params["Ms1"] + 0.005, 0.99, N),
    )
)
Ku1_range = np.concatenate(
    (
        np.linspace(0.25e6, opt_params["Ku1"], N),
        np.linspace(opt_params["Ku1"] + 0.01e6, 0.55e6, N),
    )
)


def reset_stack(stack):
    for junction_id in range(2):
        stack.setMagnetistation(junction_id, "free", CVector(0.1, 0.1, 0.9))
        stack.setMagnetistation(junction_id, "bottom", CVector(1.0, 0, 0))
        stack.clearLogs()
    stack.clearLogs()


class CoupledOscillatorEnv(SingleOscillatorEnv):
    def __init__(
        self,
        int_time: float = 1e-13,
        sim_time: float = 5e-9,
        fdiff_eps: float = 0.1,
        max_steps: int = 300,
        shape_reward: bool = True,
        discrete_action_agent: bool = False,
        seed=42,
        fft_ratio=0.1,
        tau: int = 30,
        max_frequency: float = 100000000000,
    ) -> None:
        super().__init__(
            int_time,
            sim_time,
            fdiff_eps,
            max_steps,
            shape_reward,
            discrete_action_agent,
            seed,
            fft_ratio,
            tau,
            max_frequency,
        )
        self.params = create_bins(control_params)
        self.control_parameters = {
            "coupling": 0,
            "current": 0,
            "field": 0,
            "theta": 0,
            "phi": 0,
        }
        if discrete_action_agent:
            self.action_space = gym.spaces.Discrete(6)
        else:
            self.action_space = gym.spaces.Box(
                low=-1, high=1, shape=(5,), dtype=np.float32
            )
        self.observation_space = gym.spaces.Box(
            low=-1, high=1, shape=(9,), dtype=np.float32
        )

    def create(self, opt_params_loc) -> SeriesStack:
        j1 = create_junction(**opt_params)
        j2 = create_junction(**opt_params_loc)
        stack = SeriesStack([j1, j2])
        stack.setCouplingStrength(0)
        stack.setCoupledCurrentDriver(ScalarDriver.getConstantDriver(0))
        return stack

    def step(
        self, action: Union[np.ndarray, int]
    ) -> Tuple[np.ndarray, float, bool, dict]:
        return super().step(action)

    def set_field_current(self):
        self.stack.setCoupledCurrentDriver(
            ScalarDriver.getConstantDriver(-self.control_parameters["current"])
        )
        H = FieldScan.angle2vector(
            theta=self.control_parameters["theta"],
            phi=self.control_parameters["phi"],
            amplitude=self.control_parameters["field"],
        )
        self.stack.setExternalFieldDriver(
            AxialDriver(
                ScalarDriver.getConstantDriver(H.x),
                ScalarDriver.getConstantDriver(H.y),
                ScalarDriver.getConstantDriver(H.z),
            ),
        )
        self.stack.setCouplingStrength(self.control_parameters["coupling"])

    def _unnormalise_action_param(self, action: np.ndarray, param: str) -> np.ndarray:
        """
        For continuous actions:
        0 - field
        1 - current
        2 - coupling
        """
        real_action = (action + 1) / 2
        return self.params[param]["min"] + real_action * (
            self.params[param]["max"] - self.params[param]["min"]
        )

    def unnormalise_action(self, action: np.ndarray) -> np.ndarray:
        """
        For continuous actions:
        0 - field
        1 - current
        2 - coupling
        """
        return np.asarray(
            [
                self._unnormalise_action_param(action[0], "field"),
                self._unnormalise_action_param(action[1], "current"),
                self._unnormalise_action_param(action[2], "coupling"),
                self._unnormalise_action_param(action[3], "theta"),
                self._unnormalise_action_param(action[4], "phi"),
            ]
        )

    def continuous_action(self, action):
        assert np.logical_and(action >= -1, action <= 1).all()
        action = self.unnormalise_action(action)
        dh = action[0] - self.control_parameters["field"]
        dj = action[1] - self.control_parameters["current"]
        self.control_parameters["field"] = action[0]
        self.control_parameters["current"] = action[1]
        self.control_parameters["coupling"] = action[2]
        self.control_parameters["theta"] = action[3]
        self.control_parameters["phi"] = action[4]
        return dh, dj

    def discrete_action(self, action):
        dj, dh = 0, 0
        prev_params = deepcopy(self.control_parameters)
        if action == ActionSpace.INCREASE_CURRENT:
            self.control_parameters["current"] += self.params["current"]["inc"]
        elif action == ActionSpace.DECREASE_CURRENT:
            self.control_parameters["current"] -= self.params["current"]["inc"]
        elif action == ActionSpace.INCREASE_FIELD:
            self.control_parameters["field"] += self.params["field"]["inc"]
        elif action == ActionSpace.DECREASE_FIELD:
            self.control_parameters["field"] -= self.params["field"]["inc"]
        elif action == ActionSpace.INCREASE_COUPLING:
            self.control_parameters["coupling"] += self.params["coupling"]["inc"]
        elif action == ActionSpace.DECREASE_COUPLING:
            self.control_parameters["coupling"] -= self.params["coupling"]["inc"]
        else:
            raise ValueError(f"Action not defined: {action}")
        self.control_parameters = self.clip_params(self.control_parameters)
        dh = self.control_parameters["field"] - prev_params["field"]
        dj = self.control_parameters["current"] - prev_params["current"]
        return dh, dj

    def simulate(self, dj, dh) -> Tuple[np.ndarray, float, bool, bool]:
        # reset the stack to preserve Markov assumption
        reset_stack(self.stack)
        self.stack.runSimulation(
            self.sim_time,
            self.int_time,
            self.int_time,
        )
        obs = self.compute_observation(dj, dh)

        done, truncated = False, False
        f1 = self.hidden_state["f1"] / 1e9
        f2 = self.hidden_state["f2"] / 1e9
        fdiff = self.hidden_state["fdiff"] / 1e9
        reward = 0
        reward -= self.punish_reward
        # punish for high coupling
        reward -= 2 * (self.control_parameters["coupling"] ** 2)
        if self.shape_reward:
            shaping = -1e-2 * np.clip(fdiff, 0, 10)
            if self.prev_shaping is not None:
                reward = shaping - self.prev_shaping
            self.prev_shaping = shaping

        # avoid low frequency
        if f1 < self.fdiff_eps or f2 < self.fdiff_eps:
            reward = -10 * self.punish_reward
        if fdiff <= self.fdiff_eps:
            reward = self.finish_reward + self.hidden_state["log_q"]
            done = True
        if self.counter >= self.max_steps:
            reward = -self.finish_reward * 2
            truncated = True
            done = True
        return obs, reward, done, truncated

    def compute_observation(self, dj, dh) -> np.ndarray:
        log1 = self.stack.getLog(0)
        log2 = self.stack.getLog(1)
        _, fmax1, _ = postprocess_log(
            log1,
            start_time=self.start_time,
            max_frequency=self.max_frequency,
            int_time=self.int_time,
        )
        amp2, fmax2, freqs = postprocess_log(
            log2,
            start_time=self.start_time,
            max_frequency=self.max_frequency,
            int_time=self.int_time,
        )
        fdiff = abs(fmax1 - fmax2)
        der_fdiff = 0
        if self.prev_fdiff is not None:
            der_fdiff = fdiff - self.prev_fdiff
        self.prev_fdiff = fdiff

        dfdj = der_fdiff / dj if dj != 0 else 0
        dfdh = der_fdiff / dh if dh != 0 else 0
        self.target_frequency = fmax1
        # update hidden state
        self.hidden_state["fdiff"] = fdiff
        self.hidden_state["f1"] = fmax1
        self.hidden_state["f2"] = fmax2
        self.hidden_state["log_q"] = qfactor_reward(freqs, amp2, 5)
        obs = np.asarray(
            [
                self.control_parameters["field"],
                self.control_parameters["current"],
                self.control_parameters["theta"],
                self.control_parameters["phi"],
                dfdj,
                dfdh,
                fmax1,
                fmax2,
                fdiff,
            ],
            dtype=np.float32,
        ).squeeze()
        obs = self.normalise_obs_space(obs)
        return obs

    def normalise_obs_space(self, obs):
        """Normalises the observation space to [-1, 1].
        Observation is:
        [
            0: self.control_parameters["current"],
            1: self.control_parameters["field"],
            2: dfdj,
            3: dfdh,
            4: df1,
            5: fmax1,
            6: fdiff
        ]

        e.g.
        dfdj  -- (0, max_freq)/(min_current, max_current)
            min_value: 0/max_current
            max_value: max_freq/min_current
        dfdh  -- (0, max_freq)/(min_field, max_field)
            min_value: 0/max_field
            max_value: max_freq/min_field
        df1   -- (0, max_freq)/(0, max_freq)
            min_value: 0/max_freq
            max_value: max_freq/max_freq
        """
        obs_normed = np.array(
            [
                self._min_max_normalise(
                    obs[0], self.params["field"]["min"], self.params["field"]["max"]
                ),
                self._min_max_normalise(
                    obs[1], self.params["current"]["min"], self.params["current"]["max"]
                ),
                self._min_max_normalise(
                    obs[2], self.params["theta"]["min"], self.params["theta"]["max"]
                ),
                self._min_max_normalise(
                    obs[3], self.params["phi"]["min"], self.params["phi"]["max"]
                ),
                self._nonegative_max_normalise(
                    obs[4], self.max_frequency / self.params["current"]["min"]
                ),
                self._nonegative_max_normalise(
                    obs[5], self.max_frequency / self.params["field"]["min"]
                ),
                self._nonegative_max_normalise(obs[6], self.max_frequency),
                self._nonegative_max_normalise(obs[7], self.max_frequency),
                self._nonegative_max_normalise(obs[8], self.max_frequency),
            ]
        )
        assert np.all(obs_normed <= 1) and np.all(obs_normed >= -1)
        obs_normed = obs_normed.astype(np.float32).squeeze()
        return obs_normed

    def reset(self, seed=None, options=None) -> np.ndarray:
        self.counter = 0
        Msample = self.rng.choice(Ms1_range, p=self.probs)
        Ksample = self.rng.choice(Ku1_range, p=self.probs)

        # # sample params
        self.hidden_params = opt_params2
        self.hidden_params["Ms1"] = Msample
        self.hidden_params["Ku1"] = Ksample

        self.stack = self.create(self.hidden_params)

        self.control_parameters = {
            "field": self.rng.uniform(
                low=self.params["field"]["min"],
                high=self.params["field"]["max"],
            ),
            "current": self.rng.uniform(
                low=self.params["current"]["min"],
                high=self.params["current"]["max"],
            ),
            "theta": self.rng.uniform(
                low=self.params["theta"]["min"],
                high=self.params["theta"]["max"],
            ),
            "phi": self.rng.uniform(
                low=self.params["phi"]["min"],
                high=self.params["phi"]["max"],
            ),
            "coupling": 0,
        }
        self.hidden_state = {"f1": 0, "f2": 0}
        self.set_field_current()
        obs, _, done, truncated = self.simulate(0, 0)
        if done or truncated:
            warnings.warn("Reset simulation failed: done or truncated")
        info = {
            "current": self.control_parameters["current"],
            "field": self.control_parameters["field"],
            "coupling": self.control_parameters["coupling"],
            "fdiff": self.hidden_state["fdiff"],
        }
        return obs
