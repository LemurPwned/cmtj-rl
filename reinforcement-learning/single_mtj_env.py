import warnings
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from typing import Tuple, Union

import gym
import numpy as np
from cmtj import AxialDriver, CVector, Junction, Layer, Reference, ScalarDriver
from cmtj.utils import FieldScan
from utils.processing import postprocess_log

"""
Actions:
- 0: increase external field,
- 1: decrease external field,
- 2: increase current density
- 3: decrease current density
- 4: increase theta
- 5: decrease theta
- 6: increase phi
- 7: decrease phi
"""


class ActionSpace:
    INCREASE_FIELD = 0
    DECREASE_FIELD = 1
    INCREASE_CURRENT = 2
    DECREASE_CURRENT = 3
    INCREASE_COUPLING = 4
    DECREASE_COUPLING = 5
    INCREASE_THETA = 6
    DECREASE_THETA = 7
    INCREASE_PHI = 8
    DECREASE_PHI = 9
    DCT = {
        0: "INCREASE_FIELD",
        1: "DECREASE_FIELD",
        2: "INCREASE_CURRENT",
        3: "DECREASE_CURRENT",
    }
    INV_DCT = {v: k for k, v in DCT.items()}

    @staticmethod
    def from_int(i: int) -> str:
        # return literal
        return ActionSpace.DCT[i]

    @staticmethod
    def to_int(s: str) -> int:
        # return literal
        return ActionSpace.INV_DCT[s]


opt_params = {
    "Ku1": 312791.10180564417,
    "Ku2": 6353651.15193675,
    "Ms1": 0.9221300744291164,
    "Ms2": 1.210681812625111,
}
opt_params2 = {
    "Ku1": 312790.99780723354,
    "Ku2": 6353651.226981871,
    "Ms1": 1.0161865460682378,
    "Ms2": 1.0155782937597275,
}

N = 100
Ms1_range = np.concatenate(
    (
        np.linspace(0.9, opt_params["Ms1"], N),
        np.linspace(opt_params["Ms1"] + 0.005, 0.98, N),
    )
)
Ku1_range = np.concatenate(
    (
        np.linspace(0.3e6, opt_params["Ku1"], N),
        np.linspace(opt_params["Ku1"] + 0.01e6, 0.45e6, N),
    )
)

ANGLE_DISC = 30
CURRENT_DISC = 30
FIELD_DISC = 30
FREQ_DISC = 40
PHASE_DISC = 60
MIN_FREQ = 0.1e9
FFT_DISC = 50
control_params = {
    "current": {"min": 2e10, "max": 15e10, "disc": CURRENT_DISC},
    "field": {"min": 50e3, "max": 850e3, "disc": FIELD_DISC},
    "theta": {
        "min": 0,
        "max": 85,
        "disc": ANGLE_DISC,
    },
    "phi": {
        "min": 0,
        "max": 90,
        "disc": ANGLE_DISC,
    },
}


def create_bins(params: dict) -> dict:
    for k, v in params.items():
        params[k]["bins"] = np.linspace(v["min"], v["max"], v["disc"], endpoint=True)
        # enter increase value
        params[k]["inc"] = np.abs(params[k]["bins"][1] - params[k]["bins"][0])
    return params


def reset_mtj(mtj):
    mtj.setLayerMagnetisation("free", CVector(0.1, 0.1, 0.9))
    mtj.setLayerMagnetisation("bottom", CVector(1.0, 0, 0))
    mtj.clearLog()


def create_junction(Ms1, Ms2, Ku1, Ku2):
    # create junction
    damping = 1e-3
    thickness = 1.8e-9
    SLP = 0.69
    beta = np.sqrt(SLP)
    spin_polarisation = 1.0
    r = 150e-9
    surf = r * r * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    ### Create MTJ ###
    l1 = Layer.createSTTLayer(
        "free",
        mag=CVector(0.1, 0.1, 0.9),
        anis=CVector(0.0, 0.0, 1.0),
        Ms=Ms1,
        thickness=thickness,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=SLP,
        beta=beta,
        spinPolarisation=spin_polarisation,
    )

    # we use pinning layers for the bottom layer
    l2 = Layer.createSTTLayer(
        "bottom",
        mag=CVector(1.0, 0.0, 0.0),
        anis=CVector(1.0, 0.0, 0.0),
        Ms=Ms2,
        thickness=thickness,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=SLP,
        beta=beta,
        spinPolarisation=spin_polarisation,
    )

    l1.setReferenceLayer(
        Reference.top
    )  # l1 references the top layer, l1+1 = bottom as array goes right

    l2.setReferenceLayer(CVector(0, 0, 0))
    j1 = Junction([l1, l2], 100, 200)
    j1.setLayerAlternativeSTT("all", True)
    j1.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j1.setLayerAnisotropyDriver("bottom", ScalarDriver.getConstantDriver(Ku2))
    reset_mtj(j1)
    return j1


class SingleOscillatorEnv(gym.Env):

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
        target_norm_fn: Callable = np.abs,
        max_frequency: float = 100e9,
    ) -> None:
        super().__init__()

        # norm for the reward signal
        self.target_norm_fn = target_norm_fn

        self.rng = np.random.default_rng(seed=seed)
        self.sim_time = sim_time
        self.int_time = int_time
        self.start_time = fft_ratio * sim_time
        self.counter = 0
        self.max_steps = max_steps
        self.fdiff_eps = fdiff_eps
        self.hidden_state = {}
        self.shape_reward = shape_reward

        # Digitized params

        self.params = create_bins(control_params)
        self.control_parameters = {
            "field": self.params["field"]["min"],
            "current": 0,
            "theta": 0,
            "phi": 0,
        }

        self.max_frequency = max_frequency
        self.mtj: Junction = create_junction(**opt_params)
        self.target_frequency = 0

        ### Reward definitions

        self.finish_reward = 100
        self.punish_reward = 1
        self.prev_shaping = None
        self.prev_fdiff = None

        self.LOW_FREQUENCY_PUNISHMENT = -10 * self.punish_reward
        self.TIMEOUT_PUNISHMENT = -2 * self.finish_reward
        self.SYNCH_REWARD = self.finish_reward

        ### OBS Spaces

        obs_vector_space = gym.spaces.Box(low=-1, high=1, shape=(11,), dtype=np.float32)

        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=0, high=self.max_frequency, shape=(1,), dtype=np.float32
                ),
                "desired_goal": gym.spaces.Box(
                    low=0, high=self.max_frequency, shape=(1,), dtype=np.float32
                ),
            }
        )

        probs_left = np.exp(-np.arange(0, N) / tau) / np.sum(
            np.exp(-np.arange(0, N) / tau)
        )
        probs_right = np.exp(np.arange(0, N) / tau) / np.sum(
            np.exp(np.arange(0, N) / tau)
        )
        self.probs = np.concatenate((probs_left, probs_right))
        self.probs = self.probs / np.sum(self.probs)
        self.discrete_action_agent = discrete_action_agent
        if discrete_action_agent:
            self.action_space = gym.spaces.Discrete(4)
        else:
            self.action_space = gym.spaces.Box(
                low=-1, high=1, shape=(4,), dtype=np.float32
            )

    def _unnormalise_action_param(self, action: np.ndarray, param: str) -> np.ndarray:
        """
        For continuous actions:
        0 - field
        1 - current
        2 - theta
        3 - phi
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
        3 - theta
        4 - phi
        """
        return np.asarray(
            [
                self._unnormalise_action_param(action[0], "field"),
                self._unnormalise_action_param(action[1], "current"),
                self._unnormalise_action_param(action[2], "theta"),
                self._unnormalise_action_param(action[3], "phi"),
            ]
        )

    def create(self, opt_params_loc) -> Junction:
        j1 = create_junction(**opt_params_loc)
        return j1

    def clip_params(self, params: dict) -> dict:
        for k, v in params.items():
            params[k] = np.clip(v, self.params[k]["min"], self.params[k]["max"])
        return params

    def continuous_action(self, action):
        assert np.logical_and(action >= -1, action <= 1).all()
        action = self.unnormalise_action(action)
        dh = action[0] - self.control_parameters["field"]
        dj = action[1] - self.control_parameters["current"]
        dtheta = action[2] - self.control_parameters["theta"]
        dphi = action[3] - self.control_parameters["phi"]
        self.control_parameters["field"] = action[0]
        self.control_parameters["current"] = action[1]
        self.control_parameters["theta"] = action[2]
        self.control_parameters["phi"] = action[3]
        return dh, dj, dtheta, dphi

    def discrete_action(self, action):
        dj, dh, dtheta, dphi = 0, 0, 0, 0
        prev_params = deepcopy(self.control_parameters)
        if action == ActionSpace.INCREASE_CURRENT:
            self.control_parameters["current"] += self.params["current"]["inc"]
        elif action == ActionSpace.DECREASE_CURRENT:
            self.control_parameters["current"] -= self.params["current"]["inc"]
        elif action == ActionSpace.INCREASE_FIELD:
            self.control_parameters["field"] += self.params["field"]["inc"]
        elif action == ActionSpace.DECREASE_FIELD:
            self.control_parameters["field"] -= self.params["field"]["inc"]
        elif action == ActionSpace.INCREASE_THETA:
            self.control_parameters["theta"] += self.params["theta"]["inc"]
        elif action == ActionSpace.DECREASE_THETA:
            self.control_parameters["theta"] -= self.params["theta"]["inc"]
        elif action == ActionSpace.INCREASE_PHI:
            self.control_parameters["phi"] += self.params["phi"]["inc"]
        elif action == ActionSpace.DECREASE_PHI:
            self.control_parameters["phi"] -= self.params["phi"]["inc"]
        else:
            raise ValueError(f"Action not defined: {action}")
        self.control_parameters = self.clip_params(self.control_parameters)
        dh = self.control_parameters["field"] - prev_params["field"]
        dj = self.control_parameters["current"] - prev_params["current"]
        dtheta = self.control_parameters["theta"] - prev_params["theta"]
        dphi = self.control_parameters["phi"] - prev_params["phi"]
        return dh, dj, dtheta, dphi

    def step(self, action: np.ndarray | int) -> tuple[np.ndarray, float, bool, dict]:
        self.counter += 1
        if not self.discrete_action_agent:
            # check if action is normalised
            dh, dj, dtheta, dphi = self.continuous_action(action)
        else:
            dh, dj, dtheta, dphi = self.discrete_action(action)
        self.set_field_current()
        self.simulate()
        info = {
            "current": self.control_parameters["current"],
            "field": self.control_parameters["field"],
            "fdiff": self.hidden_state["fdiff"],
            "step": self.counter,
            "max_steps": self.max_steps,
            "action_magnitude": (
                (action**2).sum() if not self.discrete_action_agent else 0
            ),
        }
        obs = self.compute_observation(dj, dh, dtheta, dphi)
        obs_vector = self._get_obs(obs, self.hidden_state["f1"], self.target_frequency)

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

    def set_field_current(self):
        self.mtj.setLayerCurrentDriver(
            "all", ScalarDriver.getConstantDriver(-self.control_parameters["current"])
        )
        H = FieldScan.angle2vector(
            theta=self.control_parameters["theta"],
            phi=self.control_parameters["phi"],
            amplitude=self.control_parameters["field"],
        )
        self.mtj.setLayerExternalFieldDriver(
            "all",
            AxialDriver(
                ScalarDriver.getConstantDriver(H.x),
                ScalarDriver.getConstantDriver(H.y),
                ScalarDriver.getConstantDriver(H.z),
            ),
        )

    def simulate(self) -> tuple[np.ndarray, float, bool, bool]:
        # reset the stack to preserve Markov assumption
        reset_mtj(mtj=self.mtj)
        self.mtj.runSimulation(
            self.sim_time,
            self.int_time,
            self.int_time,
        )

    def _min_max_normalise(self, x, min_val, max_val):
        return (2 * (np.clip(x, min_val, max_val) - min_val) / (max_val - min_val)) - 1

    def _nonegative_max_normalise(self, x, max_val):
        """
        Preserves the scale better than _min_max_normalise
        """
        return (2 * np.clip(x, 0, max_val) / max_val) - 1

    def normalise_obs_space(self, obs):
        """Normalises the observation space to [-1, 1].
        Observation is:
        [
            0: self.control_parameters["current"],
            1: self.control_parameters["field"],
            2: self.control_parameters["theta"],
            3: self.control_parameters["phi"],
            4: dfdj,
            5: dfdh,
            6: dfdtheta
            7: dfdphi
            8: df1,
            9: fmax1,
            10: fdiff
        ]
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
                self._min_max_normalise(
                    obs[4],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),  # df dj
                self._min_max_normalise(
                    obs[5],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),  # df dh
                self._min_max_normalise(
                    obs[6],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),  # df dtheta
                self._min_max_normalise(
                    obs[7],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),  # df dphi
                self._nonegative_max_normalise(obs[8], self.max_frequency),
                self._nonegative_max_normalise(obs[9], self.max_frequency),
                self._nonegative_max_normalise(obs[10], self.max_frequency),
            ]
        )
        assert np.all(obs_normed <= 1) and np.all(obs_normed >= -1)
        obs_normed = obs_normed.astype(np.float32).squeeze()
        return obs_normed

    def _min_max_unnormalise(self, x, min_val, max_val):
        return (x + 1) * (max_val - min_val) / 2 + min_val

    def _nonegative_max_unnormalise(self, x, max_val):
        return (x + 1) * max_val / 2

    def unnormalise_obs_space(self, obs):
        obs = np.array(
            [
                self._min_max_unnormalise(
                    obs[0], self.params["field"]["min"], self.params["field"]["max"]
                ),
                self._min_max_unnormalise(
                    obs[1], self.params["current"]["min"], self.params["current"]["max"]
                ),
                self._min_max_unnormalise(
                    obs[2], self.params["theta"]["min"], self.params["theta"]["max"]
                ),
                self._min_max_unnormalise(
                    obs[3], self.params["phi"]["min"], self.params["phi"]["max"]
                ),
                self._min_max_normalise(
                    obs[4],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),
                self._min_max_normalise(
                    obs[5],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),
                self._min_max_normalise(
                    obs[6],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),
                self._min_max_normalise(
                    obs[7],
                    -self.max_frequency / 2,
                    self.max_frequency / 2,
                ),
                self._nonegative_max_unnormalise(obs[8], self.max_frequency),
                self._nonegative_max_unnormalise(obs[9], self.max_frequency),
                self._nonegative_max_unnormalise(obs[10], self.max_frequency),
            ]
        )
        obs = obs.astype(np.float32).squeeze()
        return obs

    def _get_system_state(self, reward):
        done, truncated = False, False
        if reward == self.SYNCH_REWARD:
            done = True
        elif reward == self.TIMEOUT_PUNISHMENT:
            truncated = True
            done = True
        return done, truncated

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Same as gym FetchReach environment.
        Both achieved and desired are to be passed in Hz
        """
        agoal = achieved_goal / 1e9
        dgoal = desired_goal / 1e9
        abs_dif = np.abs(agoal - dgoal)
        if isinstance(achieved_goal, float):
            action_mag = np.asarray([info.get("action_magnitude", 0)])
            step = np.asarray([info.get("step", 0)])
            # we need to make sure that the shapes are the same
            # otherwise argwhere won't work correctly
            abs_dif = np.asarray([abs_dif])
            N = 1
        else:
            action_mag = np.asarray([dat.get("action_magnitude", 0) for dat in info])
            step = np.asarray([dat.get("step", 0) for dat in info])
            N = len(achieved_goal)
        action_mag_punish = np.power(action_mag, 2)

        reward_vec = np.zeros(N, dtype=np.float32)
        indx_synch = np.argwhere(abs_dif <= self.fdiff_eps).ravel()
        indx_timeout = np.argwhere(step >= self.max_steps).ravel()
        indx_low_freq = np.argwhere(agoal < self.fdiff_eps).ravel()
        reward_vec[indx_synch] = self.SYNCH_REWARD
        reward_vec[indx_timeout] = self.TIMEOUT_PUNISHMENT
        reward_vec[indx_low_freq] = self.LOW_FREQUENCY_PUNISHMENT
        remaining_indx = np.setdiff1d(
            np.arange(N), np.concatenate([indx_synch, indx_low_freq, indx_timeout])
        )
        d = self.target_norm_fn(agoal - dgoal)
        if isinstance(d, float):
            d = np.asarray([d])
        else:
            d = d.ravel()
        if not self.shape_reward:
            reward_vec[remaining_indx] -= self.punish_reward * np.ones_like(
                remaining_indx
            )
        else:
            reward_vec[remaining_indx] -= d[remaining_indx]
        if isinstance(achieved_goal, float):
            return reward_vec[0]
        return reward_vec

    def _get_obs(self, normed_obs, achieved, target):
        """This is used only to get HER buffer working"""
        return OrderedDict(
            [
                ("observation", normed_obs),
                ("achieved_goal", np.clip(achieved, 0, self.max_frequency)),
                ("desired_goal", np.clip(target, 0, self.max_frequency)),
            ]
        )

    def compute_observation(self, dj, dh, dtheta, dphi) -> np.ndarray:
        log = self.mtj.getLog()
        # compute frequency difference
        _, fmax1, _ = postprocess_log(
            log, self.start_time, self.int_time, self.max_frequency
        )
        fdiff = abs(fmax1 - self.target_frequency)
        der_fdiff = 0
        if self.prev_fdiff is not None:
            der_fdiff = fdiff - self.prev_fdiff
        self.prev_fdiff = fdiff

        # compute the derivatves of f/dj and f/dH
        df1 = abs(fmax1 - self.hidden_state["f1"])

        dfdj = der_fdiff / dj if dj != 0 else 0
        dfdh = der_fdiff / dh if dh != 0 else 0
        dfdtheta = der_fdiff / dtheta if dtheta != 0 else 0
        dfdphi = der_fdiff / dphi if dphi != 0 else 0

        # update hidden state
        self.hidden_state["fdiff"] = fdiff
        self.hidden_state["f1"] = fmax1
        obs = np.asarray(
            [
                self.control_parameters["field"],
                self.control_parameters["current"],
                self.control_parameters["theta"],
                self.control_parameters["phi"],
                dfdj,
                dfdh,
                dfdtheta,
                dfdphi,
                df1,
                fmax1,
                fdiff,
            ],
            dtype=np.float32,
        ).squeeze()
        obs = self.normalise_obs_space(obs)
        return obs

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed=seed)

    def reset(self, seed=None, options=None) -> np.ndarray:
        super().reset(seed=seed, options=options)
        self.counter = 0
        Msample = self.rng.choice(Ms1_range)
        Ksample = self.rng.choice(Ku1_range)
        # maybe go from 10 to 25
        # self.target_frequency = self.rng.uniform(low=2e9, high=10e9)
        self.target_frequency = self.rng.uniform(low=8e9, high=28e9)
        self.max_frequency = self.target_frequency * 1.9
        self.hidden_params = opt_params2
        self.hidden_params["Ms1"] = Msample
        self.hidden_params["Ku1"] = Ksample

        self.mtj = self.create(self.hidden_params)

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
        }
        self.hidden_state = {
            "f1": 0,
        }
        self.set_field_current()
        self.simulate()
        obs = self.compute_observation(0, 0, 0, 0)
        info = {
            "current": self.control_parameters["current"],
            "field": self.control_parameters["field"],
            "fdiff": self.hidden_state["fdiff"],
            "action_magnitude": 0,
            "step": self.counter,
            "max_steps": self.max_steps,
        }
        obs_vector = self._get_obs(obs, self.hidden_state["f1"], self.target_frequency)
        reward = self.compute_reward(
            obs_vector["achieved_goal"], obs_vector["desired_goal"], info
        )
        done, truncated = self._get_system_state(reward=reward)
        if done or truncated:
            warnings.warn("Reset simulation failed: done or truncated")
        return obs_vector


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = SingleOscillatorEnv(int_time=1e-12, sim_time=10e-9)
    check_env(env, warn=True)
