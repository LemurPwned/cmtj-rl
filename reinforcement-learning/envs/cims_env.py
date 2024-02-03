import gym
import numpy as np
from typing import List, Tuple, Any
from utils.env_utils import normalise_observation
from typing import Dict
from cmtj import *
import numpy as np


PARALLEL_CONDITION = CVector(1, 1e-4, 0)
ANTIPARALLEL_CONDITION = CVector(-1, 1e-4, 0)


def create_device(Ms1, Ku1):
    damping = 0.1

    beta = np.sqrt(0.69)
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]

    Kdir = CVector(1, 0.0, 0)
    p = CVector(1, 0, 0)
    l1 = Layer.createSTTLayer(
        "free",
        mag=CVector(0, 0.1, 0.9),
        anis=Kdir,
        Ms=Ms1,
        thickness=1.0e-9,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=0.69,
        spinPolarisation=spinPolarisation,
        beta=beta,
    )
    l1.setReferenceLayer(p)
    j1 = Junction([l1], 100, 200)
    j1.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


class CIMSEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        int_time: float = 1e-12,
        sim_time: float = 20e-9,
        switching_margin: int = 15,
    ):
        self.max_steps = max_steps
        self.int_time = int_time
        self.sim_time = sim_time

        self.counter = 0
        self.device = None
        self.Rmin = 100
        self.Rmax = 200
        self.switching_margin = switching_margin

        self.device_bounds = {
            "K": {"min": 50, "max": 200e3},
            "Ms": {"min": 0.5, "max": 1.5},
        }

        self.control_bounds = {
            "j": {"min": -1e13, "max": 1e13},
            "dt": {"min": 1e-9, "max": 6e-9},
        }
        # TODO check on the dt vs sim time
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )

        self.observation_bounds = {
            "Rmax": {"min": 100, "max": 200},
            "Rmin": {"min": 100, "max": 200},
            "Rend": {"min": 100, "max": 200},
            "j": self.control_bounds["j"],
            "dt": self.control_bounds["dt"],
        }

        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.observation_bounds),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=self.Rmin,
                    high=self.Rmax,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=self.Rmin,
                    high=self.Rmax,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

    def continuous2real(self, action: np.ndarray) -> np.ndarray:
        jaction, dtaction = action[0], action[1]
        jreal = (jaction + 1) / 2 * (
            self.control_bounds["j"]["max"] - self.control_bounds["j"]["min"]
        ) + self.control_bounds["j"]["min"]
        dtreal = (dtaction + 1) / 2 * (
            self.control_bounds["dt"]["max"] - self.control_bounds["dt"]["min"]
        ) + self.control_bounds["dt"]["min"]
        return jreal, dtreal

    def run_simulation(self, reset_init_condition=True):
        self.device.clearLog()
        if (
            reset_init_condition
        ):  # can be turned off if we want more realistic simulations
            self.device.setLayerMagnetisation("free", self.init_condition)
        if self.dt:
            self.device.setLayerCurrentDriver(
                "free",
                ScalarDriver.getStepDriver(0, self.j, 1e-9, 1e-9 + self.dt),
            )
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)
        return self.device.getLog()

    def step(self, action: Any) -> Tuple[Any, float, bool, dict]:
        self.j, self.dt = self.continuous2real(action)
        _, normed_obs, Rmax, Rmin, Rend = self.compute_observation(return_params=True)

        reward = 0

        self.counter += 1
        reward -= 1  # penalize for taking a step

        # punish for large currents
        reward -= 20 * action[0] ** 2

        done, truncated = False, False
        if self.counter >= self.max_steps:
            done = True
            truncated = True
            reward -= 100  # penalize for not reaching the goal
        # if end is anti-parallel, we expect Rend ~ 200
        if self.end_condition == ANTIPARALLEL_CONDITION and Rend > (
            self.Rmax - self.switching_margin
        ):
            done = True
            reward += 100  # reward for reaching the goal
        # if end is parallel, we expect Rend ~ 100
        elif self.end_condition == PARALLEL_CONDITION and Rend < (
            self.Rmin + self.switching_margin
        ):
            done = True
            reward += 100  # reward for reaching the goal

        return (
            {
                "observation": self.compute_observation(),
                "achieved_goal": np.array([Rend]),
                "desired_goal": np.array(
                    [
                        (
                            self.Rmax
                            if self.end_condition == ANTIPARALLEL_CONDITION
                            else self.Rmin
                        )
                    ]
                ),
            },
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": done and not truncated,
                "steps": self.counter,
            },
        )

    def compute_observation(self, return_params=False):
        log = self.run_simulation()
        # TODO compute relaxation time of the signal
        Rend = np.mean(log["R"][-100:])
        Rmax, Rmin = np.max(log["R"]), np.min(log["R"])
        obs = np.array([Rmax, Rmin, Rend, self.j, self.dt])
        normed_obs = normalise_observation(obs, self.observation_bounds)
        if return_params:
            return obs, normed_obs, Rmax, Rmin, Rend
        return normed_obs

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0

        self.init_condition = (
            PARALLEL_CONDITION
            if self.np_random.random() < 0.5
            else ANTIPARALLEL_CONDITION
        )
        self.end_condition = (
            PARALLEL_CONDITION
            if self.init_condition == ANTIPARALLEL_CONDITION
            else ANTIPARALLEL_CONDITION
        )
        self.Ms = self.np_random.uniform(
            self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
        )
        self.K = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )
        self.j, self.dt = 0, 0
        self.device = create_device(self.Ms, self.K)
        self.device.setLayerMagnetisation("free", self.init_condition)
        return {
            "observation": self.compute_observation(),
            "achieved_goal": np.array([0]),
            "desired_goal": np.array([0]),
        }
