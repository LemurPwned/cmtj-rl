import gym
import numpy as np
from typing import List, Tuple, Any
from utils.env_utils import normalise_observation
from typing import Dict
from cmtj import *
import numpy as np
import wandb

PARALLEL_CONDITION = CVector(1, 1e-4, 0)
ANTIPARALLEL_CONDITION = CVector(-1, 1e-4, 0)


def create_device(Ms1, Ku1):
    damping = 0.03

    beta = np.sqrt(0.69)
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]

    Kdir = CVector(0, 0.1, 1.0)
    p = CVector(0, 1.0, 0)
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


class MessageEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        eps: float = 0.1,
        int_time: float = 1e-12,
        sim_time: float = 20e-9,
    ):
        self.max_steps = max_steps
        self.int_time = int_time
        self.sim_time = sim_time

        self.eps = eps
        self.counter = 0
        self.device = None

        self.device_bounds = {
            "K": {"min": 450e3, "max": 950e3},
            "Ms": {"min": 0.7, "max": 1.0},
        }
        cmax = 5e13
        self.control_bounds = {
            "j": {"min": -cmax, "max": cmax},
            "dt": {"min": 0, "max": min(10e-9, self.sim_time)},
        }
        # TODO check on the dt vs sim time
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )
        # [
        #     self.sequence[self.counter + 1],  # next target
        #     relaxation_time_ratio,
        #     mean_mz,
        #     ((mean_mz - self.sequence[self.counter]) + 2) / 4,  # current target
        #     self.j,
        #     self.dt,
        # ]
        self.observation_bounds = {
            "target": {"min": -1, "max": 1},
            "relax_ratio": {"min": 0, "max": 1},
            "mz_mean": {"min": -1, "max": 1},
            "sequence_diff": {"min": 0, "max": 1},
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
                    low=-1,
                    high=1,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=0,
                    high=1,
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

    def real2continuous(self, action: np.ndarray) -> np.ndarray:
        jreal, dtreal = action[0], action[1]
        jaction = (jreal - self.control_bounds["j"]["min"]) / (
            self.control_bounds["j"]["max"] - self.control_bounds["j"]["min"]
        ) * 2 - 1
        dtaction = (dtreal - self.control_bounds["dt"]["min"]) / (
            self.control_bounds["dt"]["max"] - self.control_bounds["dt"]["min"]
        ) * 2 - 1
        return np.array([jaction, dtaction])

    def run_simulation(self, reset_init_condition=False):
        self.device.clearLog()
        if (
            reset_init_condition
        ):  # can be turned off if we want more realistic simulations
            self.device.setLayerMagnetisation("free", self.init_condition)
        if self.dt:
            self.device.setLayerCurrentDriver(
                "free",
                ScalarDriver.getStepDriver(0, self.j, 0, min(self.dt, self.sim_time)),
            )
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)
        return self.device.getLog()

    def step(self, action: Any) -> Tuple[Any, float, bool, dict]:
        self.j, self.dt = self.continuous2real(action)
        _, normed_obs, mean_mz, relaxation_time_ratio = self.compute_observation(
            return_params=True
        )

        # penalise for the intergral of the current density
        # j * dt
        j_n = (action[0] + 1) / 2  # 0 - 1
        dt_n = (action[1] + 1) / 2  # 0 - 1
        action_mag_ratio = j_n * dt_n

        # penalise for missing the target
        sequence_diff = np.abs(mean_mz - self.sequence[self.counter]) / 2
        extra_info = {
            "current_target": self.sequence[self.counter],
            "next_target": self.sequence[self.counter + 1],
            "step_mean_mz": mean_mz,
            "step_sequence_diff": sequence_diff,
            "step_relaxation_time_ratio": relaxation_time_ratio,
            "step_action_mag_ratio": action_mag_ratio,
        }
        wandb.log(extra_info)

        reward = (
            -20 * sequence_diff - 3 * action_mag_ratio - 3 * (1 - relaxation_time_ratio)
        )

        if sequence_diff < self.eps:
            self.success_rate += 1
        obs = {
            "observation": normed_obs,
            "achieved_goal": np.array([mean_mz]),
            "desired_goal": np.array([self.sequence[self.counter]]),
        }
        # increase AFTER sourcing the sequence target
        self.counter += 1
        done, truncated = False, False
        is_success = False
        if self.counter > self.max_steps:
            # success can be defined as the success rate being above 90%
            is_success = (self.success_rate / self.counter) > 0.9
            done = True
            truncated = False
            # throw in a bonus for success
            if is_success:
                reward += 30 * (self.success_rate / self.counter)
        return (
            obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": done and is_success,
                "steps": self.counter,
                **extra_info,
            },
        )

    def compute_observation(self, return_params=False):
        log = self.run_simulation()

        mz = log["free_mz"]
        # take 1 k steps ~1ns to compute the mean magnetisation
        mean_mz = np.mean(mz[-1000:])
        # assume the relaxation time is the time it takes for the magnetisation to reach 90% of the final value
        if mean_mz > 0:
            relaxation_time = np.argmax(mz > 0.9 * mean_mz) * self.int_time
        else:
            relaxation_time = np.argmax(mz < 0.9 * mean_mz) * self.int_time
        relaxation_time_ratio = relaxation_time / self.sim_time
        obs = np.array(
            [
                self.sequence[self.counter + 1],  # next target
                relaxation_time_ratio,
                mean_mz,
                np.abs(mean_mz - self.sequence[self.counter]) / 2,  # current target
                self.j,
                self.dt,
            ]
        )
        normed_obs = normalise_observation(obs, self.observation_bounds)
        if return_params:
            return obs, normed_obs, mean_mz, relaxation_time_ratio
        return normed_obs

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0
        self.success_rate = 0

        # add + 1 to the max steps to account for the next target obs in the last step
        self.sequence = np.random.choice([-1, 1], size=(self.max_steps + 2))

        self.init_condition = (
            PARALLEL_CONDITION
            if self.np_random.random() < 0.5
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
            "desired_goal": np.array([self.sequence[self.counter]]),
        }
