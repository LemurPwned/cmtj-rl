from dataclasses import dataclass, field

import gym
import numpy as np
from cmtj import *
from cmtj.utils import FieldScan, VectorObj

PARALLEL_THETA = np.deg2rad(88)
ANTIPARALLEL_THETA = np.deg2rad(-88)


def create_n_layer_device(Ms_list: list[float], Ku_list: list[float]):
    damping = 0.03

    beta = np.sqrt(0.69)
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    jlist = []
    Kdir = CVector(0.0, 0.1, 1.0)
    for i in range(len(Ms_list)):
        li = Layer.createSTTLayer(
            f"layer_{i}",
            mag=CVector(0, 0.1, 0.9),
            anis=Kdir,
            Ms=Ms_list[i],
            thickness=1.0e-9 + np.random.uniform(0, 1.2) * 1e-9,
            cellSurface=surf,
            demagTensor=demag,
            damping=damping,
            SlonczewskiSpacerLayerParameter=0.69,
            spinPolarisation=spinPolarisation,
            beta=beta,
        )
        # mostly in y direction
        pvector = FieldScan.angle2vector(
            np.random.uniform(85, 90), np.random.uniform(86, 90)
        )  # * np.random.choice([-1, 1])
        li.setReferenceLayer(pvector)
        li.setAnisotropyDriver(ScalarDriver.getConstantDriver(Ku_list[i]))
        jlist.append(li)
    j1 = Junction(jlist)
    return j1


@dataclass
class EnergyTracker:
    amplitudes: list[float] = field(default_factory=list)
    iterations: int = 0
    consecutive_target_reached: int = 0

    def add_amplitude(self, amplitude: float):
        self.amplitudes.append(amplitude)
        self.iterations += 1

    def energy_integral(self, per_step_time: float):
        return self.iterations * per_step_time * np.sum(self.amplitudes)


class TrajectoryEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        per_sample_time: float,
        int_time: float = 1e-13,
        success_angle_threshold: float = np.deg2rad(5),
        consecutive_success_threshold: int = 5,
    ):
        self.success_angle_threshold = success_angle_threshold
        self.consecutive_success_threshold = consecutive_success_threshold
        self.max_steps = max_steps
        self.per_sample_time = per_sample_time
        self.int_time = int_time
        self.device_bounds = {
            "K": {"min": 600e3, "max": 1200e3},
            "Ms": {"min": 0.75, "max": 0.95},
        }
        self.control_bounds = {"j": {"min": -8e13, "max": 8e13}}
        self.observation_bounds = {
            "target": {"min": ANTIPARALLEL_THETA, "max": PARALLEL_THETA},
            "theta": {"min": -np.pi, "max": np.pi},
            "phi": {"min": 0, "max": np.pi},
        }

        self.num_layers = 1

        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )
        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.observation_bounds),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=ANTIPARALLEL_THETA,
                    high=PARALLEL_THETA,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=ANTIPARALLEL_THETA,
                    high=PARALLEL_THETA,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

    def continuous2real(self, action: np.ndarray) -> np.ndarray:
        jreal = ((action + 1) / 2) * (
            self.control_bounds["j"]["max"] - self.control_bounds["j"]["min"]
        ) + self.control_bounds["j"]["min"]
        return jreal

    def run_simulation(self, j_density: float):
        self.device.clearLog()
        self.device.setLayerCurrentDriver(
            f"layer_0",
            constantDriver(j_density),
        )
        self.device.runSimulation(self.per_sample_time, self.int_time, self.int_time)
        return self.device.getLog()

    def step(self, action: np.ndarray):

        self.j = self.continuous2real(action)
        self.energy_tracker.add_amplitude(self.j)
        extra_info = {}
        obs, normed_obs = self.compute_observation(self.j)
        theta, _, _ = obs

        angle_error = theta - self.target_condition
        angle_penalty = -10 * (angle_error**2)
        energy_penalty = -0.05 * self.per_sample_time * abs(self.j)

        progress_reward = 0
        if abs(angle_error) < self.success_angle_threshold:
            progress_reward = 5

        reward = angle_penalty + energy_penalty + progress_reward

        if abs(theta - self.target_condition) < self.success_angle_threshold:
            reward += 10
            self.energy_tracker.consecutive_target_reached += 1
        else:
            self.energy_tracker.consecutive_target_reached = 0
        done, truncated = False, False
        if (
            self.energy_tracker.consecutive_target_reached
            >= self.consecutive_success_threshold
        ):
            done = True
            reward += 2000
        elif self.energy_tracker.iterations > self.max_steps:
            done = True
            truncated = True
            reward += -500

        is_success = done and not truncated
        reward = float(reward)
        ret_obs = {
            "observation": normed_obs,
            "achieved_goal": np.asarray([theta]),
            "desired_goal": np.asarray([self.target_condition]),
        }

        return (
            ret_obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": done and is_success,
                "steps": self.counter,
                **extra_info,
            },
        )

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def compute_observation(self, j: float):
        log = self.run_simulation(j)
        mx, my, mz = log["layer_0_mz"], log["layer_0_mx"], log["layer_0_my"]
        # convert to polar coordinates
        theta = np.arccos(mz)[-100:].mean()
        phi = np.arctan2(my, mx)[-100:].mean()
        # normalise theta and phi to be between -1 and 1
        ntheta = (theta - self.observation_bounds["theta"]["min"]) / (
            self.observation_bounds["theta"]["max"]
            - self.observation_bounds["theta"]["min"]
        )
        nphi = (phi - self.observation_bounds["phi"]["min"]) / (
            self.observation_bounds["phi"]["max"]
            - self.observation_bounds["phi"]["min"]
        )
        ntarget = (self.target_condition - self.observation_bounds["target"]["min"]) / (
            self.observation_bounds["target"]["max"]
            - self.observation_bounds["target"]["min"]
        )
        obs = np.asarray([theta, phi, self.target_condition])
        normed_obs = np.asarray([ntheta, nphi, ntarget], dtype=np.float32)
        return obs, normed_obs

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0
        self.success_rate = 0

        self.j = 0

        self.Ms = self.np_random.uniform(
            self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
        )
        self.Ku = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )

        self.device = create_n_layer_device([self.Ms], [self.Ku])

        self.init_condition = (
            PARALLEL_THETA if self.np_random.random() < 0.5 else ANTIPARALLEL_THETA
        )
        self.target_condition = (
            PARALLEL_THETA
            if self.init_condition == ANTIPARALLEL_THETA
            else ANTIPARALLEL_THETA
        )
        # relax with no current
        self.device.setLayerMagnetisation(
            f"layer_0", VectorObj(self.init_condition, 1e-4, 1.0).to_cvector()
        )
        self.device.runSimulation(15e-9, self.int_time, self.int_time)
        obs, normed_obs = self.compute_observation(self.j)
        self.energy_tracker = EnergyTracker()
        return {
            "observation": normed_obs,
            "achieved_goal": np.array([obs[-1]]),
            "desired_goal": np.array([self.target_condition]),
        }
