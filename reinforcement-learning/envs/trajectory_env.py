import os
import uuid
from dataclasses import dataclass, field
from typing import Literal

import gym
import numpy as np
from cmtj import *
from cmtj.utils import FieldScan, VectorObj

import wandb

# PARALLEL_THETA = np.deg2rad(0)
# ANTIPARALLEL_THETA = np.deg2rad(180)

PARALLEL_THETA = np.deg2rad(90)
ANTIPARALLEL_THETA = np.deg2rad(270)
# PARALLEL_CONDITION = np.asarray([0, 0, 1])
# ANTIPARALLEL_CONDITION = np.asarray([0, 0, -1])

J_OFFSET = 10
J_BOUND = 12.0
GLOBAL_J_BOUNDS = {"min": -J_BOUND + J_OFFSET, "max": J_BOUND - J_OFFSET}


def normalise_observation_unit(
    unit: float, key: str, observation_bounds: dict[str, dict[str, float]]
):
    # clip the unit to be between the bounds
    unit = np.clip(
        unit,
        observation_bounds[key]["min"],
        observation_bounds[key]["max"],
    )
    # normalise the unit to be between -1 and 1
    unit = (unit - observation_bounds[key]["min"]) / (
        observation_bounds[key]["max"] - observation_bounds[key]["min"]
    )
    return unit


def create_n_layer_device(Ms: float, Ku: float):
    damping = 0.03

    beta = np.sqrt(0.69)
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    Kdir = CVector(0.0, 0.1, 1.0)
    Kdir = CVector(1, 0.0, 0)
    li = Layer.createSTTLayer(
        f"layer_0",
        mag=CVector(1, 0.0, 0.0),
        anis=Kdir,
        Ms=Ms,
        thickness=2.0e-9,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=0.69,
        spinPolarisation=spinPolarisation,
        beta=beta,
    )
    # mostly in y direction
    # pvector = CVector(1, 0, 0)
    pvector = FieldScan.angle2vector(
        np.random.uniform(85, 89), 0.0
    )  # * np.random.choice([-1, 1])
    li.setReferenceLayer(pvector)
    li.setAnisotropyDriver(ScalarDriver.getConstantDriver(Ku))
    j1 = Junction([li])
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


class Conditions:
    def __init__(self, mode: Literal["vector", "angle"] = "vector"):
        self.mode = mode
        if self.mode == "vector":
            self.parallel_condition = CVector(1, 0, 0)
            self.antiparallel_condition = CVector(-1, 0, 0)
        elif self.mode == "angle":
            self.parallel_condition = np.deg2rad(90)
            self.antiparallel_condition = np.deg2rad(270)
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    def randomize_start_target_conditions(
        self,
    ) -> tuple[CVector, CVector]:
        start_condition = (
            self.parallel_condition
            if np.random.random() < 0.5
            else self.antiparallel_condition
        )
        target_condition = (
            self.antiparallel_condition
            if start_condition == self.parallel_condition
            else self.parallel_condition
        )
        return start_condition, target_condition

    def get_obs_bounds(self) -> dict[str, dict[str, float]]:
        if self.mode == "vector":
            self.obs_bounds = {
                "target": {"min": -1, "max": 1},
                "mx": {"min": -1, "max": 1},
                "my": {"min": -1, "max": 1},
                "mz": {"min": -1, "max": 1},
                "dmx": {"min": -2, "max": 2},
                "dmy": {"min": -2, "max": 2},
                "dmz": {"min": -2, "max": 2},
                # "j": {"min": -8e13, "max": 8e13},
                "j": GLOBAL_J_BOUNDS,  # logscale
            }
        elif self.mode == "angle":
            self.obs_bounds = {
                "target": {"min": -2 * np.pi, "max": 2 * np.pi},
                "theta": {"min": -np.pi, "max": np.pi},
                "phi": {"min": -np.pi, "max": np.pi},
                "dtheta": {"min": -2 * np.pi, "max": 2 * np.pi},
                "dphi": {"min": -2 * np.pi, "max": 2 * np.pi},
            }
        return self.obs_bounds


@dataclass
class EnergyTracker:
    amplitudes: list[float] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    iterations: int = 0
    consecutive_target_reached: int = 0

    def add_amplitude(self, amplitude: float, timestamp: float):
        self.amplitudes.append(amplitude)
        self.timestamps.append(timestamp)
        self.iterations += 1

    def energy_integral(self, per_step_time: float):
        return self.iterations * per_step_time * np.sum(self.amplitudes)


@dataclass
class ObservationTrackerAngle:
    prev_theta: float = 0
    prev_phi: float = 0
    theta_list: list[float] = field(default_factory=list)

    def reset(self):
        self.prev_theta = 0
        self.prev_phi = 0

    def add_observation(self, theta: float, phi: float):
        self.theta_list.append(theta)
        derivative_theta = theta - self.prev_theta
        derivative_phi = phi - self.prev_phi
        self.prev_theta = theta
        self.prev_phi = phi
        return derivative_theta, derivative_phi


@dataclass
class ObservationTrackerVector:
    prev_mx: float = 0
    prev_my: float = 0
    prev_mz: float = 0
    mx_list: list[float] = field(default_factory=list)
    my_list: list[float] = field(default_factory=list)
    mz_list: list[float] = field(default_factory=list)

    def reset(self):
        self.prev_mx = 0
        self.prev_my = 0
        self.prev_mz = 0
        self.mx_list = []
        self.my_list = []
        self.mz_list = []

    def add_observation(self, mx: float, my: float, mz: float):
        self.mx_list.append(mx)
        self.my_list.append(my)
        self.mz_list.append(mz)
        derivative_mx = mx - self.prev_mx
        derivative_my = my - self.prev_my
        derivative_mz = mz - self.prev_mz
        self.prev_mx = mx
        self.prev_my = my
        self.prev_mz = mz
        return derivative_mx, derivative_my, derivative_mz


@dataclass
class RewardWeights:
    alignment_penalty: float = 15
    energy_penalty: float = 2
    dj_penalty: float = 1
    progress_reward: float = 5
    win_reward: float = 1500
    loss_reward: float = 1000
    max_j_margin_penalty: float = 0
    dm_penalty: float = 0
    unnecessary_penalty: float = 0


class TrajectoryEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        per_sample_time: float,
        int_time: float = 1e-13,
        success_angle_threshold: float = np.deg2rad(5),
        consecutive_success_threshold: int = 35,
    ):
        self.reward_weights = RewardWeights()
        self.success_angle_threshold = success_angle_threshold
        self.consecutive_success_threshold = consecutive_success_threshold
        self.max_steps = max_steps
        self.per_sample_time = per_sample_time
        self.int_time = int_time
        self.device_bounds = {
            # "K": {"min": 600e3, "max": 1200e3},
            # "K": {"min": 800e3, "max": 900e3},
            # "Ms": {"min": 0.80, "max": 0.90},
            # "K": {"min": 50e3, "max": 200e3},
            # "Ms": {"min": 0.8, "max": 1.2},
            "K": {"min": 190e3, "max": 200e3},
            "Ms": {"min": 0.8, "max": 0.83},
        }

        self.conditions = Conditions(mode="vector")

        self.control_bounds = {"j": GLOBAL_J_BOUNDS}
        self.observation_bounds = self.conditions.get_obs_bounds()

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
                    low=-1,
                    high=1,
                    shape=(3,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=-1,
                    high=1,
                    shape=(3,),
                    dtype=np.float32,
                ),
            }
        )
        wandb.init(
            config={
                **self.reward_weights.__dict__,
                "max_steps": self.max_steps,
                "per_sample_time": self.per_sample_time,
                "int_time": self.int_time,
                "consecutive_success_threshold": self.consecutive_success_threshold,
                "J_OFFSET": J_OFFSET,
                "J_BOUND": J_BOUND,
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
        j_exponent = self.continuous2real(action)
        self.j = np.power(10, np.abs(j_exponent) + J_OFFSET) * np.sign(j_exponent)
        # print(f"j_exponent: {j_exponent}, j: {self.j}")
        prev_m = self.observation_tracker.prev_mx
        self.prev_exponent = j_exponent
        der_j = self.j - self.prev_j
        der_exponent = j_exponent - self.prev_exponent
        self.prev_j = self.j
        self.energy_tracker.add_amplitude(
            self.j, self.energy_tracker.iterations * self.per_sample_time * 1e9
        )
        done, truncated = False, False
        obs, normed_obs = self.compute_observation(self.j)
        achieved = None
        _, mx, my, mz, _, _, _, _ = obs
        achieved = mx

        dmx = mx - prev_m
        dmx_penalty = -self.reward_weights.dm_penalty * dmx**2
        alignment_error = achieved - self.target_condition.x
        alignment_penalty = -self.reward_weights.alignment_penalty * (
            alignment_error**2
        )
        energy_penalty = -self.reward_weights.energy_penalty * np.abs(j_exponent)
        # energy_penalty = -self.reward_weights.energy_penalty * np.log10(
        #     abs(self.j) + 1e-16
        # )
        # energy_penalty = -self.reward_weights.energy_penalty * np.exp(
        #     np.abs(j_exponent / self.control_bounds["j"]["max"])
        # )
        dj_penalty = -self.reward_weights.dj_penalty * (j_exponent) ** 2
        # dj_penalty = (
        #     -self.reward_weights.dj_penalty * (abs(der_j)) if abs(der_j) > 0 else 0
        # )
        max_j_margin_penalty = self.reward_weights.max_j_margin_penalty * np.log10(
            1 - (abs(j_exponent) / self.control_bounds["j"]["max"]) + 1e-13
        )
        unnecessary_penalty = 0
        progress_reward = 0
        self.success_threshold = 0.05
        if abs(alignment_error) < self.success_threshold:
            progress_reward = self.reward_weights.progress_reward
            self.energy_tracker.consecutive_target_reached += 1
            unnecessary_penalty = -self.reward_weights.unnecessary_penalty * np.abs(
                j_exponent
            )
        else:
            self.energy_tracker.consecutive_target_reached = 0
        reward = (
            alignment_penalty
            + energy_penalty
            + progress_reward
            + dj_penalty
            + max_j_margin_penalty
            + dmx_penalty
            + unnecessary_penalty
        )
        done, truncated, terminal_reward = self.terminal_condition()
        reward += terminal_reward
        # if (
        #     self.energy_tracker.consecutive_target_reached
        #     >= self.consecutive_success_threshold
        # ):
        #     done = True
        #     reward += self.reward_weights.win_reward
        # elif self.energy_tracker.iterations > self.max_steps:
        #     done = True
        #     truncated = True
        #     reward += -self.reward_weights.loss_reward

        is_success = done and not truncated
        reward = float(reward)
        ret_obs = {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": (
                self.target_condition.x
                if self.conditions.mode == "vector"
                else self.target_condition
            ),
        }
        reward_components = {
            "alignment_penalty": alignment_penalty,
            "energy_penalty": energy_penalty,
            "progress_reward": progress_reward,
            "dj_penalty": dj_penalty,
            "max_j_margin_penalty": max_j_margin_penalty,
            "dmx_penalty": dmx_penalty,
            "unnecessary_penalty": unnecessary_penalty,
        }
        # print(f"reward: {reward_components}")
        self.is_success = done and is_success
        extra_info = {
            "current_density": (
                float(self.j[0])
                if isinstance(self.j, (np.ndarray, list))
                else float(self.j)
            ),
            "abs(j)": (np.abs(self.j).squeeze()),
            # "init_condition": self.init_condition.x,
            # "target_condition": self.target_condition.x,
            "target_diff": abs(achieved - self.target_condition.x),
            **reward_components,
            # "energy_penalty": energy_penalty,
            # "max_j_margin_penalty": max_j_margin_penalty,
        }
        try:
            wandb.log(extra_info)
            self.render()
        except:
            ...
        return (
            ret_obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": done and is_success,
                "steps": self.energy_tracker.iterations,
                **extra_info,
            },
        )

    def terminal_condition(self):
        # look back at the last k steps and check if the target is reached
        self.success_threshold = 0.05
        if self.energy_tracker.iterations < self.max_steps:
            return False, False, 0
        k = self.consecutive_success_threshold
        is_target_reached = np.all(
            np.abs(
                np.asarray(self.observation_tracker.mx_list)[-k:]
                - self.target_condition.x
            )
            <= self.success_threshold
        )
        done, truncated = False, False

        reward = 0
        if is_target_reached:
            done = True
            reward = self.reward_weights.win_reward
        else:
            done = True
            truncated = True
            reward = -self.reward_weights.loss_reward

        # look also at the last k steps and see if the current density is 0
        punish_non_zero_current = np.power(
            np.abs(np.asarray(self.energy_tracker.amplitudes)[-k:]), 0.1
        )
        # reward -= 1e-4 * punish_non_zero_current.sum()
        # print(f"done computing terminal: {is_target_reached}")
        return done, truncated, reward

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def get_observations(self, log: dict, j: float):
        mx, my, mz = log["layer_0_mx"], log["layer_0_my"], log["layer_0_mz"]
        # TODO add wait time or smoothing
        normed_obs, obs = None, None
        last_n = 100
        mx, my, mz = (
            np.asarray(mx)[-last_n:].mean(),
            np.asarray(my)[-last_n:].mean(),
            np.asarray(mz)[-last_n:].mean(),
        )
        dmx, dmy, dmz = self.observation_tracker.add_observation(mx, my, mz)
        obs = [self.target_condition.x, mx, my, mz, dmx, dmy, dmz, j]
        normed_obs = [
            normalise_observation_unit(
                self.target_condition.x, "target", self.observation_bounds
            ),
            normalise_observation_unit(mx, "mx", self.observation_bounds),
            normalise_observation_unit(my, "my", self.observation_bounds),
            normalise_observation_unit(mz, "mz", self.observation_bounds),
            normalise_observation_unit(dmx, "dmx", self.observation_bounds),
            normalise_observation_unit(dmy, "dmy", self.observation_bounds),
            normalise_observation_unit(dmz, "dmz", self.observation_bounds),
            normalise_observation_unit(j, "j", self.observation_bounds),
        ]
        normed_obs = np.asarray(normed_obs, dtype=np.float32)
        obs = np.asarray(obs, dtype=np.float32)
        return obs, normed_obs

    def compute_observation(self, j: float):
        if isinstance(j, (np.ndarray, list)):
            # print("[warn] j is an array")
            j = j[0]
        log = self.run_simulation(j)
        return self.get_observations(log, j)

    def render(self, mode="human"):
        if self.is_success:
            import matplotlib.pyplot as plt

            # Create full time array spanning the entire possible range
            full_time = np.asarray(
                [
                    tindx * self.per_sample_time * 1e9
                    for tindx in range(self.max_steps + 1)
                ]
            )
            # Create array of current densities, filled with zeros
            current_densities = np.asarray([0 for _ in range(self.max_steps + 1)])

            actual_amplitudes = (
                np.asarray(self.energy_tracker.amplitudes).squeeze().flatten()
            )
            current_densities[: len(actual_amplitudes)] = actual_amplitudes
            # Add debug prints
            # Create matplotlib figure with 2 subplots
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot current density on left y-axis
            ax.plot(
                full_time,
                current_densities,
                "-",
                color="navy",
                linewidth=2,
            )
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("Current Density (A/m²)", color="navy")
            ax.tick_params(axis="y", labelcolor="navy")

            ax.grid(True)
            ax.set_title(
                f"Max Current: {max(current_densities)/1e12:.4f} TA/m²; Min current: {min(current_densities)/1e12:.4f} TA/m²; ",
                fontsize=16,
            )

            # draw vertical line where the eval is done
            ax.axvline(
                x=(self.max_steps - self.consecutive_success_threshold)
                * self.per_sample_time
                * 1e9,
                color="forestgreen",
                linestyle="--",
            )
            ax_tw = ax.twinx()

            mx_list = np.asarray(self.observation_tracker.mx_list)
            ax_tw.plot(
                full_time[: len(mx_list)],
                mx_list,
                "-",
                color="crimson",
                linewidth=2,
            )
            ax_tw.plot(
                full_time[: len(mx_list)][-1],
                mx_list[-1],
                "o",
                color="crimson",
                linewidth=3,
            )
            ax_tw.set_ylabel("Trajectory", color="crimson")
            ax_tw.tick_params(axis="y", labelcolor="crimson")
            plt.tight_layout()

            # Save plot to file and log to wandb
            # generate uuiid
            plot_id = uuid.uuid4()
            plt.savefig(f"current_density_plot_{plot_id}.png")
            wandb.log(
                {
                    "current_density_plot": wandb.Image(
                        f"current_density_plot_{plot_id}.png"
                    )
                }
            )
            plt.close()  # Close the figure to free memory

            # delete the file
            os.remove(f"current_density_plot_{plot_id}.png")

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)

        self.observation_tracker = (
            ObservationTrackerVector()
            if self.conditions.mode == "vector"
            else ObservationTrackerAngle()
        )
        self.observation_tracker.reset()
        self.energy_tracker = EnergyTracker()
        self.success_rate = 0
        self.is_success = False
        self.j = 0
        self.prev_exponent = 0
        self.prev_j = 0

        self.Ms = self.np_random.uniform(
            self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
        )
        self.Ku = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )

        self.device = create_n_layer_device(self.Ms, self.Ku)

        self.init_condition, self.target_condition = (
            self.conditions.randomize_start_target_conditions()
        )
        dev_condition_set: CVector = self.init_condition
        if self.conditions.mode == "angle":
            # relax with no current
            dev_condition_set = VectorObj(self.init_condition, 0.0, 1.0).to_cvector()
        self.device.setLayerMagnetisation(f"layer_0", dev_condition_set)

        self.device.runSimulation(5e-9, self.int_time, self.int_time)
        obs, normed_obs = self.compute_observation(self.j)
        achieved = None
        if self.conditions.mode == "vector":
            _, mx, my, mz, _, _, _, _ = obs
            achieved = mx
        elif self.conditions.mode == "angle":
            _, theta, _, _, _, _ = obs
            achieved = theta
        return {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": (
                self.target_condition.x
                if self.conditions.mode == "vector"
                else self.target_condition
            ),
        }
