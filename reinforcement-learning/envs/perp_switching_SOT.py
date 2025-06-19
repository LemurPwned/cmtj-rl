import os
import uuid
from dataclasses import dataclass, field
from typing import Literal

import gym
import numpy as np
from cmtj import *
from cmtj.utils import echarge, hbar

import wandb

PARALLEL_THETA = np.deg2rad(90)
ANTIPARALLEL_THETA = np.deg2rad(270)


J_OFFSET = 1
J_BOUND = 13.5
GLOBAL_J_BOUNDS = {"min": -J_BOUND + J_OFFSET, "max": J_BOUND - J_OFFSET}
V_BOUNDS = {"min": -1, "max": 1}
# K_BOUND = {"min": 190e3, "max": 200e3}
# K_BOUND = {"min": 0.8e6, "max": 2.e6}
# MS_BOUND = {"min": 0.8, "max": 0.95}

DISP = 0.1
KPIV = 0.95e6  # M
MSPIV = 0.95  # TPIV
SH_ANGLE = 0.35
K_BOUND = {"min": KPIV * (1 - DISP), "max": KPIV * (1 + DISP)}
MS_BOUND = {"min": MSPIV * (1 - DISP), "max": MSPIV * (1 + DISP)}
TFM_BOUND = {"min": 1e-9, "max": 1.5e-9}
DK = 0.25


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


def create_sot_device(Ms: float, Ku: float, tfm: float = 1e-9):
    damping = 0.035
    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    Kdir = CVector(0.0, 0.0, 1.0)
    li = Layer(
        f"layer_0",
        mag=CVector(0.1, 0.1, 1.0),
        anis=Kdir,
        Ms=Ms,
        thickness=tfm,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
    )
    # mostly in y direction
    pvector = CVector(0.0, 1, 0.0)
    li.setReferenceLayer(pvector)
    li.setAnisotropyDriver(ScalarDriver.getConstantDriver(Ku))
    j1 = Junction([li])
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


def device_simulation(
    device: Junction,
    j_density: float,
    k: float,
    per_sample_time: float,
    int_time: float,
):
    device.clearLog()
    layer_0 = device.getLayer("layer_0")
    torque_amplitude = (hbar / (2 * echarge)) * (
        SH_ANGLE * j_density / (layer_0.Ms * layer_0.thickness)
    )
    # we're driving with Hdl only in this geometry
    device.setLayerDampingLikeTorqueDriver("all", constantDriver(torque_amplitude))
    device.setLayerAnisotropyDriver("all", constantDriver(k))
    device.setLayerExternalFieldDriver(
        "all",
        AxialDriver(
            constantDriver(1e3),  # must bias the field
            constantDriver(0),
            constantDriver(0),
        ),
    )
    device.runSimulation(per_sample_time, int_time, int_time)
    return device.getLog()


class Conditions:
    def __init__(self, mode: Literal["vector", "angle"] = "vector"):
        self.mode = mode
        self.parallel_condition = CVector(0, 0, 1)
        self.antiparallel_condition = CVector(0, 0, -1)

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
        self.obs_bounds = {
            "target": {"min": -1, "max": 1},
            "mx": {"min": -1, "max": 1},
            "my": {"min": -1, "max": 1},
            "mz": {"min": -1, "max": 1},
            "dmx": {"min": -2, "max": 2},
            "dmy": {"min": -2, "max": 2},
            "dmz": {"min": -2, "max": 2},
            "j": GLOBAL_J_BOUNDS,  # logscale
            "V": V_BOUNDS,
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
class ObservationTrackerVector:
    prev_mx: float = 0
    prev_my: float = 0
    prev_mz: float = 0
    prev_V: float = 0
    mx_list: list[float] = field(default_factory=list)
    my_list: list[float] = field(default_factory=list)
    mz_list: list[float] = field(default_factory=list)
    K_list: list[float] = field(default_factory=list)
    V_list: list[float] = field(default_factory=list)

    def reset(self):
        self.prev_mx = 0
        self.prev_my = 0
        self.prev_mz = 0
        self.mx_list = []
        self.my_list = []
        self.mz_list = []
        self.K_list = []
        self.V_list = []

    def add_observation(self, mx: float, my: float, mz: float, K: float, V: float):
        self.mx_list.append(mx)
        self.my_list.append(my)
        self.mz_list.append(mz)
        self.K_list.append(K)
        derivative_mx = mx - self.prev_mx
        derivative_my = my - self.prev_my
        derivative_mz = mz - self.prev_mz
        self.prev_mx = mx
        self.prev_my = my
        self.prev_mz = mz
        self.prev_V = V
        self.V_list.append(V)
        return derivative_mx, derivative_my, derivative_mz


@dataclass
class RewardWeights:
    alignment_penalty: float = 15
    energy_penalty: float = 3
    dj_penalty: float = 0
    progress_reward: float = 2
    win_reward: float = 1500
    loss_reward: float = 1000
    max_j_margin_penalty: float = 0
    dm_penalty: float = 0
    unnecessary_penalty: float = 0
    switching_direction_reward: float = 1.0
    momentum_reward: float = 0.0
    switching_efficiency_reward: float = -0.0


class PerpSwitchingSOTEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        per_sample_time: float,
        int_time: float = 1e-13,
        consecutive_success_threshold: int = 35,
        include_vcma: bool = True,
    ):
        self.include_vcma = include_vcma
        self.reward_weights = RewardWeights()
        self.consecutive_success_threshold = consecutive_success_threshold
        self.max_steps = max_steps
        self.per_sample_time = per_sample_time
        self.int_time = int_time
        self.device_bounds = {
            "K": K_BOUND,
            "Ms": MS_BOUND,
            "dK": DK,
            "tfm": TFM_BOUND,
        }

        self.conditions = Conditions(mode="vector")

        self.control_bounds = {"j": GLOBAL_J_BOUNDS, "V": V_BOUNDS}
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
        self.use_reference_device = True
        self.reference_device = None
        self.reference_tracker = ObservationTrackerVector()
        self.success_threshold = 0.05
        self.mode = "test_period"
        if self.mode == "plain":
            self.step = self.step_plain
        elif self.mode == "test_period":
            self.step = self.step_test_period
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        wandb.init(
            project="Perpendicular Switching",
            name="SOT Switching",
            group="SOT test runs",
            config={
                **self.reward_weights.__dict__,
                "max_steps": self.max_steps,
                "per_sample_time": self.per_sample_time,
                "int_time": self.int_time,
                "consecutive_success_threshold": self.consecutive_success_threshold,
                "J_OFFSET": J_OFFSET,
                "J_BOUND": J_BOUND,
                "mode": self.mode,
            },
            save_code=True,
            # settings=wandb.Settings(code_dir=os.path.abspath(__file__))
        )
        wandb.run.log_code(".", include_fn=lambda path: path == __file__)

    def continuous2real(self, action: np.ndarray) -> np.ndarray:
        jaction = action[0]
        vaction = action[1]
        jreal = ((jaction + 1) / 2) * (
            self.control_bounds["j"]["max"] - self.control_bounds["j"]["min"]
        ) + self.control_bounds["j"]["min"]
        vreal = ((vaction + 1) / 2) * (
            self.control_bounds["V"]["max"] - self.control_bounds["V"]["min"]
        ) + self.control_bounds["V"]["min"]
        return jreal, vreal

    def run_simulation(self, j_density: float, k: float):
        base_log = device_simulation(
            self.device, j_density, k, self.per_sample_time, self.int_time
        )
        if self.use_reference_device:
            ref_log = device_simulation(
                self.reference_device,
                j_density,
                self.Ku,
                self.per_sample_time,
                self.int_time,
            )
            return base_log, ref_log
        return base_log

    def step_plain(self, action: np.ndarray):
        j_exponent, self.V = self.continuous2real(action)

        self.K_vcma = self.Ku * (1 + self.V * DK)

        self.j = np.power(10, np.abs(j_exponent) + J_OFFSET) * np.sign(j_exponent)
        prev_m = self.observation_tracker.prev_mz
        der_j = self.j - self.prev_j
        der_exponent = j_exponent - self.prev_exponent
        self.prev_exponent = j_exponent
        self.prev_j = self.j
        self.energy_tracker.add_amplitude(
            self.j, self.energy_tracker.iterations * self.per_sample_time * 1e9
        )
        done, truncated = False, False
        obs, normed_obs = self.compute_observation(self.j, self.V, self.K_vcma)
        achieved = None
        _, mx, my, mz, _, _, _, _, _ = obs
        achieved = mz

        dmz = mz - prev_m
        dmz_penalty = -self.reward_weights.dm_penalty * dmz**2
        alignment_error = achieved - self.target_condition.z
        alignment_penalty = -self.reward_weights.alignment_penalty * (
            alignment_error**2
        )
        energy_penalty = (
            -self.reward_weights.energy_penalty
            # * np.log10((self.energy_tracker.iterations + 1) ** 2)
            * (np.abs(j_exponent) + J_OFFSET * self.V**2)
        )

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
            + max_j_margin_penalty
            + dmz_penalty
            + unnecessary_penalty
        )
        done, truncated, terminal_reward = self.terminal_condition_plain()
        reward += terminal_reward

        self.is_success = done and not truncated
        reward = float(reward)
        ret_obs = {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": (self.target_condition.z),
        }
        reward_components = {
            "alignment_penalty": alignment_penalty,
            "energy_penalty": energy_penalty,
            "progress_reward": progress_reward,
            "max_j_margin_penalty": max_j_margin_penalty,
            "dmz_penalty": dmz_penalty,
            "unnecessary_penalty": unnecessary_penalty,
        }

        extra_info = {
            "current_density": (
                float(self.j[0])
                if isinstance(self.j, (np.ndarray, list))
                else float(self.j)
            ),
            "abs(j)": (np.abs(self.j).squeeze()),
            "abs(V)": (np.abs(self.V).squeeze()),
            "K_vcma": self.K_vcma,
            "target_diff": abs(achieved - self.target_condition.z),
            **reward_components,
        }
        try:
            wandb.log(extra_info)
            self.render()
        except:
            ...
        extra_info["mz"] = mz
        extra_info["j"] = self.j
        extra_info["V"] = self.V
        return (
            ret_obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": self.is_success,
                "steps": self.energy_tracker.iterations,
                **extra_info,
            },
        )

    def step_test_period(self, action: np.ndarray):
        j_exponent, self.V = self.continuous2real(action)

        self.K_vcma = self.Ku * (1 + self.V * DK)

        self.j = np.power(10, np.abs(j_exponent) + J_OFFSET) * np.sign(j_exponent)

        self.prev_exponent = j_exponent
        self.prev_j = self.j
        self.energy_tracker.add_amplitude(
            self.j, self.energy_tracker.iterations * self.per_sample_time * 1e9
        )
        done, truncated = False, False
        obs, normed_obs = self.compute_observation(self.j, self.V, self.K_vcma)
        achieved = None

        _, mx, my, mz, _, _, _, _, _ = obs
        achieved = mz
        dV = self.V - self.observation_tracker.prev_V
        energy_penalty = -self.reward_weights.energy_penalty * (
            np.abs(j_exponent) + 13 * dV**2
        )

        done, truncated, terminal_reward, mz_final = self.terminal_condition_eval()
        alignment_penalty = 0
        if not done:
            alignment_penalty = -self.reward_weights.alignment_penalty * (
                abs(mz - self.target_condition.z) ** 2
            )

        switching_direction_reward = self.compute_switching_direction_reward(mz, self.j)
        progress_reward = self.compute_switching_progress_reward(
            mz, prev_mz=self.observation_tracker.prev_mz
        )
        reward = (
            energy_penalty
            + terminal_reward
            + alignment_penalty
            + switching_direction_reward
            + progress_reward
        )

        self.is_success = done and not truncated
        reward = float(reward)
        ret_obs = {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": self.target_condition.z,
        }
        reward_components = {
            "terminal_reward": terminal_reward,
            "energy_penalty": energy_penalty,
            "alignment_penalty": alignment_penalty,
            "switching_direction_reward": switching_direction_reward,
            "progress_reward": progress_reward,
        }
        extra_info = {
            "current_density": (
                float(self.j[0])
                if isinstance(self.j, (np.ndarray, list))
                else float(self.j)
            ),
            "abs(j)": (np.abs(self.j).squeeze()),
            "abs(V)": (np.abs(self.V).squeeze()),
            "sgn(j) - sgn(mz)": np.sign(self.j) - np.sign(mz),
            "K_vcma": self.K_vcma,
            "mz_final": mz_final,
            "target_diff": abs(achieved - self.target_condition.z),
            **reward_components,
        }
        try:
            wandb.log(extra_info)
            self.render()
        except:
            ...
        if self.use_reference_device:
            # add reference mz to the extra_info
            extra_info["ref_mz"] = self.reference_tracker.mz_list[-1]
        extra_info["mz"] = mz
        extra_info["j"] = self.j
        extra_info["V"] = self.V
        return (
            ret_obs,
            reward,
            done,
            {
                "TimeLimit.truncated": truncated,
                "is_success": self.is_success,
                "steps": self.energy_tracker.iterations,
                **extra_info,
            },
        )

    def terminal_condition_eval(self):
        """
        This function relaxes the magnetisation with the 0 controls for a period of time
        and checks if the magnetisation is close to the target.
        No inputs are used, i.e. j = 0, V = 0
        """
        done, truncated = False, False
        reward = 0
        if self.energy_tracker.iterations < self.max_steps:
            return False, False, 0, None
        relax_time = 1.5e-9
        log = device_simulation(
            self.device,
            0,
            self.Ku,
            per_sample_time=relax_time,  # relax for 5 ns
            int_time=self.int_time,
        )
        if self.use_reference_device:
            ref_log = device_simulation(
                self.reference_device,
                0,
                self.Ku,
                per_sample_time=relax_time,  # relax for 5 ns
                int_time=self.int_time,
            )
            self.eval_log_reference = ref_log["layer_0_mz"]
        self.eval_log = log["layer_0_mz"]
        self.eval_log_time = np.asarray(log["time"]) * 1e9
        mz_final = np.mean(self.eval_log[:-100])
        # print(f"mz_final: {mz_final}")

        if np.abs(mz_final - self.target_condition.z) <= self.success_threshold:
            done = True
            reward = self.reward_weights.win_reward
        else:
            done = True
            truncated = True
            reward = -self.reward_weights.loss_reward
        return done, truncated, reward, mz_final

    def terminal_condition_plain(self):
        # look back at the last k steps and check if the target is reached
        self.success_threshold = 0.05
        if self.energy_tracker.iterations < self.max_steps:
            return False, False, 0
        k = self.consecutive_success_threshold
        is_target_reached = np.all(
            np.abs(
                np.asarray(self.observation_tracker.mz_list)[-k:]
                - self.target_condition.z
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
        return done, truncated, reward

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def get_observations(self, log: dict, j: float, v: float, k: float):
        mx, my, mz = log["layer_0_mx"], log["layer_0_my"], log["layer_0_mz"]
        # TODO add wait time or smoothing
        normed_obs, obs = None, None
        last_n = 100
        mx, my, mz = (
            np.asarray(mx)[-last_n:].mean(),
            np.asarray(my)[-last_n:].mean(),
            np.asarray(mz)[-last_n:].mean(),
        )
        dmx, dmy, dmz = self.observation_tracker.add_observation(mx, my, mz, k, v)
        obs = [self.target_condition.z, mx, my, mz, dmx, dmy, dmz, j, v]
        normed_obs = [
            normalise_observation_unit(
                self.target_condition.z, "target", self.observation_bounds
            ),
            normalise_observation_unit(mx, "mx", self.observation_bounds),
            normalise_observation_unit(my, "my", self.observation_bounds),
            normalise_observation_unit(mz, "mz", self.observation_bounds),
            normalise_observation_unit(dmx, "dmx", self.observation_bounds),
            normalise_observation_unit(dmy, "dmy", self.observation_bounds),
            normalise_observation_unit(dmz, "dmz", self.observation_bounds),
            normalise_observation_unit(j, "j", self.observation_bounds),
            normalise_observation_unit(v, "V", self.observation_bounds),
        ]
        normed_obs = np.asarray(normed_obs, dtype=np.float32)
        obs = np.asarray(obs, dtype=np.float32)
        return obs, normed_obs

    def compute_observation(self, j: float, v: float, k: float):
        if isinstance(j, (np.ndarray, list)):
            j = j[0]
        if isinstance(v, (np.ndarray, list)):
            v = v[0]
        if self.use_reference_device:
            log, ref_log = self.run_simulation(j, k)
            mx, my, mz = (
                ref_log["layer_0_mx"],
                ref_log["layer_0_my"],
                ref_log["layer_0_mz"],
            )
            last_n = 100
            mx, my, mz = (
                np.asarray(mx)[-last_n:].mean(),
                np.asarray(my)[-last_n:].mean(),
                np.asarray(mz)[-last_n:].mean(),
            )
            self.reference_tracker.add_observation(mx, my, mz, self.Ku, 0)
        else:
            log = self.run_simulation(j, k)
        return self.get_observations(log, j, v, k)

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

            if self.use_reference_device:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
                ax = ax1
            else:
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
                f"Max Current: {max(current_densities)/1e12:.4f} TA/m²; "
                f"Min current: {min(current_densities)/1e12:.4f} TA/m²; ",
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

            mz_list = (
                self.observation_tracker.mz_list.copy()
            )  # Make a copy to avoid modifying original
            tm = full_time[: len(mz_list)].tolist()  # Convert to list for extending
            if self.mode == "test_period" and hasattr(self, "eval_log"):
                mz_list.extend(self.eval_log)
                eval_log_corrected = self.eval_log_time + tm[-1]
                tm.extend(eval_log_corrected.tolist())
            mz_list = np.asarray(mz_list)  # Convert to numpy array after extending
            ax_tw.plot(
                tm,
                mz_list,
                "-",
                color="crimson",
                linewidth=2,
            )
            ax_tw.plot(
                tm[-1],
                mz_list[-1],
                "o",
                color="crimson",
                linewidth=3,
            )
            ax_tw.set_ylabel("Magnetization (mz)", color="crimson")
            ax_tw.tick_params(axis="y", labelcolor="crimson")

            # Add third axis for V values
            ax_v = ax.twinx()
            ax_v.spines["right"].set_position(("outward", 60))
            v_list = np.asarray(self.observation_tracker.V_list)
            ax_v.plot(
                full_time[: len(v_list)],
                v_list,
                "-",
                color="orange",
                linewidth=2,
            )
            ax_v.set_ylabel("V value", color="orange")
            ax_v.tick_params(axis="y", labelcolor="orange")
            ax_v.set_ylim([-1.1, 1.1])

            # Add fourth axis for K values
            ax_k = ax.twinx()
            # Offset the right spine of ax_k further out
            ax_k.spines["right"].set_position(("outward", 120))

            k_list = np.asarray(self.observation_tracker.K_list)
            ax_k.plot(
                full_time[: len(k_list)],
                k_list,
                "-",
                color="purple",
                linewidth=2,
            )
            ax_k.set_ylabel("K value (J/m³)", color="purple")
            ax_k.tick_params(axis="y", labelcolor="purple")

            if self.use_reference_device:
                # Plot for reference device
                ref_mz_list = self.reference_tracker.mz_list.copy()
                ref_tm = full_time[: len(ref_mz_list)].tolist()
                if self.mode == "test_period" and hasattr(self, "eval_log_reference"):
                    ref_mz_list.extend(self.eval_log_reference)
                    # we need to add the last ref_tm to the eval_log_time
                    eval_log_corrected = self.eval_log_time + ref_tm[-1]
                    ref_tm.extend(eval_log_corrected.tolist())
                ref_mz_list = np.asarray(ref_mz_list)

                # Use ref_tm here instead of tm
                ax2.plot(ref_tm, ref_mz_list, "-", color="crimson", linewidth=2)
                ax2.plot(
                    ref_tm[-1],
                    ref_mz_list[-1],
                    "o",
                    color="crimson",
                    linewidth=3,
                )
                ax2.set_xlabel("Time (ns)")
                ax2.set_ylabel("Magnetization (mz)", color="crimson")
                ax2.tick_params(axis="y", labelcolor="crimson")
                ax2.set_title("Reference Device Magnetization", fontsize=16)
                ax2.grid(True)
                ax2.set_ylim([-1.1, 1.1])

            # Add vertical red line at max_steps (start of eval period)
            eval_start_time = self.max_steps * self.per_sample_time * 1e9
            ax.axvline(
                x=eval_start_time,
                color="red",
                linestyle="-",
                linewidth=1.5,
                label="Eval start",
            )
            ax.legend()

            if self.use_reference_device:
                ax2.axvline(
                    x=eval_start_time,
                    color="red",
                    linestyle="-",
                    linewidth=1.5,
                    label="Eval start",
                )
                ax2.legend()

            plt.tight_layout()

            # Save plot to file and log to wandb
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

        self.observation_tracker = ObservationTrackerVector()
        self.observation_tracker.reset()
        self.energy_tracker = EnergyTracker()
        self.success_rate = 0
        self.is_success = False
        self.j = 0
        self.prev_exponent = 0
        self.prev_j = 0
        self.V = 0

        self.Ms = self.np_random.uniform(
            self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
        )
        self.Ku = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )
        self.tfm = self.np_random.uniform(
            self.device_bounds["tfm"]["min"], self.device_bounds["tfm"]["max"]
        )
        self.device = create_sot_device(self.Ms, self.Ku, self.tfm)
        if self.use_reference_device:
            self.reference_device = create_sot_device(self.Ms, self.Ku, self.tfm)
            self.reference_tracker = ObservationTrackerVector()
            self.reference_tracker.reset()
        self.K_vcma = self.Ku * (1 + self.V * DK)

        self.init_condition, self.target_condition = (
            self.conditions.randomize_start_target_conditions()
        )
        dev_condition_set: CVector = self.init_condition
        self.device.setLayerMagnetisation("layer_0", dev_condition_set)
        self.device.runSimulation(5e-9, self.int_time, self.int_time)

        if self.use_reference_device:
            # repeat the same initial condition for the reference device
            self.reference_device.setLayerMagnetisation("layer_0", dev_condition_set)
            self.reference_device.runSimulation(5e-9, self.int_time, self.int_time)

        obs, normed_obs = self.compute_observation(self.j, self.V, self.Ku)
        achieved = None

        _, mx, my, mz, _, _, _, _, _ = obs
        achieved = mz

        return {
            "observation": normed_obs,
            "achieved_goal": achieved,
            "desired_goal": self.target_condition.z,
        }

    def compute_switching_direction_reward(self, mz: float, j: float) -> float:
        """Reward for applying current in the correct direction for switching"""
        target_mz = self.target_condition.z
        current_mz = mz

        # If we need to switch from +1 to -1, positive current helps
        # If we need to switch from -1 to +1, negative current helps
        desired_direction = current_mz - target_mz

        # Reward when current direction aligns with needed switching direction
        if abs(desired_direction) > self.success_threshold:
            # - (1) * 1 = -1
            # - (-1) * 1 = 1
            direction_alignment = -np.sign(target_mz) * np.sign(j)
            # exp = np.log10(np.abs(j))
            return (
                self.reward_weights.switching_direction_reward
                * direction_alignment
                # * (exp - J_OFFSET)
                # / 2
            )
        return 0

    def compute_switching_progress_reward(self, mz: float, prev_mz: float) -> float:
        """Reward for making progress toward the target"""
        target_mz = self.target_condition.z

        # Calculate distances before and after
        prev_distance = abs(prev_mz - target_mz)
        current_distance = abs(mz - target_mz)

        # Reward reduction in distance to target
        progress = prev_distance - current_distance

        return self.reward_weights.momentum_reward * progress

    def compute_threshold_crossing_reward(self, mz: float, prev_mz: float) -> float:
        """Large reward for crossing the zero magnetization threshold"""
        target_mz = self.target_condition.z

        # Check if we crossed zero in the right direction
        if target_mz > 0:  # Target is +1
            if prev_mz <= 0 and mz > 0:
                return self.reward_weights.switching_efficiency_reward
        else:  # Target is -1
            if prev_mz >= 0 and mz < 0:
                return self.reward_weights.switching_efficiency_reward

        return 0

    def compute_efficiency_reward(
        self, alignment_error: float, j_exponent: float
    ) -> float:
        """Reward efficient switching - low energy when close to target"""
        if abs(alignment_error) < self.success_threshold:
            # When close to target, reward low current usage
            efficiency = 1.0 / (abs(j_exponent) + 1.0)
            return self.reward_weights.switching_efficiency_reward * efficiency
        else:
            # When far from target, don't penalize high current as much
            return 0
