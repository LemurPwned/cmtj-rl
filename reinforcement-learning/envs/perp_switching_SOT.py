import os
import uuid
from dataclasses import dataclass, field
from typing import Literal

import gym
import numpy as np
from cmtj import AxialDriver, CVector, Junction, Layer, constantDriver
from cmtj.utils import echarge, hbar
from envs.env_utils import normalise_observation_unit

import wandb

DISP = 0.1
KPIV = 0.95e6
MSPIV = 0.95
SH_ANGLE = 0.35
DK = 0.25
TFM_BOUND = {"min": 1e-9, "max": 1.5e-9}


def plot_trajectories(
    trajectories: list[dict],
    alpha: float = 0.01,
    plot_difference: bool = True,
):
    """Plot the successful trajectories on 2 or 3 separate plots with zoomed insets"""
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401

    with plt.style.context(["science", "nature"]):
        # Check if voltage data is present in any trajectory
        has_voltage = any("V" in traj for traj in trajectories)
        # Check if ref_mz data is present in any trajectory
        has_ref_mz = any("ref_mz" in traj for traj in trajectories)

        # Determine number of columns and figure size
        num_cols = 2  # Base: mz and j
        if has_voltage:
            num_cols += 1
        if has_ref_mz:
            num_cols += 1
        if plot_difference:
            num_cols += 1

        w, h = plt.figaspect(1 / num_cols)
        fig, axes = plt.subplots(1, num_cols, figsize=(w, h), dpi=300)

        # Ensure axes is always a list
        if num_cols == 1:
            axes = [axes]

        # Define the plots data
        plot_configs = [
            {"data_key": "mz", "ylabel": "$m_z$", "ylim": [-1.1, 1.1]},
            {"data_key": "j", "ylabel": r"$j$ $(\mathrm{TA/m^2})$", "ylim": None},
        ]

        # Add voltage configuration if voltage data is present
        if has_voltage:
            plot_configs.append(
                {
                    "data_key": "V",
                    "ylabel": r"$\mathrm{V}$ $(\mathrm{V})$",
                    "ylim": None,
                }
            )

        # Add ref_mz configuration if ref_mz data is present
        if has_ref_mz:
            plot_configs.append(
                {
                    "data_key": "ref_mz",
                    "ylabel": r"$m_z^{\mathrm{ref}}$",
                    "ylim": [-1.1, 1.1],
                }
            )
        if plot_difference:
            plot_configs.append(
                {
                    "data_key": "vcma_diff",
                    "ylabel": "$m_z^{\\mathrm{ref}} - m_z$",
                    "ylim": [-1.1, 1.1],
                }
            )

        # Plot each type of data
        for col, config in enumerate(plot_configs):
            # Main plot
            for traj in trajectories:
                color = "red" if traj["target"] == 1 else "blue"

                if config["data_key"] == "mz":
                    data = traj["mz"]
                elif config["data_key"] == "j":
                    j_key = (
                        "j"
                        if "j" in traj
                        else (
                            "current_density" if "current_density" in traj else "abs(j)"
                        )
                    )
                    if j_key in traj:
                        data = np.array(traj[j_key])
                        if np.max(np.abs(data)) > 1e10:  # Convert to TA/m² if needed
                            data = data / 1e12
                    else:
                        continue
                elif config["data_key"] == "V":
                    if "V" in traj:
                        data = np.array(traj["V"])
                    else:
                        continue
                elif config["data_key"] == "ref_mz":
                    if "ref_mz" in traj:
                        data = np.array(traj["ref_mz"])
                    else:
                        continue

                elif config["data_key"] == "vcma_diff":
                    if "ref_mz" in traj:
                        data = np.array(traj["ref_mz"]) - np.array(traj["mz"])
                    else:
                        continue

                axes[col].plot(
                    traj["time"],
                    data,
                    color=color,
                    alpha=alpha,
                )

            # Configure main plots
            axes[col].set_xlabel("Time (ns)")
            axes[col].set_ylabel(config["ylabel"])
            if config["ylim"]:
                axes[col].set_ylim(config["ylim"])
            axes[col].grid(True, alpha=0.3)
            # axes[col].set_xlim([-0.01, 0.08])

        # Add a legend to explain the colors
        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D([0], [0], color="red", lw=2, label="$m_z^* = 1$"),
            Line2D([0], [0], color="blue", lw=2, label="$m_z^* = -1$"),
        ]
        axes[0].legend(
            handles=legend_elements, loc="lower right", bbox_to_anchor=(0.99, 0.01)
        )

        # Add subplot labels
        xpos = 0.07
        ypos_left = 0.89
        fontsize = 14
        subplot_labels = ["a)", "b)"]
        if has_voltage:
            subplot_labels.append("c)")
        if has_ref_mz:
            subplot_labels.append("d)")
        if plot_difference:
            subplot_labels.append("e)")
        for i in range(num_cols):
            axes[i].text(
                xpos,
                ypos_left,
                subplot_labels[i],
                transform=axes[i].transAxes,
                fontsize=fontsize,
            )

        plt.tight_layout()
        return fig


def collect_n_successful_trajectories(model, env, n_trajectories=5, max_attempts=5):
    """Collect N successful trajectories using the RL model"""
    from collections import defaultdict

    # Dictionary to store trajectories data
    all_trajectories = []
    attempts = 0
    keys = [
        "j",
        "V",
        "current_density",
        "abs(j)",
        "target_diff",
        "mz",
        "ref_mz",
    ]
    if not env.envs[0].use_vcma:
        keys.remove("V")  # Run trajectory
    # Try until we get N successful trajectories or hit max attempts
    while len(all_trajectories) < n_trajectories and attempts < max_attempts:
        attempts += 1
        # print(
        #     f"Attempt {attempts}/{max_attempts}, found {len(all_trajectories)}/{n_trajectories} trajectories"
        # )

        # Data for this trajectory
        trajectory_data = defaultdict(list)

        # Reset environment
        obs = env.reset()
        _states = None

        target = env.envs[0].target_condition.z

        while True:
            action, _states = model.predict(obs, deterministic=True, state=_states)
            obs, _, done, info = env.step(action)
            # print(action)
            # break
            # Store data
            for k in keys:
                if k in info[0]:
                    trajectory_data[k].append(info[0][k])

            if done:
                if info[0]["is_success"]:
                    # Add time steps
                    trajectory_data["time"] = (
                        np.arange(len(trajectory_data["j"]))
                        * env.envs[0].per_sample_time
                        * 1e9
                    )  # in ns
                    trajectory_data["target"] = target
                    all_trajectories.append(trajectory_data)
                break

    print(
        f"Found {len(all_trajectories)} successful trajectories in {attempts} attempts"
    )
    return all_trajectories


def create_sot_device(Ms: float, Ku: float, tfm: float = 1e-9):
    damping = 0.035
    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    Kdir = CVector(0.0, 0.0, 1.0)
    li = Layer(
        "layer_0",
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
    li.setAnisotropyDriver(constantDriver(Ku))
    j1 = Junction([li])
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


def create_stt_device(Ms: float, Ku: float, tfm: float = 1e-9):
    damping = 0.035

    beta = np.sqrt(0.69)
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    Kdir = CVector(0.1, 0.1, 1.0)
    li = Layer.createSTTLayer(
        "layer_0",
        mag=CVector(0.1, 0.1, 1.0),
        anis=Kdir,
        Ms=Ms,
        thickness=tfm,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=0.69,
        spinPolarisation=spinPolarisation,
        beta=beta,
    )
    # mostly in y direction
    # pvector = CVector(1, 0, 0)
    pvector = CVector(0, 0, 1)
    li.setReferenceLayer(pvector)
    li.setAnisotropyDriver(constantDriver(Ku))
    j1 = Junction([li])
    j1.runSimulation(30e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


def sot_device_simulation(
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


def stt_device_simulation(
    device: Junction,
    j_density: float,
    k: float,
    per_sample_time: float,
    int_time: float,
):
    device.clearLog()
    device.setLayerCurrentDriver(
        "layer_0",
        constantDriver(j_density),
    )
    device.setLayerAnisotropyDriver(
        "all",
        constantDriver(k),
    )
    device.setLayerExternalFieldDriver(
        "all",
        AxialDriver(
            constantDriver(0),
            constantDriver(1e3),  # must bias the field
            constantDriver(0),
        ),
    )
    device.runSimulation(per_sample_time, int_time, int_time)
    return device.getLog()


class Conditions:
    def __init__(
        self,
        use_vcma: bool = True,
        j_bounds: dict[str, float] = None,
        v_bounds: dict[str, float] = None,
        use_small_obs_space: bool = False,
    ):
        self.use_small_obs_space = use_small_obs_space
        self.use_vcma = use_vcma
        self.parallel_condition = CVector(0, 0, 1)
        self.antiparallel_condition = CVector(0, 0, -1)
        self.j_bounds = j_bounds
        self.v_bounds = v_bounds

    def randomize_start_target_conditions(
        self, rng: np.random.Generator = None
    ) -> tuple[CVector, CVector]:
        if rng is None:
            rng = np.random.default_rng()
        start_condition = (
            self.parallel_condition
            if rng.random() < 0.5
            else self.antiparallel_condition
        )
        target_condition = (
            self.antiparallel_condition
            if start_condition == self.parallel_condition
            else self.parallel_condition
        )
        return start_condition, target_condition

    def get_obs_bounds(self) -> dict[str, dict[str, float]]:
        small_obs_bounds = {
            "target": {"min": -1, "max": 1},
            "mz": {"min": -1, "max": 1},
            "dmz": {"min": -2, "max": 2},
            "j": self.j_bounds,  # logscale
        }
        large_obs_bounds = {
            "target": {"min": -1, "max": 1},
            "mx": {"min": -1, "max": 1},
            "my": {"min": -1, "max": 1},
            "mz": {"min": -1, "max": 1},
            "dmx": {"min": -2, "max": 2},
            "dmy": {"min": -2, "max": 2},
            "dmz": {"min": -2, "max": 2},
            "j": self.j_bounds,  # logscale
        }
        self.obs_bounds = (
            small_obs_bounds if self.use_small_obs_space else large_obs_bounds
        )
        if self.use_vcma:
            self.obs_bounds["V"] = self.v_bounds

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
        return per_step_time * np.sum(self.amplitudes)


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
        self.prev_V = 0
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
    energy_penalty: float = 6
    progress_reward: float = 0
    win_reward: float = 1000
    loss_reward: float = -1500
    switching_direction_reward: float = 0.0
    momentum_reward: float = 0.0
    switching_efficiency_reward: float = -0.0


class PerpSwitchingSOTEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        j_log10_offset: float,
        j_log10_max: float,
        parameter_dispersion_percentage: float,
        per_sample_time: float,
        int_time: float = 1e-13,
        consecutive_success_threshold: int = 35,
        use_vcma: bool = True,
        device_type: Literal["SOT", "STT"] = "SOT",
        run_mode: Literal["full", "shortened"] = "full",
        dry: bool = False,
        success_threshold: float = 0.05,
        use_small_obs_space: bool = False,
    ):
        self.dry = dry
        if run_mode not in ("full", "shortened"):
            raise ValueError(f"Invalid run mode: {run_mode}")
        self.run_mode = run_mode
        self.device_type = device_type
        if device_type == "SOT":
            self.create_device = create_sot_device
            self.device_simulation = sot_device_simulation
        elif device_type == "STT":
            self.create_device = create_stt_device
            self.device_simulation = stt_device_simulation
        else:
            raise ValueError(f"Invalid device type: {device_type}")

        self.use_vcma = use_vcma
        self.use_small_obs_space = use_small_obs_space
        self.reward_weights = RewardWeights()
        self.consecutive_success_threshold = consecutive_success_threshold
        self.max_steps = max_steps
        self.per_sample_time = per_sample_time
        self.int_time = int_time

        self.parameter_dispersion_percentage = parameter_dispersion_percentage
        self.k_bounds = {
            "min": KPIV * (1 - self.parameter_dispersion_percentage),
            "max": KPIV * (1 + self.parameter_dispersion_percentage),
        }
        self.ms_bounds = {
            "min": MSPIV * (1 - self.parameter_dispersion_percentage),
            "max": MSPIV * (1 + self.parameter_dispersion_percentage),
        }
        self.j_log10_offset = j_log10_offset
        self.j_log10_max = j_log10_max
        # GLOBAL_J_BOUNDS = {"min": -J_BOUND + J_OFFSET, "max": J_BOUND - J_OFFSET}
        self.j_bounds = {
            "min": -self.j_log10_max + self.j_log10_offset,
            "max": self.j_log10_max - self.j_log10_offset,
        }
        self.v_bounds = {"min": -1, "max": 1}
        self.device_bounds = {
            "K": self.k_bounds,
            "Ms": self.ms_bounds,
            "dK": DK,
            "tfm": TFM_BOUND,
        }

        self.conditions = Conditions(
            use_vcma=use_vcma,
            j_bounds=self.j_bounds,
            v_bounds=self.v_bounds,
            use_small_obs_space=use_small_obs_space,
        )

        # Set up control bounds based on whether VCMA is used
        self.control_bounds = {"j": self.j_bounds}
        if self.use_vcma:
            self.control_bounds["V"] = self.v_bounds

        self.observation_bounds = self.conditions.get_obs_bounds()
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
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=-1,
                    high=1,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.prev_mz = 0
        self.use_reference_device = True if self.use_vcma else False
        self.reference_device = None
        self.reference_tracker = ObservationTrackerVector()
        self.success_threshold = success_threshold
        self.terminal_condition = (
            self.terminal_condition_eval
            if self.run_mode == "full"
            else self.terminal_condition_shortened
        )
        if not dry:
            wandb.init(
                project="Perpendicular Switching",
                name=f"{self.device_type} Switching",
                group=(
                    f"{self.device_type} ({self.run_mode}) (no VCMA)"
                    if not self.use_vcma
                    else f"{self.device_type} ({self.run_mode}) (VCMA)"
                ),
                config={
                    **self.reward_weights.__dict__,
                    "max_steps": self.max_steps,
                    "per_sample_time": self.per_sample_time,
                    "int_time": self.int_time,
                    "consecutive_success_threshold": self.consecutive_success_threshold,
                    "J_OFFSET": self.j_log10_offset,
                    "J_BOUND": self.j_log10_max,
                    "parameter_dispersion_percentage": self.parameter_dispersion_percentage,
                    "mode": self.run_mode,
                    "use_vcma": self.use_vcma,
                    "device_type": self.device_type,
                    "success_threshold": self.success_threshold,
                },
                save_code=True,
                # settings=wandb.Settings(code_dir=os.path.abspath(__file__))
            )
            wandb.run.log_code(".", include_fn=lambda path: path == __file__)

    def continuous2real(self, action: np.ndarray) -> tuple:
        jaction = action[0]
        jreal = ((jaction + 1) / 2) * (
            self.control_bounds["j"]["max"] - self.control_bounds["j"]["min"]
        ) + self.control_bounds["j"]["min"]

        if self.use_vcma:
            vaction = action[1]
            vreal = ((vaction + 1) / 2) * (
                self.control_bounds["V"]["max"] - self.control_bounds["V"]["min"]
            ) + self.control_bounds["V"]["min"]
            return jreal, vreal
        else:
            return jreal, 0.0  # V = 0 when VCMA is not used

    def run_simulation(self, j_density: float, k: float):
        base_log = self.device_simulation(
            self.device, j_density, k, self.per_sample_time, self.int_time
        )
        if self.use_reference_device:
            ref_log = self.device_simulation(
                self.reference_device,
                j_density,
                self.Ku,  # use non-vcma control
                self.per_sample_time,
                self.int_time,
            )
            return base_log, ref_log
        return base_log

    def step(self, action: np.ndarray):
        self.prev_V = self.V
        j_exponent, self.V = self.continuous2real(action)
        # if the j_exponent is close to the offset, set it to 0
        if abs(abs(j_exponent) - self.j_log10_offset) < 0.05:
            j_exponent = 0
        if self.use_vcma:
            self.K_vcma = self.Ku * (1 + (self.V * DK))
        else:
            self.K_vcma = self.Ku
            self.V = 0.0

        sgn = 1 if j_exponent >= 0 else -1  # treat 0 as positive
        self.j = (
            sgn * np.power(10, np.abs(j_exponent) + self.j_log10_offset)
            if j_exponent != 0
            else 0
        )

        self.prev_exponent = j_exponent
        self.prev_j = self.j
        self.energy_tracker.add_amplitude(
            self.j, self.energy_tracker.iterations * self.per_sample_time * 1e9
        )
        done, truncated = False, False
        obs, normed_obs = self.compute_observation(
            self.j, j_exponent=j_exponent, v=self.V, k=self.K_vcma
        )
        achieved = None

        if self.use_vcma:
            if self.use_small_obs_space:
                _, mz, _, _, _ = obs  # 5 elements with voltage
            else:
                _, mx, my, mz, _, _, _, _, _ = obs  # 9 elements with voltage
        else:
            if self.use_small_obs_space:
                (
                    _,
                    mz,
                    _,
                    _,
                ) = obs  # 4 elements without voltage
            else:
                _, mx, my, mz, _, _, _, _ = obs  # 8 elements without voltage
        achieved = mz
        dV = self.V - self.prev_V if self.use_vcma else 0

        energy_penalty = -self.reward_weights.energy_penalty * (np.abs(j_exponent))
        if self.use_vcma:
            energy_penalty -= self.reward_weights.energy_penalty * (dV**2)

        done, truncated, terminal_reward, mz_final = self.terminal_condition()

        distance_to_target = abs(mz - self.target_condition.z)
        alignment_penalty = (
            -self.reward_weights.alignment_penalty * distance_to_target**2
        )

        prev_distance = abs(self.prev_mz - mz)
        progress = prev_distance - distance_to_target
        progress_reward = self.reward_weights.progress_reward * np.tanh(progress * 10)
        momentum_reward = 0
        # if distance_to_target > self.success_threshold:
        #     mult = -1 if self.device_type == "STT" else 1
        #     needed_direction = np.sign(self.target_condition.z)
        #     current_direction = np.sign(j_exponent)
        #     momentum_reward = self.reward_weights.momentum_reward * mult * (needed_direction * current_direction)

        self.prev_mz = mz
        reward = (
            energy_penalty
            + terminal_reward
            + alignment_penalty
            + momentum_reward
            + progress_reward
        )

        self.is_success = done and not truncated
        reward = float(reward)
        ret_obs = {
            "observation": normed_obs,
            "achieved_goal": np.asarray([achieved], dtype=np.float32),
            "desired_goal": np.asarray([self.target_condition.z], dtype=np.float32),
        }
        reward_components = {
            "terminal_reward": terminal_reward,
            "energy_penalty": energy_penalty,
            "alignment_penalty": alignment_penalty,
            # "switching_direction_reward": switching_direction_reward,
            "progress_reward": progress_reward,
            "momentum_reward": momentum_reward,
        }
        extra_info = {
            "current_density": (
                float(self.j[0])
                if isinstance(self.j, (np.ndarray, list))
                else float(self.j)
            ),
            "abs(j)": (np.abs(self.j).squeeze()),
            "j_exponent": self.j_log10_offset * np.sign(j_exponent) + j_exponent,
            "sgn(j) - sgn(mz)": np.sign(self.j) - np.sign(mz),
            "mz_final": mz_final,
            "target_diff": abs(achieved - self.target_condition.z),
            **reward_components,
        }

        if self.use_vcma:
            extra_info["abs(V)"] = np.abs(self.V).squeeze()
            extra_info["V"] = self.V.squeeze()
            extra_info["K_vcma"] = self.K_vcma
            extra_info["dK"] = self.K_vcma - self.Ku

        if not self.dry:
            try:
                wandb.log(extra_info)
            except Exception:
                ...
        self.render()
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

    def _run_eval_simulation(self, baseline_k: float, relax_time: float = 1.5e-9):
        log = self.device_simulation(
            self.device,
            0,
            baseline_k,
            per_sample_time=relax_time,
            int_time=self.int_time,
        )
        eval_log_reference = None
        if self.use_reference_device:
            ref_log = self.device_simulation(
                self.reference_device,
                0,
                baseline_k,
                per_sample_time=relax_time,
                int_time=self.int_time,
            )
            eval_log_reference = ref_log["layer_0_mz"]
        eval_log = log["layer_0_mz"]
        eval_log_time = np.asarray(log["time"]) * 1e9
        return eval_log, eval_log_time, eval_log_reference

    def terminal_condition_eval(self) -> tuple[bool, bool, float, float]:
        """
        This function relaxes the magnetisation with the 0 controls for a period of time
        and checks if the magnetisation is close to the target.
        No inputs are used, i.e. j = 0, V = 0

        Returns:
            done: bool
            truncated: bool
            reward: float
            mz_final: float
        """
        done, truncated = False, False
        reward = 0
        if self.energy_tracker.iterations < self.max_steps:
            return False, False, 0, None
        eval_log, eval_log_time, eval_log_reference = self._run_eval_simulation(
            self.Ku, relax_time=1.5e-9
        )
        self.eval_log = eval_log
        self.eval_log_time = eval_log_time
        self.eval_log_reference = eval_log_reference
        mz_final = np.mean(eval_log[-100:])
        # print(f"mz_final: {mz_final}")
        if np.abs(mz_final - self.target_condition.z) <= self.success_threshold:
            done = True
            reward = self.reward_weights.win_reward
        else:
            done = True
            truncated = True
            reward = self.reward_weights.loss_reward  # is negative
        return done, truncated, reward, mz_final

    def terminal_condition_shortened(self) -> tuple[bool, bool, float, float]:
        # if we have not reached the consecutive_success_threshold, we have nothing to check
        if self.energy_tracker.iterations < (self.consecutive_success_threshold * 1.5):
            return False, False, 0, None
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

        # if we have aligned consecutively, let's check if the magnetisation is stable
        if is_target_reached:
            done = True
            # default
            reward = self.reward_weights.win_reward

            saved_mag = self.device.getLayerMagnetisation("layer_0")
            saved_mag_ref = (
                self.reference_device.getLayerMagnetisation("layer_0")
                if self.use_reference_device
                else None
            )
            eval_log, eval_log_time, eval_log_reference = self._run_eval_simulation(
                self.Ku, relax_time=1.5e-9
            )
            self.eval_log = eval_log
            self.eval_log_time = eval_log_time
            self.eval_log_reference = eval_log_reference
            mz_final = np.mean(eval_log[-100:])
            # remember to restore the magnetisation and the anisotropy driver
            self.device.setLayerAnisotropyDriver("layer_0", constantDriver(self.K_vcma))
            self.device.setLayerMagnetisation("layer_0", saved_mag)
            if self.use_reference_device:
                self.reference_device.setLayerMagnetisation("layer_0", saved_mag_ref)
                self.reference_device.setLayerAnisotropyDriver(
                    "layer_0", constantDriver(self.Ku)
                )

            # adjust the reward if the MZ is not stable
            if np.abs(mz_final - self.target_condition.z) <= self.success_threshold:
                done = True
                reward = self.reward_weights.win_reward
                return done, truncated, reward, mz_final
            # try other conditions, we're not to assign the + reward here
        if self.energy_tracker.iterations < self.max_steps:
            return False, False, 0, None
        done = True
        truncated = True
        reward = self.reward_weights.loss_reward  # is negative
        return done, truncated, reward, None

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def get_observations(self, log: dict, j_exponent: float, v: float, k: float):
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
        obs, normed_obs = None, None
        if self.use_small_obs_space:
            obs = [self.target_condition.z, mz, dmz, j_exponent]
            normed_obs = [
                normalise_observation_unit(
                    self.target_condition.z, "target", self.observation_bounds
                ),
                normalise_observation_unit(mz, "mz", self.observation_bounds),
                normalise_observation_unit(dmz, "dmz", self.observation_bounds),
                normalise_observation_unit(j_exponent, "j", self.observation_bounds),
            ]
        else:
            obs = [self.target_condition.z, mx, my, mz, dmx, dmy, dmz, j_exponent]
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
                normalise_observation_unit(j_exponent, "j", self.observation_bounds),
            ]
        if self.use_vcma:
            obs.append(v)
            normed_obs.append(
                normalise_observation_unit(v, "V", self.observation_bounds)
            )

        normed_obs = np.asarray(normed_obs, dtype=np.float32)
        obs = np.asarray(obs, dtype=np.float32)
        return obs, normed_obs

    def compute_observation(self, j: float, j_exponent: float, v: float, k: float):
        if isinstance(j, (np.ndarray, list)):
            j = j[0]
        if isinstance(v, (np.ndarray, list)):
            v = v[0]
        if self.use_reference_device:
            log, ref_log = self.run_simulation(j, k)
            ref_mx, ref_my, ref_mz = (
                ref_log["layer_0_mx"],
                ref_log["layer_0_my"],
                ref_log["layer_0_mz"],
            )
            last_n = 100
            ref_mx, ref_my, ref_mz = (
                np.asarray(ref_mx)[-last_n:].mean(),
                np.asarray(ref_my)[-last_n:].mean(),
                np.asarray(ref_mz)[-last_n:].mean(),
            )
            self.reference_tracker.add_observation(ref_mx, ref_my, ref_mz, self.Ku, 0)
        else:
            log = self.run_simulation(j, k)
        return self.get_observations(log, j_exponent=j_exponent, v=v, k=k)

    def render(self, mode="human"):
        if self.is_success and not self.dry:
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
            if hasattr(self, "eval_log"):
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

            # Add third axis for V values (only if VCMA is used)
            if self.use_vcma:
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
                if hasattr(self, "eval_log_reference"):
                    ref_mz_list.extend(self.eval_log_reference)
                    # we need to add the last ref_tm to the eval_log_time
                    eval_log_corrected = self.eval_log_time + ref_tm[-1]
                    ref_tm.extend(eval_log_corrected.tolist())
                ref_mz_list = np.asarray(ref_mz_list)

                mz_diff = ref_mz_list - mz_list
                # Use ref_tm here instead of tm
                ax2.plot(ref_tm, ref_mz_list, "-", color="crimson", linewidth=2)
                ax2.plot(
                    ref_tm, mz_diff, "-", color="blue", linewidth=2, label="mz_diff"
                )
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
            # try:
            #     fig.close()
            # except:
            #     pass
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
        self.j = np.power(10, self.j_log10_offset)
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
        self.device = self.create_device(self.Ms, self.Ku, self.tfm)
        if self.use_reference_device:
            self.reference_device = self.create_device(self.Ms, self.Ku, self.tfm)
            self.reference_tracker = ObservationTrackerVector()
            self.reference_tracker.reset()

        self.K_vcma = self.Ku
        if self.use_vcma:
            self.K_vcma = self.Ku * (1 + self.V * DK)

        self.init_condition, self.target_condition = (
            self.conditions.randomize_start_target_conditions(rng=self.np_random)
        )
        dev_condition_set: CVector = self.init_condition
        self.device.setLayerMagnetisation("layer_0", dev_condition_set)
        self.device.runSimulation(5e-9, self.int_time, self.int_time)

        if self.use_reference_device:
            # repeat the same initial condition for the reference device
            self.reference_device.setLayerMagnetisation("layer_0", dev_condition_set)
            self.reference_device.runSimulation(5e-9, self.int_time, self.int_time)

        obs, normed_obs = self.compute_observation(
            self.j, j_exponent=self.j_log10_offset, v=self.V, k=self.K_vcma
        )
        achieved = None

        if self.use_vcma:
            if self.use_small_obs_space:
                _, mz, _, _, _ = obs  # 5 elements with voltage
            else:
                _, mx, my, mz, _, _, _, _, _ = obs  # 9 elements with voltage
        else:
            if self.use_small_obs_space:
                (
                    _,
                    mz,
                    _,
                    _,
                ) = obs  # 4 elements without voltage
            else:
                _, mx, my, mz, _, _, _, _ = obs  # 8 elements without voltage
        achieved = mz

        return {
            "observation": normed_obs,
            "achieved_goal": np.asarray([achieved], dtype=np.float32),
            "desired_goal": np.asarray([self.target_condition.z], dtype=np.float32),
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
            return self.reward_weights.switching_direction_reward * direction_alignment
        return 0

    def compute_switching_progress_reward(self, mz: float, prev_mz: float) -> float:
        """Reward for making progress toward the target"""
        target_mz = self.target_condition.z

        # Calculate distances before and after
        prev_distance = abs(prev_mz - target_mz)
        current_distance = abs(mz - target_mz)

        # Reward reduction in distance to target
        progress = prev_distance - current_distance
        progress_ = np.clip(progress * 5e6, -3, 3)
        return self.reward_weights.momentum_reward * progress_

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
