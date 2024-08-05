from typing import Any, Literal

import gym
import numpy as np
from cmtj import *
from cmtj.utils import FieldScan
from utils.env_utils import normalise_observation

import wandb

PARALLEL_CONDITION = CVector(1, 1e-4, 0)
ANTIPARALLEL_CONDITION = CVector(-1, 1e-4, 0)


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
            thickness=1.0e-9 + +np.random.uniform(0, 1.2) * 1e-9,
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
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    j1.clearLog()
    return j1


class Multibit(gym.Env):

    def __init__(
        self,
        max_steps: int,
        eps: float = 0.1,
        int_time: float = 1e-12,
        sim_time: float = 20e-9,
        num_layers: int = 3,
        success_rate_threshold: float = 0.9,
        pulse_mode: Literal["step", "gaussian"] = "step",
        debug: bool = False,
    ):
        self.max_steps = max_steps
        self.int_time = int_time
        self.sim_time = sim_time
        self.num_layers = num_layers
        self.eps = eps
        self.counter = 0
        self.device = None
        self.success_rate_threshold = success_rate_threshold
        assert self.num_layers > 0, "Number of layers must be greater than 0"
        self.debug = debug
        self.device_bounds = {
            "K": {"min": 600e3, "max": 1200e3},
            "Ms": {"min": 0.75, "max": 0.95},
        }
        cmax = 8e13

        self.control_bounds = {}
        self.pulse_mode = pulse_mode
        for i in range(self.num_layers):
            self.control_bounds[f"j_{i}"] = {"min": -cmax, "max": cmax}
            if pulse_mode == "step":
                self.control_bounds[f"dt_{i}"] = {"min": 0, "max": self.sim_time}
            elif pulse_mode == "gaussian":
                self.control_bounds[f"dt_{i}"] = {"min": 0, "max": 0.1e-9}
            else:
                raise ValueError(
                    f"Pulse mode must be either 'step' or 'gaussian' Found: {pulse_mode}"
                )
        # TODO check on the dt vs sim time
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )
        self.observation_bounds = {
            "target": {"min": 0, "max": (2**self.num_layers) - 1},
            "relax_ratio": {"min": 0, "max": 1},
        }
        # the order makes a difference
        # for i in range(self.num_layers):
        # self.observation_bounds[f"mz_{i}"] = {"min": -1, "max": 1}
        for i in range(self.num_layers):
            self.observation_bounds[f"error_mz_{i}"] = {"min": 0, "max": 1}
        for i in range(self.num_layers):
            self.observation_bounds[f"j_{i}"] = {"min": -cmax, "max": cmax}

        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.observation_bounds),), dtype=np.float32
        )
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=0,
                    high=2**self.num_layers - 1,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=0,
                    high=2**self.num_layers - 1,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

    def continuous2real(self, action: np.ndarray) -> np.ndarray:
        jreal, dtreal = [], []
        action_01 = (action + 1) / 2
        for i in range(self.num_layers):
            jaction_a = action_01[2 * i]
            dtaction_a = action_01[2 * i + 1]
            jreal.append(
                jaction_a
                * (
                    self.control_bounds[f"j_{i}"]["max"]
                    - self.control_bounds[f"j_{i}"]["min"]
                )
                + self.control_bounds[f"j_{i}"]["min"]
            )
            dtreal.append(
                dtaction_a
                * (
                    self.control_bounds[f"dt_{i}"]["max"]
                    - self.control_bounds[f"dt_{i}"]["min"]
                )
                + self.control_bounds[f"dt_{i}"]["min"]
            )
        return jreal, dtreal

    def bit_decoder(self, input_bit, target_bit):
        """
        :param input_bit -- a vector of mz values
        :param target_bit -- a vector of target values
        """
        # bitwise and operation
        input_bit = np.heaviside(input_bit, 0).astype(int)  # convert to binary
        # convert input bit to binary
        input_bit = int("".join([str(i) for i in input_bit]), 2)
        if isinstance(target_bit, list):
            target_bit = int("".join([str(i) for i in target_bit]), 2)
        # for now we do xor loss
        return input_bit ^ target_bit

    def run_simulation(self, reset_init_condition=False):
        self.device.clearLog()
        if (
            reset_init_condition
        ):  # can be turned off if we want more realistic simulations
            for i in range(self.num_layers):
                self.device.setLayerMagnetisation(f"layer_{i}", self.init_condition)
        for i in range(self.num_layers):
            if self.dt[i] == 0:
                continue
            if self.pulse_mode == "step":
                self.device.setLayerCurrentDriver(
                    f"layer_{i}",
                    ScalarDriver.getStepDriver(
                        0, self.j[i], 0, min(self.dt[i], self.sim_time)
                    ),
                )
            elif self.pulse_mode == "gaussian":
                self.device.setLayerCurrentDriver(
                    f"layer_{i}",
                    ScalarDriver.getGaussianImpulseDriver(
                        0, self.j[i], 1e-9, self.dt[i]
                    ),
                )

        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)
        return self.device.getLog()

    def step(self, action: Any) -> tuple[Any, float, bool, dict]:
        self.j, self.dt = self.continuous2real(action)
        _, normed_obs, mz_vals, relaxation_time_ratio = self.compute_observation(
            return_params=True
        )
        mz_bit = np.heaviside(mz_vals, 0).astype(int)
        mz_bit_num = int("".join([str(i) for i in mz_bit]), 2)
        target_bit = np.asarray(
            [
                int(i)
                for i in bin(self.sequence[self.counter])[2:].zfill(self.num_layers)
            ]
        )

        mz_bit_resolution_error = (
            np.abs(target_bit - ((mz_vals + 1) / 2)).sum() / self.num_layers
        )
        error = self.bit_decoder(mz_vals, self.sequence[self.counter])
        sequence_diff = sum([int(i) for i in bin(error)[2:]]) / self.num_layers
        # penalise for the intergral of the current density
        # j * dt
        action_mag_ratio = 0
        for i in range(self.num_layers):
            j_n = (action[2 * i] + 1) / 2  # 0 - 1
            dt_n = (action[2 * i + 1] + 1) / 2  # 0 - 1
            action_mag_ratio += j_n * dt_n
        action_mag_ratio /= self.num_layers
        extra_info = {
            "step_mean_mz": sum(mz_vals),
            "step_sequence_diff": sequence_diff,
            "step_relaxation_time_ratio": relaxation_time_ratio.mean(),
            "step_action_mag_ratio": action_mag_ratio,
            "step_bit_resolution": mz_bit_resolution_error,
        }
        if self.debug:
            extra_info["mz_vals"] = mz_vals
            extra_info["error"] = error
            extra_info["current_target"] = self.sequence[self.counter]
            extra_info["next_target"] = self.sequence[self.counter + 1]
        try:
            wandb.log(extra_info)
        except Exception:
            ...

        reward = (
            -20 * sequence_diff
            - 5 * mz_bit_resolution_error
            - 5 * action_mag_ratio
            - 3 * (1 - relaxation_time_ratio.mean())
        )

        if sequence_diff < 0.01:
            self.success_rate += 1
        obs = {
            "observation": normed_obs,
            "achieved_goal": np.array([mz_bit_num]),
            "desired_goal": np.array([self.sequence[self.counter]]),
        }
        # increase AFTER sourcing the sequence target
        self.counter += 1
        done, truncated = False, False
        is_success = False
        if self.counter > self.max_steps:
            # success can be defined as the success rate being above e.g. 90%
            is_success = (
                self.success_rate / self.counter
            ) > self.success_rate_threshold
            done = True
            truncated = False
            # throw in a bonus for success
            # if is_success:
            reward += 100 * (self.success_rate / self.counter)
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
        all_mz_states, all_relaxation_times = [], []
        for i in range(self.num_layers):
            mz = log[f"layer_{i}_mz"]
            # take 1 k steps ~1ns to compute the mean magnetisation
            mean_mz = np.mean(mz[-1000:])
            # assume the relaxation time is the time it takes for the magnetisation to reach 90% of the final value
            if mean_mz > 0:
                relaxation_time = np.argmax(mz > 0.9 * mean_mz) * self.int_time
            else:
                relaxation_time = np.argmax(mz < 0.9 * mean_mz) * self.int_time
            relaxation_time_ratio = relaxation_time / self.sim_time
            all_mz_states.append(mean_mz)
            all_relaxation_times.append(relaxation_time_ratio)

        all_mz_states = np.array(all_mz_states)
        all_relaxation_times = np.array(all_relaxation_times)
        error = self.bit_decoder(
            all_mz_states, self.sequence[self.counter]
        )  # current target
        _ = [int(i) for i in bin(error)[2:].zfill(self.num_layers)]
        sequence_list = np.asarray(
            [
                int(i)
                for i in bin(self.sequence[self.counter])[2:].zfill(self.num_layers)
            ]
        )
        all_diffs = np.abs((all_mz_states + 1) / 2 - sequence_list)
        obs = np.array(
            [
                self.sequence[self.counter + 1],  # next target
                all_relaxation_times.sum() / self.num_layers,
                # *all_mz_states,
                *all_diffs,
                # *bitwise_error,
                *self.j,
            ]
        )
        normed_obs = normalise_observation(obs, self.observation_bounds)
        if return_params:
            return obs, normed_obs, all_mz_states, all_relaxation_times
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
        self.sequence = np.random.choice(
            np.arange(0, 2**self.num_layers), size=(self.max_steps + 2)
        )

        self.j, self.dt = np.zeros(self.num_layers), np.zeros(self.num_layers)
        self.Ms_list, self.K_list = [], []
        for _ in range(self.num_layers):
            self.Ms_list.append(
                self.np_random.uniform(
                    self.device_bounds["Ms"]["min"], self.device_bounds["Ms"]["max"]
                )
            )
            self.K_list.append(
                self.np_random.uniform(
                    self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
                )
            )
        self.device = create_n_layer_device(self.Ms_list, self.K_list)
        for i in range(self.num_layers):
            self.init_condition = (
                PARALLEL_CONDITION
                if self.np_random.random() < 0.5
                else ANTIPARALLEL_CONDITION
            )
            self.device.setLayerMagnetisation(f"layer_{i}", self.init_condition)
        return {
            "observation": self.compute_observation(),
            "achieved_goal": np.array([0]),
            "desired_goal": np.array([self.sequence[self.counter]]),
        }
