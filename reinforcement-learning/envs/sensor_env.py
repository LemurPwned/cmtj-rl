import os
import pickle
from collections import deque
from typing import Dict, List

import gym
import numpy as np
from cmtj import AxialDriver, CVector, Junction, Layer, ScalarDriver
from cmtj.utils import FieldScan
from tqdm import tqdm
from utils.env_utils import normalise_observation


def create_sensor(Ms1, Ku1):
    damping = 0.1

    beta = 0.9
    spinPolarisation = 1.0

    surf = 15e-9 * 15e-9 * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]

    Kdir = CVector(0, 0.1, 1.0)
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
        SlonczewskiSpacerLayerParameter=1.0,
        spinPolarisation=spinPolarisation,
        beta=beta,
    )
    l1.setReferenceLayer(p)
    j1 = Junction([l1], 100, 200)
    j1.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j1.runSimulation(50e-9, 1e-12, 1e-12)
    return j1


class SensorEnv(gym.Env):

    def __init__(
        self,
        max_steps: int,
        min_resolution: int,
        int_time: float = 1e-12,
        sim_time: float = 20e-9,
        sample_time: float = 5e-9,
        failure_count: int = 3,
    ) -> None:
        if sample_time > sim_time:
            raise ValueError("sample_time must be less than sim_time")
        self.sample_time = sample_time
        self.max_steps = max_steps
        self.min_resolution = min_resolution
        self.int_time = int_time
        self.sim_time = sim_time
        self.failure_count = failure_count
        self.fail_queue = deque(maxlen=failure_count)

        self.np_random = None
        self.time = np.linspace(0, 50e-9, num=1000)
        Hmax = 130e3
        dH = 5e3
        self.Kmin = 50e3
        self.Kmax = 320e3
        self.device_bounds = {
            "K": {"min": self.Kmin, "max": self.Kmax},
        }
        self.target_bounds = {"H": (-Hmax, Hmax), "f": (0.1e9, 30e9), "dH": (10, 500)}
        self.observation_bounds = {
            "Hmean": {
                "min": -Hmax,
                "max": Hmax,
            },
            "dR": {
                "min": 0,
                "max": 100,
            },
            "ddR": {
                "min": -100,
                "max": 100,
            },
            "K": {
                "min": self.Kmin,
                "max": self.Kmax,
            },
        }
        self.varscale = 250e3
        self.control_bounds = {"dK": {"min": -self.varscale, "max": self.varscale}}

        self.Hspace, self.Hvecs = FieldScan.amplitude_scan(
            self.target_bounds["H"][0] - dH,
            self.target_bounds["H"][1] + dH,
            150,
            90,
            0.1,
        )
        self.best_H_resolution = np.median(np.diff(self.Hspace)) // 2
        self.K_indx = None
        obs_vector_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.observation_bounds),), dtype=np.float32
        )
        max_dR = 100
        self.observation_space = gym.spaces.Dict(
            {
                "observation": obs_vector_space,
                "achieved_goal": gym.spaces.Box(
                    low=0,
                    high=max_dR,
                    shape=(1,),
                    dtype=np.float32,
                ),
                "desired_goal": gym.spaces.Box(
                    low=0,
                    high=max_dR,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(len(self.control_bounds),), dtype=np.float32
        )

        self.transfer_curves = self.generate_transfer_curves()
        self.Krange = np.asarray(list(self.transfer_curves.keys()))
        self.counter = 0

    def generate_transfer_curves(self, force: bool = False):
        if not force and os.path.exists(".cache_transfer_curves.pkl"):
            return pickle.load(open(".cache_transfer_curves.pkl", "rb"))

        print("Generating transfer curves")
        transfer_curves = {}
        Ms = 0.8
        Kus = np.linspace(50e3, 300e3, 50)

        for Ku in tqdm(Kus):
            junction = create_sensor(Ms, Ku)
            Rs = []
            for H in self.Hvecs:
                junction.clearLog()
                junction.setLayerExternalFieldDriver(
                    "all",
                    AxialDriver(
                        ScalarDriver.getConstantDriver(H[0]),
                        ScalarDriver.getConstantDriver(H[1]),
                        ScalarDriver.getConstantDriver(H[2]),
                    ),
                )
                junction.runSimulation(self.sim_time, self.int_time, self.int_time)
                log = junction.getLog()
                Rs.append(np.mean(log["R"][-100:]))

            transfer_curves[Ku] = Rs
        pickle.dump(transfer_curves, open(".cache_transfer_curves.pkl", "wb"))
        return transfer_curves

    def run_simulation(self, const_field: bool = False):
        self.device.clearLog()
        # set the driver
        self.device.setLayerMagnetisation("free", CVector(0, 0.1, 0.9))
        self.device.setLayerAnisotropyDriver(
            "free", ScalarDriver.getConstantDriver(self.Kanis)
        )
        self.device.setLayerExternalFieldDriver(
            "all",
            AxialDriver(
                (
                    ScalarDriver.getSineDriver(
                        self.target_field,
                        self.target_amplitude,
                        self.target_frequency,
                        0,
                    )
                    if not const_field
                    else ScalarDriver.getConstantDriver(self.target_field)
                ),
                ScalarDriver.getConstantDriver(1e-3),
                ScalarDriver.getConstantDriver(1e-3),
            ),
        )
        self.device.runSimulation(self.sim_time, self.int_time, self.int_time)
        log = self.device.getLog()
        return log

    def step(self, action):
        # this already includes the variation
        self.Kanis = self.continuous2real(action)
        # these are now set for the simulation
        _, normed_obs, Hmean, dR = self.compute_observation(return_params=True)
        # compute rewards
        reward = 0

        # if there's a negative surplus, we're below the target resolution
        resolution_surplus = dR - self.min_resolution
        reward += 0.1 * resolution_surplus

        done, truncated = False, False
        self.counter += 1
        self.fail_queue.append(resolution_surplus < 0)
        if sum(self.fail_queue) == self.failure_count:
            done = True
            truncated = True
            reward -= 100
        elif self.counter >= self.max_steps:
            done = True
            truncated = False

        info = {
            "TimeLimit.truncated": truncated,
            "is_success": done and not truncated,
            "step": self.counter,
            "K": self.Kanis,
            "K0": self.K0,
            "dK": action * self.varscale,
        }
        return (
            {
                "observation": normed_obs,
                "achieved_goal": dR,
                "desired_goal": self.min_resolution,
            },
            reward,
            done,
            info,
        )

    def continuous2real(self, action):
        # action is a float between -1 and 1
        # map that to an index corresponding to a range of K values
        # the range of values depends on the current K value
        # the range is (K - 1e3, K + 1e3) given 1e3 varscale
        # don't allow the K value to go outside the range
        Kreal = np.clip((action * self.varscale) + self.K0, self.Kmin, self.Kmax)
        # K actual is the closest value we have in the transfer curve
        Kactual = min(self.transfer_curves.keys(), key=lambda x: abs(x - Kreal))
        return Kactual

    @property
    def get_transfer_curves(self):
        # closest index to the current K value
        Kindx = np.argmin(np.abs(self.Krange - self.Kanis))
        return np.asarray(self.transfer_curves[self.Krange[Kindx]])

    def locate_h_indx(self, R):
        Hindx = np.argmin(np.abs(self.get_transfer_curves - R))
        return Hindx

    def measure_resistance_values(self, log):
        signal = np.asarray(log["R"])
        time = np.asarray(log["time"])
        sample_indx = np.argwhere(time > self.sample_time)
        signal = signal[sample_indx]
        # these are direct R values
        mean_signal = np.mean(signal)
        # perform readout from current transfer_curve
        # find closest H value corresponding to the measured resistance
        Hmean_indx = self.locate_h_indx(mean_signal)
        Hmax_indx = min(Hmean_indx + 1, len(self.Hspace) - 1)
        Hmin_indx = max(Hmean_indx - 1, 0)
        Hmin = self.Hspace[Hmin_indx]
        Hmax = self.Hspace[Hmax_indx]
        Hmean = self.Hspace[Hmean_indx]
        dR = abs(
            self.get_transfer_curves[Hmax_indx] - self.get_transfer_curves[Hmean_indx]
        )
        return Hmin, Hmax, Hmean, dR

    def compute_observation(self, return_params: bool = False):
        log = self.run_simulation()
        _, _, Hmean, dR = self.measure_resistance_values(log)
        ddR = dR - self.prev_dR if hasattr(self, "prev_dR") else 0
        self.prev_dR = dR
        obs = np.array([Hmean, dR, ddR, self.Kanis], dtype=np.float32)
        normed_obs = normalise_observation(obs, self.observation_bounds)
        if return_params:
            return obs, normed_obs, Hmean, dR

        return obs, normed_obs

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0

        # generate the sensor device
        Kreal = self.np_random.uniform(
            self.device_bounds["K"]["min"], self.device_bounds["K"]["max"]
        )
        self.Ms = 0.8  # keep fixed for now
        self.K0 = self.Kanis = min(
            self.transfer_curves.keys(), key=lambda x: abs(x - Kreal)
        )
        self.device = create_sensor(self.Ms, self.Kanis)

        # generate target signal
        self.target_frequency = self.np_random.uniform(
            self.target_bounds["f"][0], self.target_bounds["f"][1]
        )
        self.target_field = self.np_random.uniform(
            self.target_bounds["H"][0], self.target_bounds["H"][1]
        )
        self.target_amplitude = self.np_random.uniform(
            self.target_bounds["dH"][0], self.target_bounds["dH"][1]
        )
        _, normed_obs = self.compute_observation()
        return {
            "observation": normed_obs,
            "achieved_goal": 0,
            "desired_goal": 0,
        }
