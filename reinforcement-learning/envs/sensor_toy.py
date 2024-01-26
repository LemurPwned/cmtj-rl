import gym
import numpy as np
from typing import List
from utils.env_utils import normalise_observation
import os

from typing import Dict
from cmtj import *
from cmtj.utils import FieldScan
from tqdm import tqdm
import numpy as np
import pickle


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
    return j1


class SensorToyEnv(gym.Env):
    def __init__(
        self,
        max_steps: int,
        min_resolution: int,
    ) -> None:
        self.max_steps = max_steps
        self.min_resolution = min_resolution
        Hmax = 130e3
        self.target_bounds = {"H": (-Hmax, Hmax), "f": (0.1e9, 30e9), "dH": (10, 500)}
        self.observation_bounds = {
            "Hmin": {
                "min": -Hmax,
                "max": Hmax,
            },
            "Hmax": {
                "min": -Hmax,
                "max": Hmax,
            },
            "Hmean": {
                "min": -Hmax,
                "max": Hmax,
            },
            "dR": {
                "min": 0,
                "max": 100,
            },
        }
        self.np_random = None
        self.time = np.linspace(0, 50e-9, num=1000)
        dH = 5e3

        self.Hspace, self.Hvecs = FieldScan.amplitude_scan(
            self.target_bounds["H"][0] - dH,
            self.target_bounds["H"][1] + dH,
            150,
            90,
            0.1,
        )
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
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        self.transfer_curves = self.generate_transfer_curves()
        self.Krange = list(self.transfer_curves.keys())
        print("Krange", len(self.Krange))
        self.counter = 0

    def generate_transfer_curves(self):
        if os.path.exists(".cache_transfer_curves.pkl"):
            return pickle.load(open(".cache_transfer_curves.pkl", "rb"))

        print("Generating transfer curves")
        transfer_curves = {}
        Ms = 0.8
        Kus = np.linspace(15, 3e5, 50)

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
                junction.runSimulation(20e-9, 1e-12, 1e-12)
                log = junction.getLog()
                Rs.append(np.mean(log["R"][-100:]))

            transfer_curves[Ku] = Rs
        pickle.dump(transfer_curves, open(".cache_transfer_curves.pkl", "wb"))
        return transfer_curves

    def step(self, action):
        self.K_indx = self.continuous2real(action)

        Hmin, Hmax, Hmean, dR = self.measure_resistance_values(self.target_signal)
        obs = np.array([Hmin, Hmax, Hmean, dR], dtype=np.float32)
        obs = normalise_observation(obs, self.observation_bounds)
        # compute rewards
        reward = 0
        dHmean = abs(Hmean - self.target_field)
        if dHmean < self.target_bounds["dH"][1]:
            reward -= 100
        elif dR < self.min_resolution:
            reward -= 100
        else:
            # max surplus is less than 100
            resolution_surplus = dR - self.min_resolution
            assert resolution_surplus >= 0
            dHmin = abs(Hmin - (self.target_amplitude - self.target_field))
            dHmax = abs(Hmax - (self.target_amplitude + self.target_field))
            # the smaller the difference the better
            reward += min(100 - dHmin, 10)
            reward += min(100 - dHmax, 10)
            reward += min(100 - dHmean, 10)
            reward += resolution_surplus

        done = False
        self.counter += 1
        if self.counter >= self.max_steps:
            done = True
        info = {
            # "is_success": lambda: dHmean < self.target_bounds["dH"][1]
            # and dR < self.min_resolution,
            "TimeLimit.truncated": self.counter >= self.max_steps,
            "step": self.counter,
        }
        return (
            {
                "observation": obs,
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
        return min(int((action + 1) * len(self.Krange) / 2), len(self.Krange) - 1)

    @property
    def get_transfer_curves(self):
        return self.transfer_curves[self.Krange[self.K_indx]]

    def locate_h_indx(self, H):
        return np.argmin(np.abs(self.Hspace - H))

    def measure_resistance_values(self, signal):
        max_signal = np.max(signal)
        min_signal = np.min(signal)
        mean_signal = np.mean(signal)
        # perform readout from current transfer_curve
        # find closest H value corresponding to the measured resistance
        Hmin_indx = self.locate_h_indx(min_signal)
        Hmax_indx = self.locate_h_indx(max_signal)
        Hmean_indx = self.locate_h_indx(mean_signal)
        Hmin = self.Hspace[Hmin_indx]
        Hmax = self.Hspace[Hmax_indx]
        Hmean = self.Hspace[Hmean_indx]
        Rmax = self.get_transfer_curves[Hmin_indx]
        Rmin = self.get_transfer_curves[Hmax_indx]
        return Hmin, Hmax, Hmean, Rmax - Rmin

    def compute_observation(self):
        Hmin, Hmax, Hmean, dR = self.measure_resistance_values(self.target_signal)
        obs = np.array([Hmin, Hmax, Hmean, dR], dtype=np.float32)
        obs = normalise_observation(obs, self.observation_bounds)
        return obs

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # reset the environment
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.counter = 0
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

        self.target_signal = self.target_field + self.target_amplitude * np.sin(
            2 * np.pi * self.target_frequency * self.time + 0
        )

        self.K_indx = self.np_random.integers(0, len(self.transfer_curves))
        return {
            "observation": self.compute_observation(),
            "achieved_goal": 0,
            "desired_goal": 0,
        }
