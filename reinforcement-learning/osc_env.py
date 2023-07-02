from cmtj import CVector, Junction, ScalarDriver, AxialDriver, Layer, Reference

from cmtj.stack import SeriesStack
from cmtj.utils import FieldScan
from typing import Tuple, Union
from scipy.fft import fft, fftfreq
import numpy as np
import gym
"""
Actions: 
- 0: do nothing (default -- not used)
- 1: increase coupling strength, 
- 2: decrase coupling strength, 
- 3: increase external field,
- 4: decrease external field
- 5: increase current density
- 6: decrease current density
"""


class ActionSpace:
    INCREASE_COUPLING = 0
    DECREASE_COUPLING = 1
    INCREASE_FIELD = 2
    DECREASE_FIELD = 3
    INCREASE_CURRENT = 4
    DECREASE_CURRENT = 5
    DCT = {
        0: "INCREASE_COUPLING",
        1: "DECREASE_COUPLING",
        2: "INCREASE_FIELD",
        3: "DECREASE_FIELD",
        4: "INCREASE_CURRENT",
        5: "DECREASE_CURRENT"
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
    'Ku1': 312791.10180564417,
    'Ku2': 6353651.15193675,
    'Ms1': 0.9221300744291164,
    'Ms2': 1.210681812625111
}
opt_params2 = {
    'Ku1': 312790.99780723354,
    'Ku2': 6353651.226981871,
    'Ms1': 1.0161865460682378,
    'Ms2': 1.0155782937597275
}


N = 100
Ms1_range = np.concatenate(
    (np.linspace(0.9, opt_params["Ms1"],
                 N), np.linspace(opt_params["Ms1"] + 0.01, 0.98
                 , N)))
Ku1_range = np.concatenate(
    (np.linspace(0.18e6, opt_params["Ku1"],
                 N), np.linspace(opt_params["Ku1"] + 0.05e6, 1.3e6, N)))

ANGLE_DISC = 10
COUPLING_DISC = 50
CURRENT_DISC = 50
FIELD_DISC = 50
FREQ_DISC = 40
PHASE_DISC = 60
MAX_FREQ = 20e9
MIN_FREQ = 0.1e9
FFT_DISC = 50
control_params = {
    "fft_ampl": {
        "min": 0,
        "max": 1,
        "disc": FFT_DISC
    },
    "fdiff": {
        "min": 0,
        "max": 10,
        "disc": FREQ_DISC
    },
    "phase": {
        "min": 0,
        "max": 2 * np.pi,
        "disc": PHASE_DISC
    },
    "frequency": {
        "min": MIN_FREQ,
        "max": MAX_FREQ,
        "disc": FREQ_DISC
    },
    "angle": {
        "min": 0,
        "max": 360,
        "disc": ANGLE_DISC
    },
    "coupling": {
        "min": -0.15,
        "max": 0.15,
        "disc": COUPLING_DISC
    },
    "current": {
        "min": 3e10,  # e10
        "max": 4e10,
        "disc": CURRENT_DISC
    },
    "field": {
        "min": 150e3,
        "max": 350e3,
        "disc": FIELD_DISC
    }
}


def create_bins(params: dict) -> dict:
    for k, v in params.items():
        params[k]["bins"] = np.linspace(v["min"],
                                        v["max"],
                                        v["disc"],
                                        endpoint=True)
        # enter increase value
        params[k]["inc"] = np.abs(params[k]["bins"][1] - params[k]["bins"][0])
    return params


def create_junction(Ms1, Ms2, Ku1, Ku2):
    # create junction
    damping = 1e-3
    thickness = 1.8e-9
    SLP = 0.69
    beta = np.sqrt(SLP)
    spin_polarisation = 1.
    r = 150e-9
    surf = r * r * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    ### Create MTJ ###
    l1 = Layer.createSTTLayer("free",
                              mag=CVector(0.1, 0.1, .9),
                              anis=CVector(0., 0.0, 1.),
                              Ms=Ms1,
                              thickness=thickness,
                              cellSurface=surf,
                              demagTensor=demag,
                              damping=damping,
                              SlonczewskiSpacerLayerParameter=SLP,
                              beta=beta,
                              spinPolarisation=spin_polarisation)

    # we use pinning layers for the bottom layer
    l2 = Layer.createSTTLayer("bottom",
                              mag=CVector(1., 0.0, 0.),
                              anis=CVector(1., 0., 0.0),
                              Ms=Ms2,
                              thickness=thickness,
                              cellSurface=surf,
                              demagTensor=demag,
                              damping=damping,
                              SlonczewskiSpacerLayerParameter=SLP,
                              beta=beta,
                              spinPolarisation=spin_polarisation)

    l1.setReferenceLayer(
        Reference.top
    )  # l1 references the top layer, l1+1 = bottom as array goes right

    l2.setReferenceLayer(CVector(0, 0, 0))
    j1 = Junction([l1, l2], 100, 200)
    j1.setLayerAlternativeSTT("all", True)
    j1.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j1.setLayerAnisotropyDriver("bottom", ScalarDriver.getConstantDriver(Ku2))
    return j1


class OscillatorEnv(gym.Env):
    def __init__(self,
                 int_time: float = 1e-13,
                 sim_time: float = 5e-9,
                 fdiff_eps: float = 1e-3,
                 max_steps: int = 300,
                 shape_reward: bool = True,
                 continuous_action: bool = False,
                 seed = 42,
                 fft_ratio = 0.1,
                 tau: int = 30,
                 encode: bool = False) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed=seed)
        self.sim_time = sim_time
        self.int_time = int_time
        self.start_time = fft_ratio * sim_time
        self.counter = 0
        self.max_steps = max_steps
        self.fdiff_eps = fdiff_eps
        self.hidden_state = {}
        self.shape_reward = shape_reward
        # digitized param
        self.params = create_bins(control_params)
        self.control_parameters = {
            "coupling": self.params["coupling"]["min"],
            "field": self.params["field"]["min"],
            "current": 0,
        }
        self.encode = encode
        self.stack: SeriesStack = None
        time_scale = np.arange(0, self.sim_time, self.int_time)
        tm_indx = np.argwhere((time_scale >= self.start_time)
                              & (time_scale <= self.sim_time)).ravel()
        self.freqs = fftfreq(len(tm_indx), d=self.int_time)
        self.indx = np.argwhere((self.freqs <= MAX_FREQ)
                                & (self.freqs >= MIN_FREQ)).ravel()
        self.finish_reward = 1000
        self.punish_reward = 1
        self.prev_shaping = None
        self.prev_fdiff = None
        self.observation_space = gym.spaces.Box(low=-np.inf,
                                                high=np.inf,
                                                shape=(8, ),
                                                dtype=np.float32)
        probs_left = np.exp(-np.arange(0, N) / tau) / np.sum(
                    np.exp(-np.arange(0, N) / tau)
                )
        probs_right = np.exp(np.arange(0, N) / tau) / np.sum(
                    np.exp(np.arange(0, N) / tau))
        self.probs = np.concatenate((probs_left, probs_right))
        self.probs = self.probs / np.sum(self.probs)
        self.continuous_action = continuous_action
        if not continuous_action:
            self.action_space = gym.spaces.Discrete(6)
        else:
            self.action_space = gym.spaces.Box(
                low=-1,
                high=1,
                shape=(3, ),
                dtype=np.float32)

    def reward_range(self):
        return (self.punish_reward, self.finish_reward)
    

    def unnormalise_action(self, action: np.ndarray) -> np.ndarray:
        return np.asarray([
            self.params["coupling"]["min"] +
            action[0] * self.params["coupling"]["inc"],
            self.params["field"]["min"] +
            action[1] * self.params["field"]["inc"],
            self.params["current"]["min"] +
            action[2] * self.params["current"]["inc"]
        ])

    def create(self, opt_params_loc) -> SeriesStack:
        j1 = create_junction(**opt_params)
        j2 = create_junction(**opt_params_loc)
        stack = SeriesStack([j1, j2])
        stack.setCouplingStrength(0)
        stack.setCoupledCurrentDriver(ScalarDriver.getConstantDriver(0))
        return stack

    def clip_params(self, params: dict) -> dict:
        for k, v in params.items():
            params[k] = np.clip(v, self.params[k]["min"],
                                self.params[k]["max"])
        return params

    def step(self, action: Union[np.ndarray, int]) -> Tuple[np.ndarray, float, 
                                                            bool , dict]:
        self.counter += 1
        action_magnitude = 1
        if self.continuous_action:
            # check if action is normalised
            assert np.logical_and(action >= -1, action <= 1).all()
            action_magnitude = np.power(action[1:] + 1, 2).sum()
            action = self.unnormalise_action(action)
            dc = action[0] - self.control_parameters["coupling"]
            dh = action[1] - self.control_parameters["field"]
            dj = action[2] - self.control_parameters["current"]
            self.control_parameters["coupling"] = action[0]
            self.control_parameters["field"] = action[1]
            self.control_parameters["current"] = action[2]
        else:
            dj, dh, dc = 0, 0, 0
            if action == ActionSpace.INCREASE_COUPLING:
                self.control_parameters["coupling"] += self.params["coupling"][
                    "inc"]
                dc = self.params["coupling"]["inc"]
            elif action == ActionSpace.DECREASE_COUPLING:
                self.control_parameters["coupling"] -= self.params["coupling"][
                    "inc"]
                dc = -self.params["coupling"]["inc"]
            elif action == ActionSpace.INCREASE_CURRENT:
                self.control_parameters["current"] += self.params["current"][
                    "inc"]
                dj = self.params["current"]["inc"]
            elif action == ActionSpace.DECREASE_CURRENT:
                self.control_parameters["current"] -= self.params["current"][
                    "inc"]
                dj = -self.params["current"]["inc"]
            elif action == ActionSpace.INCREASE_FIELD:
                self.control_parameters["field"] += self.params["field"]["inc"]
                dh = self.params["field"]["inc"]
            elif action == ActionSpace.DECREASE_FIELD:
                self.control_parameters["field"] -= self.params["field"]["inc"]
                dh = -self.params["field"]["inc"]
            else:
                raise ValueError(f"Action not defined: {action}")
            self.control_parameters = self.clip_params(self.control_parameters)


        self.control_parameters = {
            "coupling": 0,
            "current": 3e10,
            "field": 300e3
        }
        dj, dh, dc = 0, 0, 0
        self.stack.setCouplingStrength(self.control_parameters["coupling"])
        self.stack.setCoupledCurrentDriver(
            ScalarDriver.getConstantDriver(
                -self.control_parameters["current"]))
        H = FieldScan.angle2vector(theta=15,
                                   phi=90,
                                   amplitude=self.control_parameters["field"])
        self.stack.setExternalFieldDriver(
            AxialDriver(
                ScalarDriver.getConstantDriver(H.x),
                ScalarDriver.getConstantDriver(H.y),
                ScalarDriver.getConstantDriver(H.z),
            ))
        state, reward, done, truncated = self.simulate(dj, dh, dc, action_magnitude)
        return state, reward, done, {
            "coupling": self.control_parameters["coupling"],
            "current": self.control_parameters["current"],
            "field": self.control_parameters["field"],
            "fdiff": self.hidden_state["fdiff"],
            "is_success": done and not truncated,
            "TimeLimit.truncated": truncated
        }

    def simulate(self, dj, dh, dc, action_magnitude) -> Tuple[np.ndarray, float, bool, bool]:
        # reset the stack to preserve Markov assumption
        for junction_id in range(2):
            self.stack.setMagnetistation(
                junction_id, "free", CVector(0.1, 0.1, .9)
            )
            self.stack.setMagnetistation(
                junction_id, "bottom", CVector(1., 0, 0)
            )
        self.stack.clearLogs()
        self.stack.runSimulation(
            self.sim_time,
            self.int_time,
            self.int_time,
        )
        feature = self.compute_features(dj, dh, dc)
        fdiff = feature[-1]
        reward = 0

        if self.shape_reward:
            shaping = -self.punish_reward - np.sqrt(np.clip(fdiff, 0, 10))
            shaping *= 1
            if self.prev_shaping is not None:
                reward = shaping - self.prev_shaping
            self.prev_shaping = shaping
        else:
            reward = -self.punish_reward
        done, truncated = False, False
        f1 = self.hidden_state["f1"]
        f2 = self.hidden_state["f2"]
        if f1 < self.fdiff_eps and f2 < self.fdiff_eps:
            reward = -10*self.punish_reward
        if fdiff <= self.fdiff_eps:
            if f1 > self.fdiff_eps and f2 > self.fdiff_eps:
                reward = self.finish_reward
            else:
                reward = -self.finish_reward
            done = True
        if self.counter >= self.max_steps:
            reward = -self.finish_reward
            truncated = True
            done = True
        
        return self.encode_state(feature), reward, done, truncated

    def encode_state(self, observation) -> np.ndarray:
        """State of the environment is the angle of the free layer"""
        # digitize fourier transform
        if self.encode:
            obs = np.digitize(observation, self.params["fft_ampl"]["bins"])
            return obs.squeeze()
        return observation.astype(np.float32).squeeze()

    def compute_features(self, dj, dh, dc) -> np.ndarray:
        log1 = self.stack.getLog(0)
        log2 = self.stack.getLog(1)
        # compute frequency difference
        tm = np.asarray(log1['time'])

        tm_indx = np.argwhere((tm >= self.start_time)
                              & (tm <= self.sim_time)).ravel()

        R1 = np.asarray(log1["R_free_bottom"])[tm_indx]
        R2 = np.asarray(log2["R_free_bottom"])[tm_indx]
        amp1 = fft(R1)
        amp2 = fft(R2)

        fR1 = amp1[self.indx]
        fR2 = amp2[self.indx]
        idxfmax1 = np.argmax(np.abs(fR1))
        idxfmax2 = np.argmax(np.abs(fR2))
        fmax1 = self.freqs[idxfmax1]
        fmax2 = self.freqs[idxfmax2]

        fdiff = ((fmax1 - fmax2) / 1e9)**2
        der_fdiff = 0
        if self.prev_fdiff is not None:
            der_fdiff = fdiff - self.prev_fdiff
        self.prev_fdiff = fdiff
        self.hidden_state["fdiff"] = fdiff

        # compute the derivatves of f/dj and f/dH
        df1 = (fmax1 - self.hidden_state["f1"])
        df2 = (fmax2 - self.hidden_state["f2"])
        if dj > 0:
            dfdj = der_fdiff/ dj
        else:
            dfdj = 0
        if dh > 0:
            dfdh = der_fdiff / dh
        else:
            dfdh = 0
        if dc > 0:
            dfdc = der_fdiff / dc
        else:
            dfdc = 0
        # update hidden state
        self.hidden_state["f1"] = fmax1
        self.hidden_state["f2"] = fmax2

        # rmix = np.abs(fR1 * fR2)
        # normalise
        # rmix = rmix / np.max(rmix)
        return np.asarray([dfdj, dfdh, dfdc, df1, df2,
             fmax1 / 1e9, fmax2 / 1e9,
            fdiff
        ],
                          dtype=np.float32).squeeze()


    def seed(self, seed=None):
        return self.reset(seed=seed)

    def reset(self, seed=None, options=None) -> np.ndarray:
        super().reset(seed=seed, options=options)
        self.rng = np.random.default_rng(seed=seed)
        self.counter = 0
        Msample = self.rng.choice(Ms1_range, p=self.probs)
        Ksample = self.rng.choice(Ku1_range, p=self.probs)
        opt_params2["Ms1"] = Msample
        opt_params2["Ku1"] = Ksample


        self.stack = self.create(opt_params2)
        self.control_parameters = {
            "coupling": 0.,
            "field": self.params["field"]["min"],
            "current": self.params["current"]["min"],
        }

        self.hidden_state = {
            "f1": 0,
            "f2": 0,
        }
        state, _, _, _ = self.simulate(0, 0, 0, 0)
        info = {
            "coupling": self.control_parameters["coupling"],
            "current": self.control_parameters["current"],
            "field": self.control_parameters["field"],
            "fdiff": self.hidden_state["fdiff"],
        }
        return state


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = OscillatorEnv(int_time=1e-12, sim_time=10e-9)
    check_env(env, warn=True)
