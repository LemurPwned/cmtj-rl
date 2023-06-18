from cmtj import *

from cmtj.stack import SeriesStack
from cmtj.utils import FieldScan
from typing import List, Tuple
from scipy.fft import fft, fftfreq
from tqdm import tqdm
from collections import defaultdict
import wandb
import numpy as np

wandb.init(project="Coupling-RL")
"""
Actions: 
- 0: do nothing
- 1: increase coupling strength, 
- 2: decrase coupling strength, 
- 3: increase external field,
- 4: decrease external field
- 5: increase current density
- 6: decrease current density
"""


class Action:
    NOP = 0
    INCREASE_COUPLING = 1
    DECREASE_COUPLING = 2
    INCREASE_FIELD = 3
    DECREASE_FIELD = 4
    INCREASE_CURRENT = 5
    DECREASE_CURRENT = 6
    DCT = {
        0: "NOP",
        1: "INCREASE_COUPLING",
        2: "DECREASE_COUPLING",
        3: "INCREASE_FIELD",
        4: "DECREASE_FIELD",
        5: "INCREASE_CURRENT",
        6: "DECREASE_CURRENT"
    }
    INV_DCT = {v: k for k, v in DCT.items()}

    @staticmethod
    def from_int(i: int) -> str:
        # return literal
        return Action.DCT[i]

    @staticmethod
    def to_int(s: str) -> int:
        # return literal
        return Action.INV_DCT[s]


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

Ms1_range = np.linspace(0.88, 1.15, 30)
Ku1_range = np.linspace(0.25, 0.6, 30) * 1e6

ANGLE_DISC = 10
COUPLING_DISC = 5
CURRENT_DISC = 5
FIELD_DISC = 5
FREQ_DISC = 50
PHASE_DISC = 60

control_params = {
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
        "min": 1,
        "max": 20,
        "disc": FREQ_DISC
    },
    "angle": {
        "min": 0,
        "max": 360,
        "disc": ANGLE_DISC
    },
    "coupling": {
        "min": -0.1,
        "max": 0.1,
        "disc": COUPLING_DISC
    },
    "current": {
        "min": 3e10,  # e10
        "max": 4e10,
        "disc": CURRENT_DISC
    },
    "field": {
        "min": 150e3,
        "max": 300e3,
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


class Environment:
    def __init__(self,
                 int_time: float = 1e-13,
                 sim_time: float = 5e-9,
                 reward_eps: float = 1e-3) -> None:
        self.rng = np.random.default_rng(42)
        self.sim_time = sim_time
        self.int_time = int_time
        self.start_time = 0.1 * sim_time
        self.reset_counter = 10
        self.diff_counter = self.reset_counter
        self.reward_eps = reward_eps
        self.current_reward = float("-inf")
        self.hidden_state = {}
        # digitized param
        self.params = create_bins(control_params)
        self.control_parameters = {
            "coupling": self.params["coupling"]["min"],
            "field": self.params["field"]["min"],
            "current": 0,
        }
        self.stack = self.create()

    def get_state_number(self) -> int:
        # compute number of all states
        params = 1  # fdiff
        params += len(self.params['frequency']["bins"]) * 2
        params += len(self.params['phase']["bins"]) * 2
        for v in ('coupling', 'current', 'field'):
            params += len(self.params[v]["bins"])
        return params

    def get_action_number(self) -> int:
        return 7

    def create(self) -> None:
        j1 = create_junction(**opt_params)
        Msample = self.rng.choice(Ms1_range)
        Ksample = self.rng.choice(Ku1_range)
        opt_params2["Ms1"] = Msample
        opt_params2["Ku1"] = Ksample

        j2 = create_junction(**opt_params2)
        stack = SeriesStack([j1, j2])
        stack.setCouplingStrength(0)
        stack.setCoupledCurrentDriver(ScalarDriver.getConstantDriver(0))
        return stack

    def clip_params(self, params: dict) -> dict:
        for k, v in params.items():
            params[k] = np.clip(v, self.params[k]["min"],
                                self.params[k]["max"])
        return params

    def step(self, action: int) -> float:
        if action == Action.NOP:
            ...
        elif action == Action.INCREASE_COUPLING:
            self.control_parameters["coupling"] += self.params["coupling"][
                "inc"]
        elif action == Action.DECREASE_COUPLING:
            self.control_parameters["coupling"] -= self.params["coupling"][
                "inc"]
        elif action == Action.INCREASE_CURRENT:
            self.control_parameters["current"] += self.params["current"]["inc"]
        elif action == Action.DECREASE_CURRENT:
            self.control_parameters["current"] -= self.params["current"]["inc"]
        elif action == Action.INCREASE_FIELD:
            self.control_parameters["field"] += self.params["field"]["inc"]
        elif action == Action.DECREASE_FIELD:
            self.control_parameters["field"] -= self.params["field"]["inc"]
        else:
            raise ValueError(f"Action not defined: {action}")
        self.control_parameters = self.clip_params(self.control_parameters)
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

        return self.simulate()

    def simulate(self):
        self.stack.clearLogs()
        self.stack.runSimulation(
            self.sim_time,
            self.int_time,
            self.int_time,
        )
        reward = self.get_reward()
        self.current_reward = reward
        if self.hidden_state["fdiff"] < self.reward_eps:
            self.diff_counter = max(self.diff_counter - 1, 0)
        else:
            self.diff_counter = self.reset_counter
        return self.encode_state(), reward

    def encode_state(self) -> Tuple[float, float, float, float]:
        """State of the environment is the angle of the free layer"""
        f1 = self.hidden_state["f1"]
        f2 = self.hidden_state["f2"]
        p1 = self.hidden_state["p1"]
        p2 = self.hidden_state["p2"]
        fdiff = self.hidden_state["fdiff"]

        fdiff = np.digitize(fdiff, self.params["frequency"]["bins"])
        p1 = np.digitize(p1, self.params["phase"]["bins"])
        p2 = np.digitize(p2, self.params["phase"]["bins"])

        f1 = np.digitize(f1, self.params["frequency"]["bins"])
        f2 = np.digitize(f2, self.params["frequency"]["bins"])
        c = np.digitize(self.control_parameters["coupling"],
                        self.params["coupling"]["bins"])
        h = np.digitize(self.control_parameters["field"],
                        self.params["field"]["bins"])
        cir = np.digitize(self.control_parameters["current"],
                          self.params["current"]["bins"])
        return (f1, f2, fdiff, p1, p2, c, h, cir)

        # return (f1, f2)

    def get_reward(self) -> float:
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

        freqs = fftfreq(len(amp1), d=self.int_time)
        indx = np.argwhere((freqs <= 30e9) & (freqs >= 0)).ravel()
        freqs = freqs[indx][1:]
        fR1 = amp1[indx][1:]
        fR2 = amp2[indx][1:]
        idxfmax1 = np.argmax(np.abs(fR1))
        idxfmax2 = np.argmax(np.abs(fR2))
        fmax1 = freqs[idxfmax1]
        fmax2 = freqs[idxfmax2]
        self.hidden_state["f1"] = fmax1 / 1e9
        self.hidden_state["f2"] = fmax2 / 1e9
        self.hidden_state["p1"] = np.angle(fR1[idxfmax1])
        self.hidden_state["p2"] = np.angle(fR2[idxfmax2])
        fdiff = np.abs(fmax1 - fmax2) / 1e9
        self.hidden_state["fdiff"] = fdiff
        reward = 1. / (fdiff + 1e-12)
        reward = np.log(reward)
        if fdiff < self.reward_eps:
            reward += 50
        return reward

    def is_done(self) -> bool:
        if self.diff_counter == 0:
            return True

        return False

    def reset(self, seed=None) -> None:
        self.stack = self.create()
        self.diff_counter = self.reset_counter
        self.control_parameters = {
            "coupling": self.params["coupling"]["min"],
            "field": self.params["field"]["min"],
            "current": 0,
        }
        return self.simulate()


class Controller:
    def __init__(
        self,
        env: Environment,
        policy_learner="qlearning",
    ) -> None:
        self.env = env
        self.actions = range(self.env.get_action_number())
        self.q = defaultdict(lambda: np.zeros(len(self.actions)))
        self.alpha = 0.3
        self.gamma = 0.7
        self.epsilon = 0.2
        self.rng = np.random.default_rng(42)
        self.policy_learner = policy_learner
        wandb.log({"policy_learner": self.policy_learner})

    def action(self, state: str) -> str:
        action = 0  # do nothing
        if self.rng.uniform() < self.epsilon:
            action = self.rng.choice(self.actions)
        else:
            action = self.get_best_action(state)
        return action

    def get_best_action(self, state: str) -> str:
        return np.argmax(self.q[state])

    def update_sarsa(self, state, next_state, reward, action, next_action):
        prediction = self.q[state][action]
        target = reward + self.gamma * self.q[next_state][next_action]
        self.q[state][action] = prediction + self.alpha * (target - prediction)

    def update_qlearning(self, state, next_state, reward, action, _):
        prediction = self.q[state][action]
        target = reward + self.gamma * np.max(self.q[next_state])
        self.q[state][action] = prediction + self.alpha * (target - prediction)

    def simulate(self, total_episodes: int, max_steps: int):
        self.histories = []
        update_fn = self.update_qlearning if self.policy_learner == "qlearning" else self.update_sarsa
        for _ in tqdm(range(total_episodes), position=0, desc='Episode'):
            state, _ = self.env.reset()
            action = self.action(state)
            t = 0
            history = defaultdict(list)
            running_reward = 0
            with tqdm(total=max_steps, mininterval=10, position=1) as pbar:
                while (not self.env.is_done()) and (t < max_steps):
                    next_state, reward = self.env.step(action)
                    next_action = self.action(next_state)
                    update_fn(state, next_state, reward, action, next_action)
                    state = next_state
                    action = next_action
                    t += 1
                    pbar.update(1)
                    history["action"].append(action)
                    history["reward"].append(reward)
                    for k, v in self.env.hidden_state.items():
                        history[k].append(v)
                    running_reward = 0.05 * reward + (1 -
                                                      0.05) * running_reward
                    wandb.log({"reward": reward, **self.env.hidden_state})
                    wandb.log({"running_reward": running_reward})

                    if t and t % 50 == 0:
                        fdiff = self.env.hidden_state["fdiff"]
                        rs = history["reward"][-50:]
                        pbar.set_description(
                            f"[D:{fdiff:.2f}][R:{reward:.2f},"
                            f"min:{np.min(rs):.2f}, max:{np.max(rs):.2f}]",
                            refresh=True)
            self.histories.append(history)
        return self.histories


env = Environment(int_time=1e-12, sim_time=15e-9)
controller = Controller(env, policy_learner="sarsa")
controller.simulate(50000, 1000)
