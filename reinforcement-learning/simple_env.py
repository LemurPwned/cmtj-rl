import numpy as np
from scipy.fft import fft, fftfreq
from typing import List, Optional, Union
from dataclasses import dataclass, field
import gym


def normalize_fft_coefficients(fft_coefficients):
    return (fft_coefficients - fft_coefficients.min()) / (
        fft_coefficients.max() - fft_coefficients.min())


def normalize_phase_coefficients(phase_coefs):
    phase_coefs = np.where(phase_coefs > np.pi, phase_coefs - 2 * np.pi,
                           phase_coefs)
    return (phase_coefs - np.pi) / (np.pi)


bounds = {
    "frequency": {
        "min": 1,
        "max": 5
    },
    "phase": {
        "min": 0,
        "max": 2 * np.pi
    }
}


class ActionSpace:
    INCREASE_FREQUENCY: int = 0
    DECREASE_FREQUENCY: int = 1
    INCREASE_PHASE: int = 2
    DECREASE_PHASE: int = 3

class SynchronisationEnvironment(gym.Env):
    def __init__(self,
                 time: int = 15,
                 obs_noise_std: float=0.1,
                 size: int=1500,
                 include_derivative: bool=False,
                 phase_action: bool = False,
                 max_steps: int=300) -> None:
        super(SynchronisationEnvironment, self).__init__()
        self.obs_noise_std = obs_noise_std
        self.size = size
        self.time = np.linspace(0, time, self.size)
        dt = self.time[1] - self.time[0]
        self.freqs = fftfreq(self.size, dt)
        self.freqs = self.freqs[1:len(self.freqs) // 2]
        self.indx = np.argwhere(self.freqs <= 7)
        self.freqs = self.freqs[self.indx]
        self.df = 0.1
        self.dp = np.pi / 10
        if include_derivative:
            n_obs = 4 if not phase_action else 5
        else:
            n_obs = 3
        if phase_action:
            n_act = 4
        else:
            n_act = 2
        self.phase_action = phase_action
        self.action_space = gym.spaces.Discrete(n_act)
        # fourier coefficients of the signal

        self.observation_space = gym.spaces.Box(low=0,
                                                high=np.inf,
                                                shape=(n_obs, ),
                                                dtype=np.float32)
        self.finish_reward = 120
        self.punish_reward = -5
        self.np_random = np.random.default_rng(42)
        self.max_steps = max_steps
        self.counter = 0
        self.include_derivative = include_derivative
        self.prev_fdiff = None
        self.prev_pdiff = None

    def reward_range(self):
        return (self.punish_reward, self.finish_reward)

    def compute_synch(self):
        fdiff = (self.target_frequency - self.frequency)**2
        pdiff = (self.target_phase - self.phase)**2
        return fdiff, pdiff

    def observation(self, gen_signal, derivative_f: float=0., derivative_p: float=0.):
        fft1 = fft(self.target_signal)
        fft2 = fft(gen_signal)

        fft1 = fft1[1:len(fft1) // 2][self.indx]
        fft2 = fft2[1:len(fft2) // 2][self.indx]
        idxfmax1 = np.argmax(np.abs(fft1))
        idxfmax2 = np.argmax(np.abs(fft2))
        fmax1 = self.freqs[idxfmax1][0]
        fmax2 = self.freqs[idxfmax2][0]
        ders = [derivative_f]
        if self.phase_action:
            ders = [derivative_f, derivative_p]      
        if self.include_derivative:
            return np.array([fmax1, fmax2, abs(fmax1 - fmax2), *ders],
                            dtype=np.float32).squeeze()
        return np.array([fmax1, fmax2, abs(fmax1 - fmax2)], dtype=np.float32).squeeze()


    def step(self, action):
        self.counter += 1
        df, dp  = 0, 0
        if action == ActionSpace.INCREASE_FREQUENCY:
            # increase the frequency
            self.frequency += self.df
            df = self.df
        elif action == ActionSpace.DECREASE_FREQUENCY:
            # decrease the frequency
            self.frequency -= self.df
            df = -self.df
        elif action == ActionSpace.INCREASE_PHASE:
            # increase the phase
            self.phase += self.dp
            dp = self.dp
        elif action == ActionSpace.DECREASE_PHASE:
            # decrease the phase
            self.phase -= self.dp
            dp = -self.dp

        self.frequency = self.clip_frequency(self.frequency)
        self.phase = self.clip_phase(self.phase)
        new_signal = np.sin(2 * np.pi * self.frequency * self.time +
                            self.phase) + self.np_random.normal(
                                0, self.obs_noise_std, self.size)

        # compute the reward
        fdiff, pdiff = self.compute_synch()
        der_freq, der_phase = 0.0, 0.0
        if self.prev_fdiff is not None:
            der_freq = (fdiff - self.prev_fdiff)/df if df != 0 else 0
            der_phase = (pdiff - self.prev_pdiff)/dp if dp != 0 else 0
        self.prev_fdiff = fdiff
        self.prev_pdiff = pdiff
        obs = self.observation(new_signal, der_freq, der_phase)
        done, truncated = False, False
        condA = fdiff <= 1.5 * self.df
        condB = True
        if self.phase_action:
            condB = self.phase <= 1.5*self.dp
        if condA and condB:
            done = True
            reward = self.finish_reward
        else:
            reward = self.punish_reward

        if self.counter >= self.max_steps:
            truncated = True
            done = True
            reward = - self.finish_reward

        return obs, reward, done, {"fdiff": fdiff,            
             "is_success": done and not truncated,
            "TimeLimit.truncated": truncated}

    def clip_frequency(self, frequency):
        return np.clip(frequency, bounds['frequency']['min'],
                       bounds['frequency']['max'])

    def clip_phase(self, phase):
        return np.clip(phase, bounds['phase']['min'], bounds['phase']['max'])

    def close(self):
        pass

    def seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)
        return self.reset(seed=seed)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.counter = 0
        self.prev_fdiff = None
        self.prev_pdiff = None
        self.np_random = np.random.default_rng(seed)
        self.target_frequency = self.np_random.uniform(1, 5)
        self.target_phase = self.np_random.uniform(0, 2 * np.pi)

        self.frequency = self.np_random.uniform(1, 5)
        self.phase = self.np_random.uniform(0, 2 * np.pi)
        self.frequency = self.clip_frequency(self.frequency)
        self.phase = self.clip_phase(self.phase)

        self.target_signal = np.sin(2 * np.pi * self.target_frequency *
                                    self.time + self.target_phase)
        # add noise
        self.target_signal += self.np_random.normal(0, self.obs_noise_std,
                                                    self.size)
        new_signal = np.sin(2 * np.pi * self.frequency * self.time +
                            self.phase) + self.np_random.normal(
                                0, self.obs_noise_std, self.size)

        obs = self.observation(new_signal, 0.0)
        return obs


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    check_env(env, warn=True)
    print(obs.shape, obs.dtype)