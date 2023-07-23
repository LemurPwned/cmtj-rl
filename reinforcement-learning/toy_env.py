import numpy as np
from utils import postprocess_fft
import gym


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

class ToyEnvironment(gym.Env):
    def __init__(self,
                 time: int = 15,
                 obs_noise_std: float=0.1,
                 size:int=1500,
                 include_derivative: bool=False,
                 phase_action: bool = False,
                 harmonics: int = 0,
                 max_steps: int=300) -> None:
        super(ToyEnvironment, self).__init__()
        self.obs_noise_std = obs_noise_std
        self.size = size
        self.time = np.linspace(0, time, self.size)
        self.dt = self.time[1] - self.time[0]
        self.df = 0.1
        self.dp = np.pi / 10
        self.harmonics = harmonics
        self.discrete_action_agent = True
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
        self.synchronisation_ratio = 1.5
        self.np_random: np.random.Generator = np.random.default_rng(42)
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
        fft1, freqs = postprocess_fft(gen_signal, self.dt)
        fft2, _ = postprocess_fft(self.target_signal, self.dt)
        idxfmax1 = np.argmax(np.abs(fft1))
        idxfmax2 = np.argmax(np.abs(fft2))
        fmax1 = freqs[idxfmax1]
        fmax2 = freqs[idxfmax2]
        ders = np.array([derivative_f])
        if self.phase_action:
            ders = np.array([derivative_f, derivative_p])      
        if self.include_derivative:
            return np.array([fmax1, fmax2, abs(fmax1 - fmax2), *ders],
                            dtype=np.float32).squeeze()
        return np.array([fmax1, fmax2, abs(fmax1 - fmax2)], dtype=np.float32).squeeze()


    def discrete_action(self, action):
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
        return df, dp
    
    def continuous_action(self, action):
        return 0, 0

    def step(self, action):
        self.counter += 1
        if self.discrete_action_agent:
            df, dp = self.discrete_action(action)
        else:
            df, dp = self.continuous_action(action)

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
        self.prev_pdiff = pdiff
        self.prev_fdiff = fdiff
        obs = self.observation(new_signal, der_freq, der_phase)
        done, truncated = False, False
        frequency_synch_cond = fdiff <= self.synchronisation_ratio * self.df
        phase_sync_cond = True
        if self.phase_action:
            phase_sync_cond = self.phase <= self.synchronisation_ratio*self.dp
        if frequency_synch_cond and phase_sync_cond:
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


    def generate_target(self, harmonics: int):
        """
        Generate target signal
        """
        self.target_frequency = self.np_random.uniform(1, 5)
        self.target_phase = self.np_random.uniform(0, 2 * np.pi)
        self.target_signal = np.sin(2 * np.pi * self.target_frequency *
                                    self.time + self.target_phase)
        # add harmonics
        if harmonics:
            # as coefficients of harmonics we use geometric progression
            coefs = np.geomspace(1, 0.1, harmonics+1)[1:]
            for i in range(harmonics):
                self.target_signal += coefs[i]*np.sin(2 * np.pi * (i + 2) * self.target_frequency *
                                            self.time + self.target_phase)
        self.target_signal /= (harmonics + 1)
        # add noise
        self.target_signal += self.np_random.normal(0, self.obs_noise_std,
                                                    self.size)

    def __reset(self):
        self.counter = 0 
        self.prev_fdiff = None
        self.prev_pdiff = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.np_random = np.random.default_rng(seed)
        self.__reset()
        self.generate_target(self.harmonics)

        self.frequency = self.np_random.uniform(1, 5)
        self.phase = self.np_random.uniform(0, 2 * np.pi)
        self.frequency = self.clip_frequency(self.frequency)
        self.phase = self.clip_phase(self.phase)

        new_signal = np.sin(2 * np.pi * self.frequency * self.time +
                            self.phase) + self.np_random.normal(
                                0, self.obs_noise_std, self.size)

        obs = self.observation(new_signal, 0.0)
        return obs


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    env = ToyEnvironment()
    check_env(env, warn=True)