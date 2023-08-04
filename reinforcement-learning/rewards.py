from utils import compute_qfactor
import numpy as np


def qfactor_reward(freqs, amps, q_weight=1, qmax_log=15):
    try:
        q, _, _ = compute_qfactor(freqs=freqs, amps=amps)
    except RuntimeError:
       return 0
    q = np.clip(np.log(q), 0, qmax_log) / qmax_log
    return q * q_weight


def energy_reward(current_density_norm, field_amplitude_norm, energy_weight=1):
    energy = np.sum(current_density_norm * field_amplitude_norm)
    return energy * energy_weight
