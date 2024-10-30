import numpy as np
from utils.processing import compute_qfactor


def qfactor_reward(freqs, amps, q_weight=1, qmax_log=15):
    try:
        q, _, _ = compute_qfactor(freqs=freqs, amps=amps)
    except RuntimeError:
        q = 0
    if q < 1e-3:
        return 0
    q = np.clip(np.log(q), 0, qmax_log) / qmax_log
    return np.nan_to_num(q * q_weight, nan=0, posinf=0, neginf=0)


def energy_reward(current_density_norm, field_amplitude_norm, energy_weight=1):
    energy = np.sum(current_density_norm * field_amplitude_norm)
    return energy * energy_weight
