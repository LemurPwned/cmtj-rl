from envs.auto_callibrate_sensor_env import CallibrationEnv
from envs.cims_env import CIMSEnv
from envs.forced_oscillator import ForcedOscillatorEnv
from envs.muiltibit import Multibit
from envs.perp_switching import PerpSwitchingEnv
from envs.perp_switching_no_vmca import PerpSwitchingNoVCMAEnv
from envs.qfactor_env import QfactorEnv
from envs.sensor_env import SensorEnv
from envs.sensor_toy import ToySensorEnv
from envs.single_oscillator import SingleOscillatorEnv
from envs.sto_env import STOEnv
from envs.toy_env import ToyEnv
from envs.trajectory_env import TrajectoryEnv


def configure_perp_switching_env_no_vcma(env_config: dict):
    init_config = {
        "max_steps": 30,
        "per_sample_time": 0.1e-9,
        "int_time": 1e-13,
    }
    return (PerpSwitchingNoVCMAEnv, init_config | env_config)


def configure_perp_switching_env(env_config: dict):
    init_config = {
        "max_steps": 30,
        "per_sample_time": 0.1e-9,
        "int_time": 1e-13,
    }
    return (PerpSwitchingEnv, init_config | env_config)


def configure_trajectory_env(env_config: dict):
    init_config = {
        "max_steps": 30,
        "per_sample_time": 0.1e-9,
        "int_time": 1e-13,
    }
    return (TrajectoryEnv, init_config | env_config)


def configure_calibration_env(env_config: dict):
    init_config = {
        "max_steps": 30,
        "min_resolution": 0.1,
        "int_time": 1e-12,
        "sim_time": 10e-9,
        "sample_time": 5e-9,
    }
    return (CallibrationEnv, init_config | env_config)


def configure_qfactor_env(env_config: dict):
    init_config = {
        "max_steps": 30,
        "int_time": 1e-12,
        "sim_time": 10e-9,
        "sample_time": 5e-9,
    }
    return (QfactorEnv, init_config | env_config)


def configure_sto_env(env_config: dict):
    MAX_F = 30e9
    target_bounds = {
        "min": 8e9,
        "max": MAX_F - 2e9,
    }
    control_bounds = {
        "current_density": {
            "min": 1e10,
            "max": 5e11,
        },
        "field_magnitude": {
            "min": 20e3,
            "max": 850e3,
        },
        "theta": {
            "min": 1,
            "max": 89,
        },
        "phi": {
            "min": 1,
            "max": 89,
        },
    }
    # observation bounds
    der_bounds = {
        f"der_{k}": {
            "min": -MAX_F,
            "max": MAX_F,
        }
        for k in control_bounds
    }
    observation_bounds = {
        **control_bounds,
        **der_bounds,
        "df1": {
            "min": 0,
            "max": MAX_F,
        },
        "fmax": {
            "min": 0,
            "max": MAX_F,
        },
        "fdiff": {
            "min": 0,
            "max": MAX_F,
        },
    }
    init_config = {
        "max_frequency": MAX_F,
        "fdiff_eps": 0.1,
        "control_bounds": control_bounds,
        "observation_bounds": observation_bounds,
        "target_bounds": target_bounds,
    }
    return (STOEnv, init_config | env_config)


def configure_message_env(env_config: dict):
    init_config = {
        "eps": 0.1,
        "max_steps": 30,
        "int_time": 1e-12,
        "sim_time": 15e-9,
    }
    return (Multibit, init_config | env_config)


def configure_cims_env(env_config: dict):
    init_config = {
        "max_steps": 20,
        "int_time": 1e-12,
        "sim_time": 20e-9,
        "switching_margin": 15,
    }
    return (CIMSEnv, init_config | env_config)


def configure_sensor_env(env_config: dict):
    init_config = {
        "min_resolution": 1,
        "max_steps": 30,
    }
    return (SensorEnv, init_config | env_config)


def configure_sensor_toy_env(env_config: dict):
    init_config = {
        "min_resolution": 1,
        "max_steps": 30,
    }
    return (ToySensorEnv, init_config | env_config)


def configure_toy_env(env_config: dict):
    init_config = {
        "size": 500,
        "include_derivative": True,
        "phase_action": True,
        "harmonics": 3,
        "obs_noise_std": 0.08,
        "max_steps": 100,
    }
    return (ToyEnv, init_config | env_config)


def configure_single_env(env_config: dict):
    MAX_F = 30e9
    target_bounds = {
        "min": 8e9,
        "max": MAX_F,
    }
    control_bounds = {
        "current_density": {
            "min": 2e10,
            "max": 15e10,
        },
        "field_magnitude": {
            "min": 50e3,
            "max": 850e3,
        },
        "theta": {
            "min": 0,
            "max": 85,
        },
        "phi": {
            "min": 0,
            "max": 90,
        },
    }
    # observation bounds
    der_bounds = {
        f"der_{k}": {
            "min": -MAX_F,
            "max": MAX_F,
        }
        for k in control_bounds
    }
    observation_bounds = {
        **control_bounds,
        **der_bounds,
        "df1": {
            "min": 0,
            "max": MAX_F,
        },
        "fmax": {
            "min": 0,
            "max": MAX_F,
        },
        "fdiff": {
            "min": 0,
            "max": MAX_F,
        },
    }
    init_config = {
        "max_frequency": MAX_F,
        "fdiff_eps": 0.1,
        "control_bounds": control_bounds,
        "observation_bounds": observation_bounds,
        "target_bounds": target_bounds,
    }
    return SingleOscillatorEnv, init_config | env_config


def configure_forced_env(env_config: dict):
    MAX_F = 60e9
    target_bounds = {
        "min": 3e9,
        "max": 12e9,
    }
    # control bounds
    control_bounds = {
        "current_density": {
            "min": 1e10,
            "max": 6e10,
        },
        "field_magnitude": {
            "min": 5e3,
            "max": 850e3,
        },
        "theta": {
            "min": 5,
            "max": 90,
        },
        "phi": {
            "min": 0,
            "max": 45,
        },
    }

    # observation bounds
    observation_bounds = {
        **control_bounds,
        "fsync": {
            "min": 0,
            "max": MAX_F,
        },
        "approx_q": {
            "min": 0,
            "max": 100,
        },
    }
    init_config = {
        "max_frequency": MAX_F,
        "control_bounds": control_bounds,
        "observation_bounds": observation_bounds,
        "target_bounds": target_bounds,
    }
    return ForcedOscillatorEnv, init_config | env_config
