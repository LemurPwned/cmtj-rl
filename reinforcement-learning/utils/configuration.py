from envs.message_env import MessageEnv
from envs.perp_switching_SOT import PerpSwitchingSOTEnv
from envs.sensor_env import SensorEnv
from envs.skyrmion_box_env import SkyrmionBoxEnv
from envs.skyrmion_box_env_mumax import SkyrmionBoxEnvMicormag
from envs.sto_env import STOEnv


def configure_sot_switching_env(env_config: dict):
    init_config = {
        "max_steps": 30,
        "per_sample_time": 0.1e-9,
        "int_time": 1e-13,
        "use_vcma": False,
    }
    return (PerpSwitchingSOTEnv, init_config | env_config)


def configure_perp_switching_env_no_vcma(env_config: dict):
    init_config = {
        "max_steps": 1250,
        "per_sample_time": 8e-13,
        "int_time": 1e-13,
        "j_log10_offset": 10,
        "j_log10_max": 12.8,
        "parameter_dispersion_percentage": 0.1,
        "device_type": "STT",
        "use_vcma": False,
    }
    return (PerpSwitchingSOTEnv, init_config | env_config)


def configure_perp_switching_env(env_config: dict):
    init_config = {
        "max_steps": 1250,
        "per_sample_time": 8e-13,
        "int_time": 1e-13,
        "j_log10_offset": 10,
        "j_log10_max": 12.8,
        "parameter_dispersion_percentage": 0.1,
        "device_type": "STT",
        "use_vcma": True,
    }
    return (PerpSwitchingSOTEnv, init_config | env_config)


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
    return (MessageEnv, init_config | env_config)


def configure_sensor_env(env_config: dict):
    init_config = {
        "min_resolution": 1,
        "max_steps": 30,
    }
    return (SensorEnv, init_config | env_config)


def configure_skyrmion_box_env(env_config: dict):
    init_config = {
        "max_steps": 500,
        "dt": 1.0e-12,
        "gilbert_damping": 0.035,
        "spin_hall_angle": 0.35,
    }
    return SkyrmionBoxEnv, init_config | env_config


def configure_skyrmion_box_env_mumax(env_config: dict):
    init_config = {
        "max_steps": 500,
        "gilbert_damping": 0.035,
    }
    return SkyrmionBoxEnvMicormag, init_config | env_config
