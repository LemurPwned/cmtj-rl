from envs.forced_oscillator import ForcedOscillatorEnv
from envs.single_oscillator import SingleOscillatorEnv


def test_forced_osc_env():
    target_bounds = {
        "min": 3e9,
        "max": 12e9,
    }
    # control bounds
    control_bounds = {
        "current_density": {
            "min": 1e11,
            "max": 1e12,
        },
        "field_magnitude": {
            "min": 1e3,
            "max": 800e3,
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
            "max": 50e9,
        },
        "approx_q": {
            "min": 0,
            "max": 1,
        },
    }

    env = ForcedOscillatorEnv(
        max_steps=6,
        control_bounds=control_bounds,
        observation_bounds=observation_bounds,
        target_bounds=target_bounds,
        sim_time=10e-9,
        int_time=1e-12,
        delay_time=1e-9,
    )
    for i in range(2):
        print("Start")
        env.reset()
        for i in range(13):
            obs, reward, done, info = env.step(env.action_space.sample())
            print(
                f"\t{reward}, {done}, {info['TimeLimit.truncated']},"
                f" {info['step']}, {info['qfactor']}"
            )
            if done:
                print("Done, resetting!")
                print(info)
                env.reset()


def test_single_osc_env():
    # locking frequency
    max_freq = 28e9
    MAX_F = 30e9
    target_bounds = {
        "min": 8e9,
        "max": max_freq,
    }
    # control bounds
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

    env = SingleOscillatorEnv(
        max_steps=6,
        control_bounds=control_bounds,
        observation_bounds=observation_bounds,
        target_bounds=target_bounds,
        sim_time=10e-9,
        int_time=1e-12,
        delay_time=1e-9,
    )
    for i in range(2):
        print("Start")
        env.reset()
        for i in range(13):
            obs, reward, done, info = env.step(env.action_space.sample())
            print(
                f"\t{reward}, {done}, {info['TimeLimit.truncated']},"
                f" {info['step']}, {info['fdiff']/1e9}"
            )
            if done:
                print("Done, resetting!")
                print(info)
                env.reset()


if __name__ == "__main__":
    test_single_osc_env()
