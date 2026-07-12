# Reinforcement learning with CMTJ

## Baseline

To run the training you can use the following command:

```bash
usage: run.py [-h] [-c CONFIG_PATH] [-d] [-b BATCH_RUN] exp_name group_name

Reinforcement learning for MTJ oscillators

positional arguments:
  exp_name              Experiment name
  group_name            Group name

optional arguments:
  -h, --help            show this help message and exit
  -c CONFIG_PATH, --config-path CONFIG_PATH
                        Path to config file (default: None)
  -d, --dry             Dry run
  -b BATCH_RUN, --batch-run BATCH_RUN
                        Set off a batch of randomised runs
```

In the `config` folder you can find the configuration file for the a couple of different algorithms.

Available environments are:

- `sto` -- spin-torque oscillator synchronization
- `perp_switching` -- STT perpendicular switching
- `perp_switching_no_vcma` -- STT perpendicular switching, VCMA control disabled
- `sot_switching` -- SOT perpendicular switching
- `skyrmion_box` -- Thiele-model skyrmion control
- `skyrmion_box_mumax` -- mumax3-backed skyrmion control
- `sensor` -- VCMA sensor that balances range and sensitivity
- `message` -- two-spin message decoding

See `docs/` for a write-up and results graph per environment.

## Loading and evaluation

Here's an example of how to load a model and evaluate it:

```python
from stable_baselines3.common.evaluation import evaluate_policy
from run import create_env, parse_config
from stable_baselines3 import SAC
import numpy as np

config = parse_config("./configs/sac_perp_sw.yaml")
env = create_env(config)

model = SAC.load(
    "./logs/vo85y098/best_model.zip",
    print_system_info=True,
)

_is_success_buffer = []


def _log_success_callback(locals_, globals_) -> None:
    info = locals_["info"]

    if locals_["done"]:
        maybe_is_success = info.get("is_success")
        if maybe_is_success is not None:
            _is_success_buffer.append(maybe_is_success)


for i in range(5):
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        deterministic=True,
        n_eval_episodes=30,
        return_episode_rewards=False,
        callback=_log_success_callback,
    )

    print(mean_reward, std_reward, np.mean(_is_success_buffer))
    print("-" * 10)
    _is_success_buffer.clear()
```
