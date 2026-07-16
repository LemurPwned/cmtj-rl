# CMTJ models

Reinforcement learning environments for training spintronic devices — spin-torque oscillators, perpendicular switching (STT/SOT), skyrmion control, and a VCMA magnetic field sensor — built on the [`cmtj`](https://pypi.org/project/cmtj/) spintronics simulation package and [`stable-baselines3`](https://stable-baselines3.readthedocs.io/en/master/) (best results with SAC).

- `envs/` — Gym environments, one file per device/task
- `configs/` — per-algorithm YAML configs (net, env, evaluation, runtime settings)
- `utils/` — env factories (`configuration.py`) and observation/reward helpers
- `callbacks/` — SB3 training callbacks (trajectory collection for switching/skyrmion envs)
- `docs/` — a write-up and results graph per environment
- `run.py` — training entry point

Available environments:

- `sto` -- spin-torque oscillator synchronization
- `perp_switching` -- STT perpendicular switching
- `perp_switching_no_vcma` -- STT perpendicular switching, VCMA control disabled
- `sot_switching` -- SOT perpendicular switching
- `skyrmion_box` -- Thiele-model skyrmion control
- `skyrmion_box_mumax` -- mumax3-backed skyrmion control
- `sensor` -- VCMA sensor that balances range and sensitivity

See `docs/` for a write-up and results graph per environment.

## Running training

```bash
usage: run.py [-h] [-c CONFIG_PATH] [-d] [-b BATCH_RUN] [-s] [-p PROJECT] [--entity ENTITY] exp_name group_name

Reinforcement learning for spintronic devices

positional arguments:
  exp_name              Experiment name
  group_name            Group name (used as the W&B run group)

optional arguments:
  -h, --help            show this help message and exit
  -c CONFIG_PATH, --config-path CONFIG_PATH
                        Path to config file (default: None)
  -d, --dry             Dry run (forces WANDB_MODE=offline)
  -b BATCH_RUN, --batch-run BATCH_RUN
                        Set off a batch of randomised runs
  -s, --serial          Run a batch sequentially instead of in parallel
  -p PROJECT, --project PROJECT
                        W&B project name (default: RL-STO)
  --entity ENTITY       W&B entity (team or username)
```

The `configs/` folder holds one YAML per experiment (algorithm hyperparameters, env kwargs, evaluation and runtime settings).

## Loading and evaluation

```python
from run import create_env, parse_config, evaluate_with_success_rate
from stable_baselines3 import SAC

config = parse_config("./configs/sac_sto.yaml")
env = create_env(config)

model = SAC.load(
    "./logs/vo85y098/best_model.zip",
    print_system_info=True,
)

for i in range(5):
    mean_reward, std_reward, success_rate = evaluate_with_success_rate(
        model, env, n_eval_episodes=30
    )
    print(mean_reward, std_reward, success_rate)
    print("-" * 10)
```

## Citing

If you use this repo (in particular the `sto` env / spin-torque oscillator synchronization work), please cite:

[**Reinforcement learning for spin torque oscillator tasks**](https://arxiv.org/abs/2509.10057)

```bibtex
@article{mojsiejuk_rl_sto_2025,
	title = {Reinforcement learning for spin torque oscillator tasks},
	url = {https://arxiv.org/abs/2509.10057},
	author = {Mojsiejuk, Jakub and Zi{\k{e}}tek, S{\l}awomir and Skowro{\'n}ski, Witold},
	year = {2025},
	month = {9},
}
```
