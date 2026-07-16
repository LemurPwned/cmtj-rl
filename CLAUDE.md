# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reinforcement learning environments for training spintronic devices, built on the [`cmtj`](https://pypi.org/project/cmtj/) physics simulator (C++/Python bindings for spin-torque oscillators, magnetic tunnel junctions, and magnetic sensors). The repo is entirely RL — no other research areas live here.

Gym-style envs in `envs/`: `sto_env.py` (spin-torque oscillator synchronization), `perp_switching.py` (STT/SOT perpendicular switching, VCMA on/off — one class, config-driven via `device_type`/`use_vcma`), `skyrmion_box_env.py` / `skyrmion_box_env_mumax.py` (Thiele-model / mumax3-backed skyrmion control), `sensor_env.py` (VCMA sensor range/sensitivity). Trained via `stable_baselines3` (best results with SAC) using per-experiment YAML configs in `configs/`. `utils/configuration.py` holds one `configure_*_env` factory per env, wiring env kwargs from config into the env class. `callbacks/` holds SB3 callbacks for trajectory collection (switching and skyrmion envs). `docs/` has a write-up + results graph per environment — check there before assuming an env is broken or unconverged; several past "unwinnable" diagnoses turned out to be real, fixable bugs (see the docs' Results sections for current numbers).

## Setup

**There is no dependency manifest** — `setup.py` and `setup.cfg` are both empty, and there's no `requirements.txt`, `pyproject.toml`, or `environment.yml`. Dependencies must be inferred from imports: `cmtj`, `numpy`, `scipy`, `torch`, `wandb`, `stable_baselines3`, `gym` (0.21 base + 0.24.1 API installed `--no-deps` on top, for SB3's pin plus newer `reset(seed=, options=)` support), `pyyaml`, `tqdm`, `matplotlib`, `scienceplots`, `sympy`, `numba`, `multiprocess` (used for parallel batch runs, distinct from stdlib `multiprocessing`). `gym==0.21.0` needs `pip<24.1` and `setuptools<66` to build (its metadata is malformed for modern resolvers) — `uv pip install` will fail on it; fall back to `pip install --no-build-isolation`.

Code style is enforced via `.pre-commit-config.yaml`: `isort`, `black` (py3.9 target), `flake8` (max-line-length 120, ignoring B006/B008), `pyupgrade --py311-plus`, plus `prettier` for md/yml/json/html.

## Running things

```bash
python run.py exp_name group_name [-c CONFIG_PATH] [-d] [-b BATCH_RUN] [-s] [-p PROJECT] [--entity ENTITY]
```

`-b N` runs N seeds as a batch (parallel by default, `-s` for serial). `-d` forces `WANDB_MODE=offline`. See `README.md` for the full flag list and a model-loading example.

## Gotchas

- Several env classes (`PerpSwitchingEnv`, `SkyrmionBoxEnv`, `SkyrmionBoxEnvMicormag`) accept a `dry: bool` kwarg that suppresses an internal `wandb.init()` call — defaults to `True` so they don't fight `run.py`'s own orchestration-level `init_wandb()`. `run.py`'s `DRY_KWARG_ENV_TYPES` set tracks which env type strings support this kwarg (not all envs do — e.g. `sto` doesn't).
- Per-episode randomized devices (most envs re-sample device parameters like `K`/`Ms` on every `reset()`) make these POMDPs: if a policy isn't converging, check whether the observation actually exposes enough per-episode state to distinguish devices, not just whether training budget is large enough.
- `skyrmion_box_mumax` needs the external `mumax3` binary — not guaranteed to be installed in any given environment; check before assuming a training run for it will work.
- Thread oversubscription: set `OMP_NUM_THREADS`/`MKL_NUM_THREADS` (e.g. to 1-2) when running multiple concurrent SB3 training processes, or throughput collapses.
