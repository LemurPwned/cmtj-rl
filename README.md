# CMTJ models

Various models that benefit from cmtj simulation package.

## Bayesian optimization

The `bayesian-optimization` model contains a script for optimizing combinations of the MTJ experiments.

## Reinforcement learning

The `reinforcement-learning` model contains environments for training the coupled and single MTJ spin lines.

Best results I got were from using SAC (Soft Actor Critic) algorithm from [stable-baselines3](stable-baselines3.readthedocs.io/en/master/).

Currently supported environments:

- `cmtj.envs.single_oscillator` -- a single-oscillator tuning environment
- `cmtj.envs.sensor_env` -- magnetic field sensor
- `cmtj.envs.message_env` -- current 2 spin decoding environment
- `cmtj.envs.cims_env` -- current induced magnetization switching environment
