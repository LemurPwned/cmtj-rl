# CMTJ models

Reinforcement learning environments for training spin-torque devices (spin-torque oscillators, perpendicular switching, skyrmion control), built on the [`cmtj`](https://pypi.org/project/cmtj/) spintronics simulation package.

See [`reinforcement-learning/`](reinforcement-learning/) for the environments, training entry point (`run.py`), and configs, and [`reinforcement-learning/docs/`](reinforcement-learning/docs/) for a write-up and results graph per experiment.

Best results were obtained using the SAC (Soft Actor Critic) algorithm from [stable-baselines3](https://stable-baselines3.readthedocs.io/en/master/).

Currently supported environments:

- `sto` -- spin-torque oscillator synchronization
- `perp_switching` / `perp_switching_no_vcma` -- STT perpendicular switching
- `sot_switching` -- SOT perpendicular switching
- `skyrmion_box` / `skyrmion_box_mumax` -- skyrmion control (Thiele model / mumax3-backed)
- `sensor` -- VCMA magnetic field sensor
- `message` -- two-spin message decoding
