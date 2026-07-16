# STT perpendicular switching

`envs/perp_switching.py` — `PerpSwitchingEnv(device_type="STT")`

Models perpendicular magnetization switching of a single-layer MTJ under spin-transfer torque (STT), driven by log-scale current density `j` and (optionally) a VCMA voltage `V`. The agent controls the switching current/voltage waveform over a fixed number of steps per episode and is rewarded for driving the layer from the parallel to the antiparallel state (or vice versa) while penalizing energy use and instability (see `RewardWeights` in the env).

`PerpSwitchingEnv` handles both STT and SOT device physics via its `device_type` constructor param, and both VCMA/no-VCMA via `use_vcma` — one class covers all four switching variants (`perp_switching`, `perp_switching_no_vcma`, `sot_switching`). The physics knobs are entirely driven by each config's `env:` block, through one shared factory, `configure_perp_switching_env` in `utils/configuration.py`.

## Config

`configs/sac_perp_sw.yaml` (`configs/sac_perp_sw_no_vcma.yaml` for the no-VCMA variant), algorithm **PPO**: `learning_rate=3e-4`, `net_arch=[64,64]`, `n_steps=2048`, `batch_size=64`, `n_epochs=10`, `ent_coef=0`, `gae_lambda=0.95`, `max_steps=1250`, `per_sample_time=8e-13`, `j_log10_offset=10`, `j_log10_max=12.8`, `parameter_dispersion_percentage=0.1`. `MultiInputPolicy` (`Dict` observation space: `observation`, `achieved_goal`, `desired_goal`).

## Command

```bash
python run.py <exp_name> <group_name> -c configs/sac_perp_sw.yaml
```

## Results

3 seeds each, 120,000 timesteps, 4 parallel env workers, eval every 3000 steps.

**VCMA variant**: all 3 seeds converge to and hold **100% success rate**, reached between ~24,000 and ~42,000 steps.

![perp_switching VCMA, 3 seeds](./assets/perp_switching_full.png)

**No-VCMA variant**: all 3 seeds converge to and hold **100% success rate**, reached between ~18,000 and ~30,000 steps.

![perp_switching no-VCMA, 3 seeds](./assets/perp_switching_no_vcma_full.png)

STT switching converges reliably and quickly across seeds — a strong contrast with [SOT switching](sot_switching.md), which shows much higher seed-to-seed variance under otherwise identical hyperparameters.
