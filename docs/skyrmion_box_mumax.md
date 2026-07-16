# mumax3-backed skyrmion control

`envs/skyrmion_box_env_mumax.py` — `SkyrmionBoxEnvMicormag`

Same control task as [`skyrmion_box`](skyrmion_box.md) (drive a skyrmion to a target position under spin-Hall torque), but each step calls out to an external [mumax3](https://mumax.github.io/) micromagnetic simulation instead of the Thiele rigid-body approximation — full micromagnetics at the cost of a much slower step.

## Config

`configs/ppo_mumax.yaml`, algorithm PPO, `MlpPolicy`.

## Command

```bash
python run.py <exp_name> <group_name> -c configs/ppo_mumax.yaml
```

## Requirements

This env shells out to the `mumax3` binary, which must be installed and on `PATH`. A GPU is strongly recommended — mumax3 simulations are otherwise prohibitively slow for RL training, where every env step re-runs a micromagnetic solve.

## Results

Reference project `cmtj-team/Skyrmion Box Mumax` has 4 runs; results are mixed. The best run (`jrx6ogpk`) converges cleanly: success rate climbs from ~23,000 steps and holds a stable **100% from ~25,500 steps onward** through the rest of training (~31,000 steps). Note this run shows as "crashed" in the W&B UI — that's the same post-training-reload crash pattern documented in [`perp_switching`](perp_switching.md), not a training failure; the eval data up to the crash point is genuine.

![skyrmion_box_mumax, PPO reference run (jrx6ogpk)](./assets/skyrmion_box_mumax_full.png)

The other 3 reference runs plateau around 0-20% success within their budgets (a few thousand steps) and don't reach convergence — mumax3's per-step cost means wall-clock-limited runs can end well before the ~20,000+ steps this task appears to need. Budget accordingly: expect noisy, near-zero success for the first ~20,000 steps before a (if it happens) sharp climb to ~100%.
