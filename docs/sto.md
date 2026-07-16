# Spin-torque oscillator synchronization

`envs/sto_env.py` — `STOEnv`

Trains a control policy (current density, field magnitude/angle) to synchronize a spin-torque oscillator's output frequency to a target band, using a shaped reward over the frequency error and its derivative (`reward_type: "shaped"`, alternatives `"synch"`/`"qfactor"`). Depends on the shared `envs/abstract_cmtj_env.py` base class, `utils/env_utils.py`, `utils/processing.py`, and device parameters from `parameters/mtj_params.py`.

## Config

`configs/sac_sto.yaml`, algorithm SAC, `MultiInputPolicy`.

## Command

```bash
python run.py <exp_name> <group_name> -c configs/sac_sto.yaml
```

## Results

3 seeds, 120,000 timesteps, 2 parallel env workers, eval every 1000 steps.

All 3 seeds converge to **93-100% success rate**, typically reached by ~90,000-100,000 steps, with early training (below ~20,000 steps) showing near-zero success followed by a steep climb once the policy locks onto the synchronization band.

![sto, 3 seeds](./assets/sto_full.png)
