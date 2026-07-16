# VCMA sensor range/sensitivity

`envs/sensor_env.py` — `SensorEnv`

Trains a control policy over a VCMA-tunable magnetic field sensor, balancing measurement range against sensitivity (resolution). Reward depends on `min_resolution` — how fine a field change the sensor must resolve — and the episode budget `max_steps`. Success is defined as surviving the full episode without accumulating too many consecutive resolution failures (see `fail_queue` in the env).

## Config

`configs/sac_sensor.yaml`, algorithm SAC, `MultiInputPolicy`.

## Command

```bash
python run.py <exp_name> <group_name> -c configs/sac_sensor.yaml
```

## Config details

`min_resolution: 0.1` (the target resolution the sensor must sustain), `failure_count: 5` (consecutive-failure patience before an episode ends), `max_steps: 60`, `net_arch=[128,128]`, 3e5 training timesteps.

## Results

3 seeds, 120,000 timesteps, 2 parallel env workers: all 3 seeds reach **100% eval success rate** by the end of training, converging cleanly with no collapse.

![sensor, 3 seeds](assets/sensor_full.png)

Every episode reset samples a fresh anisotropy device (`K0`) *and* a fresh target driving field (frequency/field/amplitude), so the policy is genuinely generalizing across a new sensor and target each episode, not overfitting one fixed setup.
