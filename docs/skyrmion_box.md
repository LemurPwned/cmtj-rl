# Thiele-model skyrmion control

`envs/skyrmion_box_env.py` — `SkyrmionBoxEnv`

Controls skyrmion motion inside a confined box using the Thiele equation (rigid-body approximation of skyrmion dynamics under spin-Hall torque), rather than a full micromagnetic solver — cheap enough to train directly. Reward is based on driving the skyrmion to a target position within `target_tolerance`; supports injected defects (`no_defects`) as pinning sites.

## Config

`configs/ppo_thiele.yaml`, algorithm PPO, `MlpPolicy` (flat `Box` observation space, unlike the Dict-space switching envs). Reference training used SAC instead (`algo: SAC`, `learning_rate=2e-4`, `net_arch=[64,64]`, `max_steps=300`) — both algorithms are supported by `create_model`; PPO is the current default config.

## Command

```bash
python run.py <exp_name> <group_name> -c configs/ppo_thiele.yaml
```

## Results

Reference run (`cmtj-team/Skyrmion Box`), SAC, ~4.9M timesteps: success rate stays near 0% for roughly the first 400,000 steps, climbs steadily from ~500,000-650,000 steps, then holds a stable **100% success rate from ~660,000 steps onward** through the rest of training.

![skyrmion_box, SAC reference run](./assets/skyrmion_box_full.png)

Convergence is far slower than the perpendicular-switching or STO tasks — expect on the order of 10⁶ steps, not 10⁵, before the policy reliably reaches the target.
