# SOT perpendicular switching

`envs/perp_switching.py` — `PerpSwitchingEnv(device_type="SOT")`

Perpendicular switching driven by spin-orbit torque (SOT) instead of STT — see [`perp_switching`](perp_switching.md) for the shared env class, reward structure, and config layout; this page covers the SOT-specific device physics and results.

## Config

`configs/sot_vcma.yaml` (`configs/sot_no_vcma.yaml` for the no-VCMA variant), same PPO hyperparameters as the STT configs, `device_type: SOT`.

## Command

```bash
python run.py <exp_name> <group_name> -c configs/sot_vcma.yaml
```

## Results

SOT converges far less reliably than STT under identical hyperparameters, and shows real sensitivity to training length. Three budgets tested, 3 seeds each:

| Variant | 200k steps | 260k steps (+30%) | 300k steps (+50%) |
|---|---|---|---|
| VCMA | 25% / 100% / 45% | **100% / 100% / 95%** | 100% / 100% / 65% |
| no-VCMA | 100% / 45% / 90% | 0% / 100% / 100% | 100% / 100% / 40% |

**VCMA improved sharply at +30%** (260k) — all 3 seeds landed at 95%+, up from a 25-100% spread at the shipped 200k budget. This matches a pattern seen in the reference `cmtj-team/Perpendicular Switching Cleaned` project: its successful SOT runs ran to ~301,000 steps, while shorter runs (252k, 130k, 40k) all failed at 0%.

![sot VCMA, +30% runtime](assets/sot_vcma_130pct.png)
![sot VCMA, +50% runtime](assets/sot_vcma_150pct.png)

**no-VCMA is noisier** — extending the budget didn't uniformly help; one seed still failed entirely at 260k, and 300k left one seed stuck around 40%. Longer training raises the odds of convergence but doesn't guarantee it for every seed — the same variance shows up in the reference project's own runs.

![sot no-VCMA, +30% runtime](assets/sot_no_vcma_130pct.png)
![sot no-VCMA, +50% runtime](assets/sot_no_vcma_150pct.png)

**Takeaway:** for SOT specifically, budget at least 260k-300k steps and run multiple seeds — the shipped 200k default is too short to reliably converge, especially for the VCMA variant.
