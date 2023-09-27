import sys
import numpy as np


sys.path.append("../")
from cmtj_opt import PimmTarget, SBTarget
from global_opt import (
    HeboOptimisationWrapper,
    CombinedOptimisationTarget,
    PSOOptimiserWrapper,
)
import warnings

warnings.filterwarnings("ignore")

MODE = "HEBO"

y_target = (
    np.asarray(
        [
            11.6,
            11.9,
            12.0,
            11.9,
            11.6,
            11.2,
            10.8,
            10.6,
            10.3,
            9.8,
            9.2,
            8.8,
            8.0,
            7.4,
            6.4,
        ]
    )
    * 1e9
)
Hscan = [
    0.0,
    14.28571429,
    28.57142857,
    42.85714286,
    57.14285714,
    71.42857143,
    85.71428571,
    100.0,
    114.28571429,
    128.57142857,
    142.85714286,
    157.14285714,
    171.42857143,
    185.71428571,
    200.0,
]


# pimm_target = PimmTarget(Hranges=[[x, 0, 0] for x in Hscan])
sb_target = SBTarget(Hranges=Hscan)
cfg_common = [
    {
        "name": "Ms1",
        "type": "num",
        "lb": 0.2,
        "ub": 2,
    },
    {
        "name": "Ms2",
        "type": "num",
        "lb": 0.2,
        "ub": 2,
    },
    {
        "name": "Ku1",
        "type": "num",
        "lb": 10,
        "ub": 8e6,
    },
    {
        "name": "Ku2",
        "type": "num",
        "lb": 10,
        "ub": 8e6,
    },
    {
        "name": "K1phi",
        "type": "num",
        "lb": 0,
        "ub": 0.1,
    },
    {
        "name": "K2phi",
        "type": "num",
        "lb": 0,
        "ub": 0.1,
    },
    {
        "name": "J",
        "type": "num",
        "lb": -1e-3,
        "ub": 1e-3,
    },
]

cfg_pimm = [
    {
        "name": "K1theta",
        "type": "num",
        "lb": 0,
        "ub": 90,
    },
    {
        "name": "K2theta",
        "type": "num",
        "lb": 0,
        "ub": 90,
    },
]
cfg_sb = [
    {
        "name": "Ks1",
        "type": "num",
        "lb": 10,
        "ub": 6e6,
    },
    {
        "name": "Ks2",
        "type": "num",
        "lb": 10,
        "ub": 6e6,
    },
    {
        "name": "Htheta",
        "type": "num",
        "lb": 88,
        "ub": 90,
    },
    {
        "name": "Hphi",
        "type": "num",
        "lb": 0,
        "ub": 0.1,
    },
]


if MODE == "HEBO":
    wrapper = HeboOptimisationWrapper(cfg=[*cfg_common, *cfg_sb])

    opt = wrapper.run(
        y=np.asarray([y_target]),
        target=CombinedOptimisationTarget(
            targets=[sb_target],
        ),
        N=int(50000),
        n_suggestions=16,
        progress_write=1,
    )
    print(opt.y.min(), opt.best_x, opt.best_y)
elif MODE == "PSO":
    sb_bounds = (
        np.array([0.3, 0.3, 1e2, 1e2, 1e2, 1e2, 0, 0, 0, 88, 0]),
        np.array([1.9, 1.9, 1e6, 5e6, 1e5, 1e5, 90, 90, 1e-3, 90, 1]),
    )

    cfg = {
        "bounds": sb_bounds,
        "options": {"c1": 0.5, "c2": 0.3, "w": 0.9},
        "n_particles": 40,
        "n_processes": 40,
        "iters": 1000,
    }

    wrapper = PSOOptimiserWrapper(cfg=cfg)

    opt = wrapper.run(
        y=np.asarray([y_target]),
        target=CombinedOptimisationTarget(
            targets=[sb_target],
        ),
    )
    print(opt.swarm.best_pos)
else:
    raise ValueError("Unknown mode")
