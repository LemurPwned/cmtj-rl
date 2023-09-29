import sys
import numpy as np


sys.path.append("../")
from cmtj_opt import SBTarget
from global_opt import (
    HeboOptimisationWrapper,
    CombinedOptimisationTarget,
    PSOOptimiserWrapper,
)
import warnings

warnings.filterwarnings("ignore")

MODE = "HEBO"
SYSTEM = "perpendicular"

if SYSTEM == "inplane":
    y_target = (
        np.asarray(
            [
                0.08333333,
                9.5,
                14.08333333,
                17.5,
                20.58333333,
                23.41666667,
                26.08333333,
                28.66666667,
                31.08333333,
                33.5,
            ]
        )
        * 1e9
    )
    Hscan = [
        0.0,
        55555.55555556,
        111111.11111111,
        166666.66666667,
        222222.22222222,
        277777.77777778,
        333333.33333333,
        388888.88888889,
        444444.44444444,
        500000.0,
    ]
    Hphi_min = 1
    Hphi_max = 0
    Htheta_min = 88
    Htheta_max = 90
elif SYSTEM == "perpendicular":
    y_target = (
        np.asarray(
            [
                0.08333333,
                3.66666667,
                5.66666667,
                7.0,
                8.25,
                9.41666667,
                10.5,
                11.66666667,
                12.75,
                13.75,
            ]
        )
        * 1e9
    )
    Hscan = [
        10000.0,
        36666.66666667,
        63333.33333333,
        90000.0,
        116666.66666667,
        143333.33333333,
        170000.0,
        196666.66666667,
        223333.33333333,
        250000.0,
    ]
    Hphi_min = 44
    Hphi_max = 46
    Htheta_min = 88
    Htheta_max = 90
else:
    raise ValueError("Unknown system name")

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
        "lb": 0,
        "ub": 8e5,
    },
    {
        "name": "Ku2",
        "type": "num",
        "lb": 0,
        "ub": 8e5,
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
        "lb": 0,
        "ub": 6e6,
    },
    {
        "name": "Ks2",
        "type": "num",
        "lb": 0,
        "ub": 6e6,
    },
    {
        "name": "Htheta",
        "type": "num",
        "lb": Htheta_min,
        "ub": Htheta_max,
    },
    {
        "name": "Hphi",
        "type": "num",
        "lb": Hphi_min,
        "ub": Hphi_max,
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
        progress_write=2,
    )
    print(opt.y.min(), opt.best_x, opt.best_y)
elif MODE == "PSO":
    sb_bounds = (
        np.array([0.3, 0.3, 0, 0, 0, 0, 0, 0, 0, 88, 0]),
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
