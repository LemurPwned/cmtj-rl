from typing import Any, Dict, List

import numpy as np
import pyswarms as ps
from hebo.design_space.design_space import DesignSpace
from hebo.optimizers.hebo import HEBO


class OptimisationTarget:
    def __init__(self) -> None:
        pass

    def loss(self, x, y):
        ...


class CombinedOptimisationTarget(OptimisationTarget):
    def __init__(
        self, targets: List[OptimisationTarget], weights: List[float] = None
    ) -> None:
        self.targets = targets
        if weights is None:
            weights = [1.0 / len(targets)] * len(targets)
        self.weights = weights

    def loss(self, x, y):
        assert y.shape[0] == len(self.targets), "y must have same length as targets"
        mse_values = None
        for i, (w, t) in enumerate(zip(self.weights, self.targets)):
            l = w * t.loss(x, y[i])
            if mse_values is None:
                mse_values = l
            else:
                mse_values += l
        return mse_values

    def __call__(self, x, y):
        return self.loss(x, y)


class HeboOptimisationWrapper:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.space = DesignSpace().parse(cfg)

    def run(
        self,
        y: np.ndarray,
        target: OptimisationTarget,
        N: int,
        n_suggestions: int = 4,
        progress_write: int = 10,
    ):
        opt = HEBO(self.space)
        try:
            for i in range(1, N + 1):
                rec = opt.suggest(n_suggestions=n_suggestions)
                opt.observe(rec, target.loss(x=rec, y=y))
                if i % progress_write == 0:
                    try:
                        print(f"###\niteration {i}/{N}: {opt.y.min()}\n###")
                        print(f"best x: ")
                        print(opt.best_x.iloc[0].to_dict())
                        print(f"best y: {opt.best_y}")
                    except Exception as e:
                        print(f"Error printing progress: {e}")
        except KeyboardInterrupt:
            print("Optimisation interrupted")
            return opt
        print(f"Optimisation finished with: {opt.y.min()} for: {opt.best_x}")
        return opt


class PSOOptimiserWrapper:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg

    def run(self, y: np.ndarray, target: OptimisationTarget):
        optimiser = ps.single.GlobalBestPSO(
            n_particles=self.cfg["n_particles"],
            dimensions=len(self.cfg["bounds"][0]),
            bounds=self.cfg["bounds"],
            options=self.cfg["options"],
        )
        try:
            cost, pos = optimiser.optimize(
                target.loss,
                iters=self.cfg["iters"],
                n_processes=self.cfg.get("n_processes", None),
                y=y,
            )
        except KeyboardInterrupt:
            print("Optimisation interrupted")
            return optimiser.swarm.best_cost, optimiser.swarm.best_pos
        return cost, pos
