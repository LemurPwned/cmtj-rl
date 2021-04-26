from functools import partial
from cmtj import CVector, Layer, Junction, ScalarDriver, AxialDriver
import time as tm
from typing import List, Dict
import logging
from bayes_opt import (BayesianOptimization,
                       SequentialDomainReductionTransformer)
import numpy as np
from scipy.optimize import curve_fit
import pandas as pd


def calculate_resistance(m: np.ndarray, Rx0: float, Ry0: float, AMR: float,
                         SMR: float, AHE: float, w: float, l: float):
    w_l = -w / l
    mx2 = np.power(m[:, 0], 2)
    my2 = np.power(m[:, 1], 2)
    mz2 = np.power(m[:, 2], 2)
    Rxx = Rx0 + (AMR * mx2 + SMR * my2)
    Rxy = Ry0 + w_l * (SMR - AMR) * mx2 * my2 + 0.5 * AHE * mz2
    return Rxx, Rxy


class JunctionOptimiser:
    def __init__(self, pbounds) -> None:
        self.pbounds = pbounds

    def run_optimiser(self, H, target, preset_params):
        opt_fn = partial(self.optimisation_step, target=target, H=H, **preset_params)

        start = tm.time()
        bounds_transformer = SequentialDomainReductionTransformer()
        optimizer = BayesianOptimization(opt_fn,
                                         self.pbounds,
                                         bounds_transformer=bounds_transformer,
                                         random_state=42)
        try:
            optimizer.maximize(init_points=10, n_iter=90)
        except KeyboardInterrupt:
            pass

        end = tm.time()
        print(f"Optimisation lasted: {end-start:.2f}")
        print(optimizer.max)
        return optimizer.max

    def optimisation_step(
        self,
        H: np.ndarray,
        target: List[float],
        **params: Dict[str, float],
    ):
        m = self.simulate(H, *(params[k] for k in ('Ms', 'Ku', 'x', 'y', 'z')))
        return self.loss_function(m, params, target)

    def loss_function(self, m: np.ndarray, params: Dict[str, float],
                      target: List[float]):

        Rxx, _ = calculate_resistance(
            m,
            *(params[k]
              for k in ('Rx0', 'Ry0', 'AMR', 'SMR', 'AHE', 'w', 'l')))

        # fit Rxx and Rxy
        MSE = np.power(Rxx - target, 2)
        return MSE

    def simulate(self, H: np.ndarray, Ms: int, Ku: int, x: float, y: float,
                 z: float) -> np.ndarray:

        demagTensor = [
            CVector(0., 0., 0.),
            CVector(0., 0., 0.),
            CVector(0., 0., 1)
        ]
        dipoleTensor = [
            CVector(0., 0., 0.),
            CVector(0., 0., 0.),
            CVector(0., 0., 0.)
        ]
        damping = 0.01
        l1 = Layer(
            id="free",
            mag=CVector(1., 1., 0.),
            anis=CVector(x, y, z),
            Ms=Ms,
            thickness=1e-9,
            cellSurface=7e-10 * 7e-10,
            damping=damping,
            demagTensor=demagTensor,
            dipoleTensor=dipoleTensor,
        )

        junction = Junction([l1], "")
        junction.setLayerAnisotropyDriver("free",
                                          ScalarDriver.getConstantDriver(Ku))
        m = np.zeros((len(H), 3))
        for i, Hval in enumerate(H):
            junction.setLayerExternalFieldDriver(
                "free",
                AxialDriver(ScalarDriver.getConstantDriver(Hval[0]),
                            ScalarDriver.getConstantDriver(Hval[1]),
                            ScalarDriver.getConstantDriver(Hval[2])))
            junction.runSimulation(4e-9, 4e-12, 4e-12)
            log = junction.getLog()
            for j, v in enumerate(('x', 'y', 'z')):
                m[i, j] = log[f"free_m{v}"][-1]
        return m


if __name__ == "__main__":
    pbounds = {
        'Ms': (0.3, 2),
        'Ku': (0, 900e3),
        'damping': (0.03, 0.1),
        'x': (0, 1),
        'y': (0, 1),
        'z': (0, 1),
        'Rx0': (10, 300),
        'Ry0': (0, 10),
        'SMR': (-10, 10),
        'AMR': (-10, 10),
        'AHE': (-5, 5)
    }
    df = pd.read_csv("phi0_test.csv", sep=",")
    
    H = np.zeros((len(df), 3))
    H[:, 0] = df['Hx'].values
    H[:, 1] = df['Hy'].values
    target = df['Rxx']
    opt = JunctionOptimiser(pbounds)
    opt.run_optimiser(H=H, target=target, preset_params={'w': 30, 'l': 100})
