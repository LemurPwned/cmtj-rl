from typing import List

import numpy as np
import pandas as pd
from global_opt import OptimisationTarget


def compute_Rxx(t, p, Rxx0, AMR, SMR):
    return (
        Rxx0
        + 0.5 * (AMR + SMR) * (np.sin(t) ** 2)
        + 0.5 * (AMR - SMR) * (np.sin(t) ** 2) * np.cos(2 * p)
    )


def compute_Rxy(t, p, Rxy0, AMR, SMR, AHE):
    return (
        Rxy0
        + 0.5 * AHE * np.cos(t)
        + 0.5 * (AMR + SMR) * (np.sin(t) ** 2) * np.sin(2 * p)
    )


class RxxTarget(OptimisationTarget):
    def __init__(self, theta: List[float], phi: List[float]) -> None:
        super().__init__()
        self.theta = np.asarray(theta)
        self.phi = np.asarray(phi)

    def loss(self, x: pd.DataFrame, y):
        Rxx0_, AMR_, SMR_ = x["Rxx0"], x["AMR"], x["SMR"]
        if (
            isinstance(Rxx0_, pd.Series)
            or isinstance(Rxx0_, list)
            or isinstance(Rxx0_, np.ndarray)
        ):
            mse_vals = []
            for Rxx0, AMR, SMR in zip(Rxx0_, AMR_, SMR_):
                y_hat = compute_Rxx(self.theta, self.phi, Rxx0, AMR, SMR)
                mse_vals.append(((y - y_hat) ** 2).sum())
            return np.asarray(mse_vals)
        return compute_Rxx(self.theta, self.phi, Rxx0_, AMR_, SMR_)


class RxyTarget(OptimisationTarget):
    def __init__(self, theta: List[float], phi: List[float]) -> None:
        super().__init__()
        self.theta = np.asarray(theta)
        self.phi = np.asarray(phi)

    def loss(self, x: pd.DataFrame, y):
        Rxy0_, AMR_, SMR_, AHE_ = x["Rxy0"], x["AMR"], x["SMR"], x["AHE"]
        if (
            isinstance(Rxy0_, pd.Series)
            or isinstance(Rxy0_, list)
            or isinstance(Rxy0_, np.ndarray)
        ):
            mse_vals = []
            for Rxx0, AMR, SMR, AHE in zip(Rxy0_, AMR_, SMR_, AHE_):
                y_hat = compute_Rxy(self.theta, self.phi, Rxx0, AMR, SMR, AHE)
                mse_vals.append(((y - y_hat) ** 2).sum())
            return np.asarray(mse_vals)
        return compute_Rxy(self.theta, self.phi, Rxy0_, AMR_, SMR_, AHE_)
