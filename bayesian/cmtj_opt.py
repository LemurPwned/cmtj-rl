from typing import List

import numpy as np
import pandas as pd
from global_opt import OptimisationTarget
from basic_simulations import simulate_pimm_x, simulate_sb
from itertools import groupby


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


def compute_pimm_mse(target, Hranges, **kwargs):
    spectrum, freqs, _ = simulate_pimm_x(
        Hranges,
        **kwargs,
        max_frequency=1.1 * max(target),
    )
    # get maximum value of the frequency spectrum
    H_resonance_indx = np.argmax(spectrum[:, 1:], axis=1)
    freqs_resonance = freqs[H_resonance_indx] / 1e9
    return ((target / 1e9 - freqs_resonance) ** 2).sum()


def compute_sb_mse(target, Hranges, **kwargs):
    data = simulate_sb(Hranges, **kwargs)

    # if there are multiple layers, and target is a single list
    # we need to take the closest resonance
    mse = 0
    if len(data["frequency"]) < len(target):
        return float("inf")

    # more half of the frequencies are degenerate
    if len(np.unique(data["frequency"])) < (len(data["frequency"]) / 2):
        return float("inf")

    for i, (_, f) in enumerate(
        groupby(zip(data["Hmag"], data["frequency"]), key=lambda x: x[0])
    ):
        # f is a list of tuples (Hmag, frequency)
        mse += min([((target[i] / 1e9 - f_[1]) ** 2).sum() for f_ in f])

    return mse


class SBTarget(OptimisationTarget):
    def __init__(self, Hranges) -> None:
        super().__init__()
        self.Hranges = Hranges
        self.name_order = [
            "Ms1",
            "Ms2",
            "Ku1",
            "Ku2",
            "Ks1",
            "Ks2",
            "K1phi",
            "K2phi",
            "J",
            "Htheta",
            "Hphi",
        ]

    def loss(self, x, y):
        param_values = x
        if isinstance(x, pd.DataFrame):
            param_values = x.to_dict("records")
        elif isinstance(x, np.ndarray) or isinstance(x, list):
            new_param_vals = []
            for param_set in x:
                assert len(param_set) == len(
                    self.name_order
                ), f"{len(param_set)} != {len(self.name_order)}"
                new_param_vals.append(dict(zip(self.name_order, param_set)))
            param_values = new_param_vals
        else:
            raise ValueError(f"Cannot handle type {type(x)}")
        mse_vals = []
        for param_set in param_values:
            mse_vals.append(
                compute_sb_mse(
                    # y, self.Hranges, **dict(zip(self.cfg["names"], x_))
                    y,
                    self.Hranges,
                    **param_set,
                )
            )
        return np.asarray(mse_vals)


class PimmTarget(OptimisationTarget):
    def __init__(self, Hranges) -> None:
        super().__init__()
        self.Hranges = Hranges
        self.name_order = [
            "Ms1",
            "Ms2",
            "Ku1",
            "Ku2",
            "K1theta",
            "K2theta",
            "K1phi",
            "K2phi",
            "J",
            "alpha",
            "Htheta",
            "Hphi",
        ]

    def loss(self, x, y):
        param_values = x
        if isinstance(x, pd.DataFrame):
            param_values = x.to_dict("records")
        elif isinstance(x, np.ndarray):
            new_param_vals = []
            for param_set in x:
                assert len(param_set) == len(
                    self.name_order
                ), f"{len(param_set)} != {len(self.name_order)}"
                new_param_vals.append(dict(zip(self.name_order, param_set)))
            param_values = new_param_vals
        mse_vals = []
        for param_set in param_values:
            mse_vals.append(
                compute_pimm_mse(
                    y,
                    self.Hranges,
                    **param_set,
                )
            )
        return np.asarray(mse_vals)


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
