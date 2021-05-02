import csv
from functools import partial
from cmtj import CVector, Layer, Junction, ScalarDriver, AxialDriver, NullDriver
import time as tm
from typing import List, Dict, Tuple
from bayes_opt import (BayesianOptimization,
                       SequentialDomainReductionTransformer)
import numpy as np
import csv
from collections import defaultdict
import matplotlib.pyplot as plt

# OeToAm = 79.57747154594
OeToAm = 1


def parse_csv_group(filename):
    with open(filename, "r") as csvfile:
        reader = csv.reader(csvfile, delimiter=',')

        header_row = reader.__next__()
        # decoding err # TODO check
        header_row[0] = header_row[0].replace('\ufeff', '')
        # groups of 2
        groups = [header_row[k:k + 2] for k in range(0, len(header_row), 2)]
        csv_series = [defaultdict(list) for _ in range(len(groups))]
        for data_row in reader:
            for i in range(0, len(data_row), 2):
                if not data_row[i]:
                    continue
                try:
                    csv_series[i // 2][groups[i // 2][0]].append(
                        float(data_row[i]))
                    csv_series[i // 2][groups[i // 2][1]].append(
                        float(data_row[i + 1]))
                except ValueError:
                    raise ValueError(f"Invalid row: {data_row}")
    return csv_series


def optimisation_step(
        H: List[Tuple[float, float, float]],
        target: List[float],
        R_key: str,
        # junction parameters
        Ms: float,
        Ku: float,
        x: float,
        y: float,
        z: float,
        # resistance parameters
        Rxx0: float,
        Rxy0: float,
        AMR: float,
        SMR: float,
        AHE: float,
        damping: float,
        w: float,
        l: float):
    R = simulate_all(H=H,
                     Ms=Ms,
                     Ku=Ku,
                     x=x,
                     y=y,
                     z=z,
                     damping=damping,
                     Rxx0=Rxx0,
                     Rxy0=Rxy0,
                     AMR=AMR,
                     SMR=SMR,
                     AHE=AHE,
                     w=w,
                     l=l,
                     R_key=R_key)
    return -np.sum(np.power(R - target, 2))


def simulate_all(
        H: List[Tuple[float, float, float]],
        R_key: str,
        # junction parameters
        Ms: float,
        Ku: float,
        x: float,
        y: float,
        z: float,
        # resistance parameters
        Rxx0: float,
        Rxy0: float,
        AMR: float,
        SMR: float,
        AHE: float,
        damping: float,
        w: float,
        l: float):
    m = simulate(H=H, Ms=Ms, Ku=Ku, x=x, y=y, z=z, damping=damping)
    w_l = -w / l
    mx2 = np.power(m[:, 0], 2)
    my2 = np.power(m[:, 1], 2)
    Rxx = Rxx0 + (AMR * mx2 + SMR * my2)
    Rxy = Rxy0 + w_l * (AMR + SMR) * m[:, 0] * m[:, 1] + AHE * m[:, 2]
    # fit Rxx and Rxy
    if R_key == "Rxx":
        return Rxx
    else:
        return Rxy


def simulate(H: List[Tuple[float, float, float]], Ms: float, Ku: float,
             x: float, y: float, z: float, damping: float) -> np.ndarray:
    demagTensor = [
        CVector(0., 0., 0.),
        CVector(0., 0., 0.),
        CVector(0., 0., 1.)
    ]
    dipoleTensor = [
        CVector(0., 0., 0.),
        CVector(0., 0., 0.),
        CVector(0., 0., 0.)
    ]
    anis = np.asarray([x, y, z])
    anis = anis / np.linalg.norm(anis)
    l1 = Layer(
        id="free",
        mag=CVector(0., 1., 0.),
        anis=CVector(*anis.tolist()),
        Ms=Ms,
        thickness=2.34e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )
    junction = Junction([l1], "")
    sim_time = 8e-9
    integration_frequency = 4e-12
    steps = int(sim_time / integration_frequency)

    HoePulseAmpl = 1000
    HoeDriver = AxialDriver(
        NullDriver(), NullDriver(),
        ScalarDriver.getStepDriver(0, HoePulseAmpl, 0.0, 1e-11))
    junction.setLayerOerstedFieldDriver("all", HoeDriver)
    junction.setLayerAnisotropyDriver("free",
                                      ScalarDriver.getConstantDriver(Ku))
    m = np.zeros((len(H), steps, 3))
    mode = 'stable'
    ms = []
    for i, Hval in enumerate(H):
        junction.clearLog()
        HDriver = AxialDriver(ScalarDriver.getConstantDriver(Hval[0]),
                              ScalarDriver.getConstantDriver(Hval[1]),
                              ScalarDriver.getConstantDriver(Hval[2]))
        junction.setLayerExternalFieldDriver("all", HDriver)
        junction.runSimulation(sim_time, integration_frequency,
                               integration_frequency)
        log = junction.getLog()
        # for j, v in enumerate(('x', 'y', 'z')):
        #     m[i, :, j] = log[f"free_m{v}"]
        ms.append(
            [log[f'free_mx'][-1], log[f'free_my'][-1], log[f'free_mz'][-1]])

    return np.asarray(ms)
    if mode == "mean":
        return np.mean(m, axis=1)
    elif mode == 'stable':  # return stable state
        return m[:, -1, :]
    else:
        raise ValueError("Unknown return mode for magnetisation")


def fit_junction_parameters(optim_steps: int, org_H_series: List[float],
                            H_series: List[Tuple[float, float, float]],
                            H_key: str, R_series: List[float], R_key: str,
                            const_params: Dict[str, float],
                            pbounds: Dict[str, Tuple[float, float]]):

    # add constant params in advance
    # they are not a subject of optimisation
    opt_fn = partial(optimisation_step,
                     H=H_series,
                     target=np.asarray(R_series, dtype=np.float32),
                     R_key=R_key,
                     **const_params)
    start = tm.time()
    bounds_transformer = SequentialDomainReductionTransformer()
    optimizer = BayesianOptimization(opt_fn,
                                     pbounds=pbounds,
                                     bounds_transformer=bounds_transformer,
                                     random_state=optim_steps)
    try:
        optimizer.maximize(init_points=5, n_iter=150)
    except KeyboardInterrupt:
        pass

    end = tm.time()
    print(f"Optimisation lasted: {end-start:.2f}")
    print(optimizer.max)
    best_fit = optimizer.max["params"]
    simulated_series = simulate_all(H_series,
                                    R_key=R_key,
                                    **best_fit,
                                    **constant_params)
    # plot
    plot_fit_result(best_fit,
                    org_H_series,
                    R_series,
                    simulated_series,
                    H_key=H_key,
                    R_key=R_key)


def plot_fit_result(optim_params, x_data, target_series, simulated_series,
                    H_key: str, R_key: str):
    with plt.style.context(['science', 'no-latex']):
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.plot(x_data, target_series, "--*", color='g', label='experiment')
        ax.plot(x_data, simulated_series, "--.", color='r', label='fit')
        text_str = "Params:"
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        for k, v in optim_params.items():
            text_str += f"\n{k}: {v:.3f}"
        ax.text(0.05,
                0.95,
                text_str,
                transform=ax.transAxes,
                fontsize=14,
                verticalalignment='top',
                bbox=props)
        ax.set_xlabel(H_key)
        ax.set_ylabel(R_key)
        ax.legend()
        fig.savefig(f"{H_key}_{R_key}.png")


def fit_non_saturated_field(optim_steps: int, series: Dict[str, List[float]],
                            const_params: Dict[str, float],
                            pbounds: Dict[str, Tuple[float, float]]):
    H_series = []
    # fit only a specific series
    if "Hx" in series:
        H_key = "Hx"
        H_series = [(OeToAm * x, 0, 0) for x in sorted(series["Hx"])]
    elif "Hy" in series:
        H_key = "Hy"
        H_series = [(0, OeToAm * y, 0) for y in sorted(series["Hy"])]
    elif "H45" in series:
        H_key = "H45"
        H_series = [(OeToAm * h * np.sqrt(2) / 2, OeToAm * h * np.sqrt(2) / 2,
                     0) for h in sorted(series["H45"])]
    else:
        raise ValueError("Cannot infer the H sweep!")

    if "Rxx" in series:
        R_key = "Rxx"
    elif "Rxy" in series:
        R_key = "Rxy"
    else:
        raise ValueError("Cannot find resistance key in series!")
    fit_junction_parameters(optim_steps=optim_steps,
                            org_H_series=series[H_key],
                            H_series=H_series,
                            H_key=H_key,
                            R_series=series[R_key],
                            R_key=R_key,
                            const_params=const_params,
                            pbounds=pbounds)


if __name__ == "__main__":
    pbounds = {
        'Ms': (0.2, 2.),
        'Ku': (10e3, 900e3),
        # 'x': (0., 1.),
        # 'y': (0., 1.),
        # 'z': (0., 1.),
        'Rxx0': (0.1, 300.),
        # 'Rxy0': (-50, 5),
        # 'AHE': (-50, 50),
        'SMR': (-12., -5),
        'AMR': (-0.9, -0.1),
        'damping': (0.01, 0.2)
    }

    constant_params = {
        'Rxy0': 0.0,
        'AHE': 0.0,
        # 'SMR': -8.7,
        # 'AMR': -0.28769,
        'w': 20,
        'l': 30,
        'x': 0,
        'y': 0,
        'z': 1
    }
    steps = 150
    series_groups = parse_csv_group("5360_59_rx_ry_field_sweep.csv")
    for series in series_groups:
        if 'Rxy' in series or 'Hx' in series:
            continue
        fit_non_saturated_field(steps,
                                series,
                                const_params=constant_params,
                                pbounds=pbounds)
