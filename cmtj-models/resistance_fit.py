import numpy as np
from numpy.lib.function_base import angle
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
from typing import List
from functools import partial
import csv
from collections import defaultdict
import inspect


def calculate_Rxx(phi: float, theta: float, Rxx0: float, AMR: float,
                  SMR: float):
    return Rxx0 + 0.5 * (AMR + SMR) * (np.sin(theta)**2) + 0.5 * (
        AMR - SMR) * (np.sin(theta)**2) * np.cos(2 * phi)


def calculate_Rxy(phi: float, theta: float, Rxy0: float, AHE: float,
                  AMR: float, SMR: float):
    return Rxy0 + 0.5 * AHE * np.cos(theta) + 0.5 * (
        AMR + SMR) * np.sin(theta)**2 * np.sin(2 * phi)


def calculate_Rxx_const_phi(phi: float, x: List[float], Rxx0: float,
                            AMR: float, SMR: float):
    return calculate_Rxx(phi, x, Rxx0, AMR, SMR)


def calculate_Rxx_const_theta(theta: float, x: List[float], Rxx0: float,
                              AMR: float, SMR: float):
    return calculate_Rxx(x, theta, Rxx0, AMR, SMR)


def calculate_Rxy_const_theta(theta: float, x: List[float], Rxy0: float,
                              AHE: float, AMR: float, SMR: float):
    return calculate_Rxy(x, theta, Rxy0, AHE, AMR, SMR)


def calculate_Rxy_const_phi(phi: float, x: List[float], Rxy0: float,
                            AHE: float, AMR: float, SMR: float):
    return calculate_Rxy(phi, x, Rxy0, AHE, AMR, SMR)


def parse_csv_group(filename):
    with open(filename, "r") as csvfile:
        reader = csv.reader(csvfile, delimiter=',')

        header_row = reader.__next__()
        static = reader.__next__()
        # decoding err # TODO check
        header_row[0] = header_row[0].replace('\ufeff', '')
        # groups of 2
        groups = [header_row[k:k + 2] for k in range(0, len(header_row), 2)]
        static_groups = [static[k:k + 2] for k in range(0, len(static), 2)]
        static_keys = [g[0].split(" = ")[0].strip() for g in static_groups]
        static_vals = [float(g[0].split(" = ")[1]) for g in static_groups]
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
                    csv_series[i // 2][static_keys[i // 2]].append(
                        static_vals[i // 2])
                except ValueError:
                    raise ValueError(f"Invalid row: {data_row}")
    return csv_series


def format_graph(series, opt_fn, res_key, angle_key, static_angle_tuple):
    try:
        popt, pstd = curve_fit(opt_fn,
                               xdata=np.deg2rad(series[angle_key]),
                               ydata=series[res_key])
    except ValueError:
        print(series[res_key])
        raise ValueError("Invalid data!")
    arg_vals = inspect.getfullargspec(opt_fn).args
    text_str = ""
    for k, v in zip(arg_vals[1:], popt):
        text_str += f"{k}={v:.3f}\n"
    text_str = text_str[:-2]
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(series[angle_key], series[res_key], "--.", label='experiment')
    ax.plot(series[angle_key],
            opt_fn(np.deg2rad(series[angle_key]), *popt.tolist()),
            label='fit')
    ax.text(0.05,
            0.95,
            text_str,
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment='top',
            bbox=props)
    ax.set_xlabel(angle_key)
    ax.set_ylabel(res_key)
    ax.legend()
    fig.savefig(
        f"{static_angle_tuple[0]}_{static_angle_tuple[1]}_{res_key}.png")


def fit_saturated_field_angle(series):
    tuniq = np.unique(series["theta"])
    puniq = np.unique(series["phi"])
    key = None
    if len(tuniq) == 1:
        # theta is const
        theta_val = tuniq[0]
        if 'Rxy' in series:
            key = "Rxy"
            opt_fn = partial(calculate_Rxy_const_theta, theta_val)
        elif 'Rxx' in series:
            key = "Rxx"
            opt_fn = partial(calculate_Rxx_const_theta, theta_val)
        else:
            raise ValueError("No Rxx nor Rxy found in keys!")

        format_graph(series=series,
                     opt_fn=opt_fn,
                     res_key=key,
                     angle_key="phi",
                     static_angle_tuple=("theta", theta_val))

    elif len(puniq) == 1:
        # phi is const
        phi_val = puniq[0]
        if 'Rxy' in series:
            key = "Rxy"
            opt_fn = partial(calculate_Rxy_const_phi, phi_val)
        elif 'Rxx' in series:
            key = "Rxx"
            opt_fn = partial(calculate_Rxx_const_phi, phi_val)
        else:
            raise ValueError("No Rxx nor Rxy found in keys!")

        format_graph(series=series,
                     opt_fn=opt_fn,
                     res_key=key,
                     angle_key="theta",
                     static_angle_tuple=("phi", phi_val))

    else:
        raise ValueError("Unknown sweep!")


def optimise_experiment():
    csv_groups = parse_csv_group("5360_59_rx_ry_angle_sweep.csv")
    for series in csv_groups:
        fit_saturated_field_angle(series)


if __name__ == "__main__":
    optimise_experiment()