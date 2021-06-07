import pandas as pd
import numpy as np
import re
from itertools import repeat


def compute_magnetoresistance(simulation_log,
                              tag,
                              Rx0,
                              Ry0,
                              AMR,
                              SMR,
                              AHE,
                              ratio=3 / 2):
    mx = np.asarray(simulation_log[f"{tag}_mx"])
    my = np.asarray(simulation_log[f"{tag}_my"])
    mz = np.asarray(simulation_log[f"{tag}_mz"])
    Rx = Rx0 + AMR * np.power(mx, 2) + SMR * np.power(my, 2)
    Ry = Ry0 + 0.5 * AHE * mz + (-ratio * AMR + ratio * SMR) * mx * my
    return Rx, Ry


def compute_VSD(simulation_log, frequency, power, offset=0):
    Rx, _ = compute_magnetoresistance(simulation_log,
                                      "free",
                                      Rx0=100,
                                      Ry0=0,
                                      AMR=10,
                                      SMR=0,
                                      AHE=0)
    avg_res = np.mean(Rx[len(Rx) // 2])
    current = np.sqrt(power / avg_res) * np.sin(
        2 * np.pi * frequency * np.asarray(simulation_log['time']) + offset)
    return np.mean(Rx * current)


def read_experiment_data(filename: str):
    with open(filename, "r") as f:
        lines = f.readlines()

    # 0 row is Field, V, alternating
    # 1 is the unit
    # 2 row is some text data
    # 3 onwards is the data, in N pairs of columns
    info_data = lines[2].split("\t")
    # freqs =
    data = [l.replace("\n", "").split("\t") for l in lines[3:] if l != "\n"]
    data = np.asarray(data, np.float32).T
    lines = [l for l in lines if l != "\n"]
    rgx = re.compile(
        r'(Vb_-?[0-9]+_mV)(.+)(f_[0-9]+\.[0-9]+_GHz)(.+)(A_-?[0-9]+_d)')

    df = None
    if len(info_data) % 2 != 0:
        raise ValueError("Columns invalid, not in pairs")
    Hf_map = []
    f_indx = []
    H_series = []
    for i in range(len(info_data) // 2):
        info = info_data[i * 2]
        # print(info)
        m = rgx.search(info)
        v = m.group(1).replace("Vb_", "").replace("_mV", "")
        f = m.group(3).replace("f_", "").replace("_GHz", "")
        ang = m.group(5).replace("A_", "").replace("_d", "")

        H = data[2 * i, :]
        V = data[(2 * i) + 1, :]
        Hf_map.append(V.tolist())
        f_indx.append(float(f))
        H_series.append(H)
        tdf = pd.DataFrame.from_dict({
            "V": V,
            "H": H,
            "Vb": repeat(float(v), len(H)),
            "f": repeat(float(f), len(H)),
            "ang": repeat(float(ang), len(H))
        })
        if df is None:
            df = tdf
        else:
            df = pd.concat([df, tdf], ignore_index=True)

    Hf_map = np.asarray(Hf_map)

    return H_series, Hf_map
