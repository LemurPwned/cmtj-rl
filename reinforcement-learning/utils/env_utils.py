import numpy as np


def create_bins(params: dict) -> dict:
    for k, v in params.items():
        params[k]["bins"] = np.linspace(v["min"], v["max"], v["disc"], endpoint=True)
        # enter increase value
        params[k]["inc"] = np.abs(params[k]["bins"][1] - params[k]["bins"][0])
    return params


def _min_max_unnormalise(x, min_val, max_val):
    return (x + 1) * (max_val - min_val) / 2 + min_val


def _nonegative_max_unnormalise(x, max_val):
    return (x + 1) * max_val / 2
