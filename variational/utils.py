import glob
import os
from collections import Counter
from typing import Dict, List

import joblib
import numpy as np
import torch
import ujson as json
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from tqdm.notebook import tqdm

VAREPS = 1e-12


def abs_diff_fn(y_hat, y):
    return torch.abs(y_hat - y) / torch.abs(y + VAREPS)


def minimise_loss(loss_fn, pair_keys, bs, y, y_hat):
    new_gt_tensor = {k: y[k] for k in y}  # copy the original
    for bi in range(bs):  # iterate over batch size
        rows, cols = compute_assignment(
            y_=[y_hat[k][bi] for k in pair_keys[0]],
            gt_=[y[k][bi] for k in pair_keys[0]],
            loss=loss_fn,
        )
        if rows[0] != cols[0]:  # else the GT stays the same
            # swap the arr keys
            for a, b in pair_keys:
                new_gt_tensor[a][bi] = y[b][bi]
                new_gt_tensor[b][bi] = y[a][bi]
    return new_gt_tensor


def compute_assignment(loss, y_, gt_):
    with torch.no_grad():
        cost_matrix = np.zeros((len(y_), len(gt_)))
        for i, y_hat in enumerate(y_):
            for j, g in enumerate(gt_):
                cost_matrix[i, j] = loss(y_hat, g).item()
        row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=False)
        return row_ind, col_ind


def evaluate_model_regression(model, in_keys, test_dataloader):
    avg_difference = Counter()
    count = 0
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        for inp in test_dataloader:
            out = model(inp["spectrum"].to(model_device)).cpu()
            gt_ = inp["gt_tensor"].cpu()
            for i in range(inp["spectrum"].shape[0]):
                batch_out = out[i]
                gt_out = gt_[i]
                for j, k in enumerate(in_keys):
                    true_value = gt_out[j]
                    out_value = batch_out[j]
                    diff = 100 * abs(true_value - out_value) / abs(true_value + VAREPS)
                    avg_difference[k] += (diff).sum()

            count += inp["spectrum"].shape[0]
    print("Average Difference")
    for k in avg_difference:
        avg_difference[k] /= count
        print(f"{k} => {avg_difference[k]:.2f}%")


def evaluate_model(model, pair_keys, in_keys, test_dataloader, key_heads):
    avg_difference = Counter()
    count = 0
    accuracy = Counter()
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        for inp in test_dataloader:
            out = model(inp["spectrum"].to(model_device))
            gt_ = inp["gt_tensor"]
            out2 = {k: out[k].argmax(dim=1).cpu() for k in in_keys}
            gt_ = minimise_loss(
                bs=inp["spectrum"].shape[0],
                y=gt_,
                y_hat=out2,
                loss_fn=abs_diff_fn,
                pair_keys=pair_keys,
            )
            for k in in_keys:
                out_tensor = out[k].argmax(dim=1).cpu().numpy()
                true_tensor = gt_[k].cpu().numpy()
                true_value = np.asarray([key_heads[k][tt] for tt in true_tensor])
                out_value = np.asarray([key_heads[k][ot] for ot in out_tensor])
                diff = 100 * abs(true_value - out_value) / abs(true_value + VAREPS)
                avg_difference[k] += (diff).sum()
                accuracy[k] += (true_tensor == out_tensor).sum()

            count += inp["spectrum"].shape[0]
    print("Average Difference")
    for k in avg_difference:
        avg_difference[k] /= count
        print(f"{k} => {avg_difference[k]:.2f}%")
    print("Accuracy")
    for k in accuracy:
        print(f"{k} => {accuracy[k] / count * 100:.2f}%")


def prepare_scalers(
    suffix, full_keys: Dict[str, List[float]], limited_keys: Dict[str, List[float]]
):
    input_scaler = StandardScaler()
    target_scaler_7 = StandardScaler()
    target_scaler_4 = StandardScaler()
    # read all the GT data
    output_data_7 = []
    output_data_4 = []
    input_scaler_name = f"./data/input_scaler{suffix}.pkl"
    if os.path.exists(input_scaler_name):
        print("Found existing scalers, skipping scaler creation ...")
        return
    for fn in glob.glob(f"./data/GT{suffix}/*.json"):
        data = json.load(open(fn, "r"))

        output_data_7.append([data["variable_params"][k] for k in full_keys])
        output_data_4.append([data["variable_params"][k] for k in limited_keys])

    input_data = []
    for fn in tqdm(glob.glob(f"./data/spectra{suffix}/*.npz")):
        data = np.load(fn)
        input_data.append(data["spectrum"].flatten())

    input_scaler.fit(input_data)
    target_scaler_7.fit(output_data_7)
    target_scaler_4.fit(output_data_4)
    joblib.dump(input_scaler, input_scaler_name)
    joblib.dump(target_scaler_4, f"./data/target_scaler_4{suffix}.pkl")
    joblib.dump(target_scaler_7, f"./data/target_scaler_7{suffix}.pkl")
