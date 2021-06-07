TtoAm = 795774.715459

from tests.parameter_search.fitting import compute_VSD_curves, run_Bayes_optim, fit_curve_range_sim, fit_curve_range_exp
from tests.parameter_search.utils import read_experiment_data
import numpy as np
import matplotlib.pyplot as plt


def run_scan():
    # read the experiment data
    filename = "tests/parameter_search/5369_26_2p_alpha_45.txt"
    # filename = "tests/parameter_search/5369_26_4p_alpha_0.txt"
    # optname = "Anis100Damping0_1Oerstedy_axes_all"
    optname = "second_optAnis100Oerstedy"

    experiment_H_series, experiment_Hf_map = read_experiment_data(filename)
    experiment_fH = fit_curve_range_exp(experiment_H_series, experiment_Hf_map)

    H_range = (50, 3.96e3)  # Oe
    H_steps = 50
    H_vals = np.linspace(start=H_range[0],
                         stop=H_range[1],
                         num=H_steps,
                         endpoint=True)

    # convert to A/m
    H_vals = H_vals * 1000 / (4 * np.pi)
    frequencies = np.arange(1, 10) * 1e9
    max_val = run_Bayes_optim(H_vals=H_vals,
                              frequencies=frequencies,
                              experiment_fh_curve=experiment_fH)

    # max_val = {'Ku': 10e3, 'Ms': 0.3 * TtoAm, 'Hoe': 5e3}
    # max_val = {
    #     'params': {
    #         'Hoe': 5.338,
    #         'Ku': 1.797,
    #         'damping': 0.06725,
    #         'Ms': 1.265
    #     }
    # }
    opt_freq_sets = compute_VSD_curves(frequencies, H_vals,
                                       **max_val['params'])
    # plot VSD lines
    fig, ax = plt.subplots(figsize=(12, 12))
    for f_plot, f in zip(opt_freq_sets, frequencies):
        ax.plot(H_vals / TtoAm, f_plot, label=f"{f/1e9:.0f}")
    ax.legend()
    ax.set_xlabel("H [A/m]")
    ax.set_ylabel("Vmix [V]")
    fig.savefig(optname + "_curves.png")

    # plot Hf lines
    sim_Hf = fit_curve_range_sim(H_vals / TtoAm, opt_freq_sets)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.plot(sim_Hf, np.arange(1, 10) * 1e9, '--.', label='fit')
    ax.plot(experiment_fH, np.arange(1, 10) * 1e9, '--.', label='experiment')
    ax.set_xlabel("H [T]")
    ax.set_ylabel("f [GHz]")
    ax.legend()
    _ = ax.set_title(f"f(H_r)")
    fig.savefig(optname + "_fit.png")


# |   iter    |  target   |    Hoe    |    Ku     |    Ms     |  damping  |     x     |     y     |     z     |
# 60      | -0.04942  |  4.891e+0 |  4.926e+0 |  1.411e+0 |  0.08404  |  0.9834   |  0.2395   |  0.4099   |

#   Hoe    |    Ku     |    Ms     |  damping
# 107      | -0.1178   |  5.338e+0 |  1.797e+0 |  1.265e+0 |  0.06725 #
if __name__ == "__main__":
    run_scan()