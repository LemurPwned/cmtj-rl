import time as tm
from functools import partial
from itertools import repeat
from multiprocessing import Pool

import numpy as np
from bayes_opt import (BayesianOptimization,
                       SequentialDomainReductionTransformer)
from cmtj import (AxialDriver, CVector, Junction, Layer, NullDriver,
                  ScalarDriver)
from scipy.optimize import curve_fit
from tests.parameter_search.utils import compute_VSD
from tqdm import tqdm

TtoAm = 795774.715459


def lorentz_fit(H, dH, Hr, Va, Vs, Vb):
    dH2 = (dH**2)
    HHr = H - Hr
    denom = 4 * (HHr**2) + dH2
    nom = Va * HHr * dH + Vs * dH2
    return Vb + nom / denom


def fit_curve_range_exp(H_series, H_map, i_start=1):
    """
    This is fit using the experiemnt data
    """
    Hrs = []
    for h_indx, H_s in enumerate(H_series):
        H_T = H_s[i_start:] * 1000 / (4 * np.pi) / TtoAm
        popt, pcov = curve_fit(lorentz_fit,
                               xdata=H_T,
                               ydata=H_map[h_indx, i_start:],
                               p0=(0.1, 0.12, 0, 0, 0))
        dH, Hr, Va, Vs, Vb = popt
        Hrs.append(Hr)
    return Hrs


def fit_curve_range_sim(H_vals, freq_series):
    """
    This is using the sim data
    """
    Hrs = []
    for freq_plot in freq_series:
        popt, _ = curve_fit(lorentz_fit,
                            xdata=H_vals,
                            ydata=freq_plot,
                            p0=(0.1, 0.12, 0.1, 0.1, 0.1))
        dH, Hr, Va, Vs, Vb = popt
        Hrs.append(Hr)
    return Hrs


def single_frequency_simulation(freq,
                                H_vals,
                                Ms,
                                Ku,
                                Hoe,
                                damping=0.035,
                                anis=[0, 0, 1]):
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

    l1 = Layer(
        id="free",
        mag=CVector(1., 1., 0.),
        anis=CVector(*anis),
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
    vsd_sets = []
    for H in H_vals:
        junction.clearLog()
        junction.setLayerOerstedFieldDriver(
            "free",
            AxialDriver([
                NullDriver(),
                ScalarDriver.getSineDriver(0, Hoe, freq, 0),
                NullDriver()
            ]))
        junction.setLayerExternalFieldDriver(
            "free",
            AxialDriver([
                ScalarDriver.getConstantDriver(H * np.sqrt(2) / 2),
                ScalarDriver.getConstantDriver(H * np.sqrt(2) / 2),
                NullDriver()
            ]))
        junction.runSimulation(10e-9, 1e-12, 1e-12, persist=False)
        log = junction.getLog()
        vsd = compute_VSD(log, frequency=freq, power=1)
        vsd_sets.append(vsd)
    return freq, vsd_sets


def compute_VSD_curves(frequencies,
                       H_vals,
                       Ms=0.3,
                       Ku=10e3,
                       Hoe=5e3,
                       damping=0.035,
                       anis=[0, 0, 1]):
    with Pool(4) as pool:
        results = pool.starmap(
            single_frequency_simulation,
            zip(frequencies, repeat(H_vals), repeat(Ms), repeat(Ku),
                repeat(Hoe), repeat(damping), repeat(anis)))
        freqs, freq_sets = zip(*results)
        freqs, freq_sets = zip(*sorted(zip(freqs, freq_sets)))
    return freq_sets


def run_Bayes_optim(H_vals, frequencies, experiment_fh_curve):
    def find_MSE(org_curve, frequencies, H_vals, Ku, Ms, Hoe, damping=0.035):
        freq_sets = compute_VSD_curves(frequencies,
                                       H_vals,
                                       Ku=Ku,
                                       Ms=Ms,
                                       Hoe=Hoe,
                                       anis=[0, 0, 1],
                                       damping=damping)
        try:
            Hrs = fit_curve_range_sim(H_vals / TtoAm, freq_sets)
        except:
            return -999999999
        Hrs = np.asarray(Hrs)
        if not np.all(np.isfinite(Hrs)):
            return -999999999
        return -np.sum(np.power(Hrs - org_curve, 2))

    pbounds = {
        'Ms': (0.3, 2),
        'Ku': (0, 900e3),
        'Hoe': (5, 20e3),
        'damping': (0.03, 0.1),
        'x': (0, 1),
        'y': (0, 1),
        'z': (0, 1)
    }

    opt_fn = partial(
        find_MSE,
        org_curve=experiment_fh_curve,
        frequencies=frequencies,
        #  Hoe=5e3,
        H_vals=H_vals)

    start = tm.time()
    bounds_transformer = SequentialDomainReductionTransformer()
    optimizer = BayesianOptimization(opt_fn,
                                     pbounds,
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
