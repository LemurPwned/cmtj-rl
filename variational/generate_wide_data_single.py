import os
import random
import uuid
from collections import defaultdict
from functools import partial
from itertools import product
from pathlib import Path
from typing import List

import numpy as np
from cmtj import AxialDriver, CVector, Junction, Layer, ScalarDriver
from cmtj.utils import FieldScan
from cmtj.utils.procedures import PIMM_procedure, ResistanceParameters
from scipy.interpolate import LinearNDInterpolator

MODE = "INVARIANT"


def simulate_loop(
    Hmax: float,
    Htheta: float,
    Hphi: float,
    Ms1: float,
    Ku1: float,
    th1: float,
    N: int = 30,
    alpha: float = 1e-5,
    K1theta: float = 0,
    K1phi: float = 0,
) -> Junction:
    demagTensor = [
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 1.0),
    ]
    Kdir1 = FieldScan.angle2vector(K1theta, K1phi)
    Hscan, Hvecs = FieldScan.amplitude_scan(-Hmax, Hmax, N, Htheta, Hphi)
    # Hscan = np.concatenate((Hscan, Hscan[::-1]))
    # Hvecs = np.concatenate((Hvecs, -Hvecs[::-1]))
    layer_free = Layer(
        id="free",
        mag=Kdir1,
        anis=Kdir1,
        Ms=Ms1,
        thickness=th1,
        cellSurface=0,
        demagTensor=demagTensor,
        damping=alpha,
    )

    j = Junction([layer_free])
    j.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    m_h_loop = defaultdict(list)
    normalising_factor = np.sum([layer.thickness * layer.Ms for layer in j.layers])
    for i, H in enumerate(Hvecs):
        j.clearLog()
        j.setLayerExternalFieldDriver(
            "all",
            AxialDriver(
                ScalarDriver.getConstantDriver(H[0]),
                ScalarDriver.getConstantDriver(H[1]),
                ScalarDriver.getConstantDriver(H[2]),
            ),
        )
        j.runSimulation(12e-9, 1e-13, 1e-13)
        log = j.getLog()
        m_traj = np.asarray(
            [
                np.asarray(
                    [
                        log[f"{layer.id}_mx"],
                        log[f"{layer.id}_my"],
                        log[f"{layer.id}_mz"],
                    ]
                )
                * layer.thickness
                * layer.Ms
                / normalising_factor
                for layer in j.layers
            ]
        )
        m = m_traj[:, :, -100:]  # all layers, all x, y, z, last 100 steps
        m = np.mean(m, axis=-1)  # average over time
        m = np.mean(m, axis=0)  # average over layers
        m_h_loop["H"].append(Hscan[i])
        m_h_loop["mx"].append(m[0])
        m_h_loop["my"].append(m[1])
        m_h_loop["mz"].append(m[2])
    return m_h_loop


def simulate_pimm(
    Hvecs: list[CVector],
    Ms1: float,
    Ku1: float,
    th1: float,
    alpha: float = 1e-5,
    K1theta: float = 0,
    K1phi: float = 0,
    max_frequency: float = 40e9,
) -> Junction:
    demagTensor = [
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 1.0),
    ]
    Kdir1 = FieldScan.angle2vector(K1theta, K1phi)

    layer_free = Layer(
        id="free",
        mag=Kdir1,
        anis=Kdir1,
        Ms=Ms1,
        thickness=th1,
        cellSurface=0,
        demagTensor=demagTensor,
        damping=alpha,
    )

    j = Junction([layer_free])
    j.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    rp = ResistanceParameters(
        Rxx0=100, Rxy0=1, Rsmr=-0.46, Rahe=-2.7, Ramr=-0.24, l=30, w=20
    )
    spectrum, freqs, _ = PIMM_procedure(
        j,
        Hvecs,
        1e-13,
        resistance_params=[rp],
        Hoe_excitation=5e2,
        simulation_duration=12e-9,
        max_frequency=max_frequency,
        full_output=False,
    )
    return spectrum, freqs


def generate_loops(
    variable_params: dict,
    *,
    Nfield,
    Hmax,
    th1: float,
    Htheta: float,
    Hphi: float,
    alpha: float = 1e-5,
    K1phi: float = 0,
):
    arg_dict = locals()
    loop = simulate_loop(
        Hmax=Hmax,
        Htheta=Htheta,
        Hphi=Hphi,
        th1=th1,
        N=Nfield,
        alpha=alpha,
        K1phi=K1phi,
        **variable_params,
    )
    Hscan, Hvecs = FieldScan.amplitude_scan(
        -Hmax,
        Hmax,
        Nfield,
        Htheta,
        Hphi,
    )
    spectrum, freqs = simulate_pimm(
        Hvecs=Hvecs,
        th1=th1,
        alpha=alpha,
        K1phi=K1phi,
        max_frequency=60e9,
        **variable_params,
    )

    # return Z, freqs
    shared = uuid.uuid4().hex
    print("Got result", shared)
    np.savez(
        dr / spectra_name / f"{shared}.npz",
        loop=loop,
        spectrum=spectrum,
        arg_dict=arg_dict,
    )
    return shared


def simulate_and_interpolate(
    variable_params: dict,
    *,
    Nfield,
    Hmax,
    max_f,
    Ninter,
    th1: float,
    alpha: float = 1e-5,
    K1phi: float = 0,
):
    arg_dict = locals()
    spectra = []
    Hscan, Hvecs = FieldScan.amplitude_scan(
        -Hmax,
        Hmax,
        Nfield,
        Htheta,
        Hphi,
    )
    spectrum, freqs = simulate_pimm(
        Hvecs=Hvecs,
        th1=th1,
        alpha=alpha,
        K1phi=K1phi,
        max_frequency=max_f,
        **variable_params,
    )

    Horg, Forg = np.meshgrid(Hscan, freqs)
    interpol = LinearNDInterpolator(
        points=np.stack((Horg.ravel(), Forg.ravel()), axis=-1),
        values=10 * np.log10(spectrum.T).ravel(),
    )
    input_field = np.linspace(-Hmax, Hmax, Ninter)
    input_freq = np.linspace(0, max_f, Ninter)
    H, F = np.meshgrid(input_field, input_freq)
    Z = interpol(H.ravel(), F.ravel())
    Z = Z.reshape(H.shape)
    spectra.append(Z)

    Hscan, Hvecs = FieldScan.theta_scan(
        0,
        90,
        Nfield,
        50e3,
        0,
    )
    spectrum, freqs = simulate_pimm(
        Hvecs=Hvecs,
        th1=th1,
        alpha=alpha,
        K1phi=K1phi,
        max_frequency=10e9,
        **variable_params,
    )
    spectra.append(spectrum.T)

    # return Z, freqs
    shared = uuid.uuid4().hex
    print("Got result", shared)
    np.savez(
        dr / spectra_name / f"{shared}.npz",
        spectrum_1=spectra[0],
        spectrum_2=spectra[1],
        arg_dict=arg_dict,
    )
    return shared


def product_dict(inp):
    return (dict(zip(inp.keys(), values)) for values in product(*inp.values()))


def invariant_param_generation():
    """Skips symmetric layers"""
    Ms = np.linspace(0.2, 2.0, 20)
    Ku = np.linspace(5e3, 5e7, 20)
    K1theta = [0, 90, 45]
    all_tuples = list(product(Ms, Ku, K1theta))
    param_dicts = [
        {k: v for k, v in zip(["Ms1", "Ku1", "K1theta"], pair)} for pair in all_tuples
    ]
    # add small noise
    # for d in param_dicts:
    #     d["Ms1"] += np.random.normal(0, 0.01)
    #     d["Ku1"] += np.random.normal(0, 1e3)

    return param_dicts


if __name__ == "__main__":
    import shutil
    from multiprocessing import Pool

    np.random.seed(42)

    dr = Path("./data")
    spectra_name = "single-layer-loops"
    shutil.rmtree(dr / spectra_name, ignore_errors=True)
    os.makedirs(dr, exist_ok=True)
    os.makedirs(dr / spectra_name, exist_ok=True)

    Htheta = 90
    Hphi = 45
    Nfield = 60
    constant_params = dict(
        th1=1.0e-9,
        Hmax=1000e3,
        max_f=60e9,
        Ninter=80,
        K1phi=0,
        alpha=5e-3,
    )
    MODE = "loops"
    """Param order is
    Hvecs: List[CVector],
    Ms1: float,
    th1: float,
    alpha: float = 1e-5,
    K1theta: float = 0,
    K1phi: float = 0,
    max_frequency: float = 40e9,
    """
    iterable_dicts = invariant_param_generation()
    if MODE == "spectrum":
        print("Done with shuffling")
        base_fn = partial(
            simulate_and_interpolate,
            Nfield=Nfield,
            **constant_params,
        )
        print("Generating layer invariant parameters...")

    elif MODE == "loops":
        del constant_params["Ninter"]
        del constant_params["max_f"]
        base_fn = partial(
            generate_loops,
            Nfield=Nfield,
            **constant_params,
            Htheta=Htheta,
            Hphi=Hphi,
        )
    print(f"Converted to list of len {len(iterable_dicts)}")
    with Pool(48) as pool:
        results = pool.map_async(base_fn, iterable_dicts)
        for i, out in enumerate(results.get()):
            print("Got result", i, out, flush=True)
