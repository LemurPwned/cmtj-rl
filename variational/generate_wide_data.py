import os
import uuid
from collections import defaultdict
from functools import partial
from itertools import combinations, product
from pathlib import Path
from typing import List

import numpy as np
import ujson as json
from cmtj import AxialDriver, CVector, Junction, Layer, NullDriver, ScalarDriver
from cmtj.utils import FieldScan
from cmtj.utils.procedures import PIMM_procedure, ResistanceParameters
from scipy.interpolate import LinearNDInterpolator

MODE = "INVARIANT"


def simulate_pimm(
    Hvecs: list[CVector],
    Ms1: float,
    Ku1: float,
    Ms2: float,
    Ku2: float,
    th1: float,
    th2: float,
    alpha: float = 1e-5,
    J: float = 1e-8,
    K1theta: float = 0,
    K2theta: float = 0,
    K1phi: float = 0,
    K2phi: float = 0,
    max_frequency: float = 40e9,
    loops: bool = False,
) -> Junction:
    demagTensor = [
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 1.0),
    ]
    Kdir1 = FieldScan.angle2vector(K1theta, K1phi)
    Kdir2 = FieldScan.angle2vector(K2theta, K2phi)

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

    layer_bottom = Layer(
        id="bottom",
        mag=Kdir2,
        anis=Kdir2,
        Ms=Ms2,
        thickness=th2,
        cellSurface=0,
        demagTensor=demagTensor,
        damping=alpha,
    )

    j = Junction([layer_free, layer_bottom])
    j.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j.setLayerAnisotropyDriver("bottom", ScalarDriver.getConstantDriver(Ku2))

    j.setIECDriver("free", "bottom", ScalarDriver.getConstantDriver(J))
    rp = ResistanceParameters(
        Rxx0=100, Rxy0=1, Rsmr=-0.46, Rahe=-2.7, Ramr=-0.24, l=30, w=20
    )
    spectrum, freqs, _ = PIMM_procedure(
        j,
        Hvecs,
        1e-13,
        resistance_params=[rp, rp],
        Hoe_excitation=5e3,
        simulation_duration=12e-9,
        max_frequency=max_frequency,
        full_output=False,
    )
    if loops:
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
        return spectrum, freqs, m_h_loop

    return spectrum, freqs


def simulate_and_interpolate(
    variable_params: dict,
    *,
    Hscan,
    Hvecs,
    Hmax,
    max_f,
    Ninter,
    th1: float,
    th2: float,
    alpha: float = 1e-5,
    K1phi: float = 0,
    K2phi: float = 0,
):
    arg_dict = locals()

    spectrum, freqs, loops = simulate_pimm(
        Hvecs=Hvecs,
        th1=th1,
        th2=th2,
        alpha=alpha,
        K1phi=K1phi,
        K2phi=K2phi,
        max_frequency=max_f,
        **variable_params,
        loops=True,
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
    del arg_dict["Hscan"]
    del arg_dict["Hvecs"]
    # return Z, freqs
    shared = uuid.uuid4().hex
    print("Got result", shared)
    np.savez(
        dr / spectra_name / f"{shared}.npz", loops=loops, arg_dict=arg_dict, spectrum=Z
    )
    return shared


def product_dict(inp):
    return (dict(zip(inp.keys(), values)) for values in product(*inp.values()))


def invariant_param_generation():
    """Skips symmetric layers"""
    Ms = np.linspace(0.2, 1.8, 6)
    Ku = np.linspace(5e3, 5e6, 8)
    K1theta = [0, 90]
    J = np.linspace(-3e-4, 3e-4, 3)
    all_tuples = list(product(Ms, Ku, K1theta))
    all_two_layer_combs = list(combinations(all_tuples, 2))
    all_tuples_J = list(product(all_two_layer_combs, J))
    param_dicts = []
    for pair in all_tuples_J:
        Ms1 = pair[0][0][0]
        Ms2 = pair[0][1][0]
        if Ms1 > Ms2:
            param_dicts.append(
                {
                    "Ms1": pair[0][0][0],
                    "Ms2": pair[0][1][0],
                    "Ku1": pair[0][0][1],
                    "Ku2": pair[0][1][1],
                    "K1theta": pair[0][0][2],
                    "K2theta": pair[0][1][2],
                    "J": pair[-1],
                }
            )
        else:
            param_dicts.append(
                {
                    "Ms2": pair[0][0][0],
                    "Ms1": pair[0][1][0],
                    "Ku2": pair[0][0][1],
                    "Ku1": pair[0][1][1],
                    "K2theta": pair[0][0][2],
                    "K1theta": pair[0][1][2],
                    "J": pair[-1],
                }
            )
    return param_dicts


def variant_param_generation():
    Ms1 = np.linspace(0.2, 1.8, 6)
    Ms2 = np.linspace(0.2, 1.8, 6)
    J = np.linspace(-3e-4, 3e-4, 5)
    Ku1 = np.linspace(10e2, 1000e3, 8)
    Ku2 = np.linspace(10e2, 1000e3, 8)
    K1theta = [0, 90]
    K2theta = [0, 90]
    return product_dict(
        dict(
            Ms1=Ms1,
            Ku1=Ku1,
            Ms2=Ms2,
            Ku2=Ku2,
            J=J,
            K1theta=K1theta,
            K2theta=K2theta,
        )
    )


if __name__ == "__main__":
    from multiprocessing import Pool

    np.random.seed(42)

    dr = Path("./data")
    spectra_name = "two-layer-loops"
    os.makedirs(dr / spectra_name, exist_ok=True)

    N = 8

    Ms1 = np.linspace(0.2, 1.8, 6)
    Ms2 = np.linspace(0.2, 1.8, 6)
    J = np.linspace(-3e-4, 3e-4, 5)
    Ku1 = np.linspace(10e2, 1000e3, 8)
    Ku2 = np.linspace(10e2, 1000e3, 8)
    K1theta = [0, 90]
    K2theta = [0, 90]

    np.random.shuffle(Ms1)
    np.random.shuffle(Ms2)
    np.random.shuffle(Ku1)
    np.random.shuffle(Ku2)
    np.random.shuffle(J)
    Htheta = 90
    Hphi = 45
    Nfield = 30
    constant_params = dict(
        th1=1.0e-9,
        th2=2.5e-9,
        Hmax=500e3,
        max_f=60e9,
        Ninter=150,
        K1phi=0,
        K2phi=0,
        alpha=5e-3,
    )
    Hscan, Hvecs = FieldScan.amplitude_scan(
        -constant_params["Hmax"],
        constant_params["Hmax"],
        Nfield,
        Htheta,
        Hphi,
    )
    """Param order is
    Hvecs: List[CVector],
    Ms1: float,
    Ku1: float,
    Ms2: float,
    Ku2: float,
    th1: float,
    th2: float,
    alpha: float = 1e-5,
    J: float = 1e-8,
    K1theta: float = 0,
    K2theta: float = 0,
    K1phi: float = 0,
    K2phi: float = 0,
    max_frequency: float = 40e9,
    """

    print("Done with shuffling")
    base_fn = partial(
        simulate_and_interpolate,
        Hvecs=Hvecs,
        Hscan=Hscan,
        **constant_params,
    )
    if MODE.upper() == "INVARIANT":
        print("Generating layer invariant parameters...")
        iterable_dicts = invariant_param_generation()
    else:
        print("Generating non-invariant parameters...")
        iterable_dicts = variant_param_generation()
    print(f"Converted to list of len {len(iterable_dicts)}")
    with Pool(48) as pool:
        results = pool.map_async(base_fn, iterable_dicts)
        for i, out in enumerate(results.get()):
            print("Got result", i, out, flush=True)
