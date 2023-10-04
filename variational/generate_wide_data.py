import os
import uuid
from functools import partial
from itertools import product
from pathlib import Path
from typing import List

import numpy as np
import scienceplots
import ujson as json
from cmtj import CVector, Junction, Layer, ScalarDriver
from cmtj.utils import FieldScan
from cmtj.utils.procedures import PIMM_procedure, ResistanceParameters
from scipy.interpolate import LinearNDInterpolator
from tqdm import tqdm


def simulate_pimm(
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
    max_frequency: float = 40e9,
):
    arg_dict = locals()

    spectrum, freqs = simulate_pimm(
        # out_locals = simulate_pimm(
        Hvecs=Hvecs,
        th1=th1,
        th2=th2,
        alpha=alpha,
        K1phi=K1phi,
        K2phi=K2phi,
        max_frequency=max_frequency,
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
    del arg_dict["Hscan"]
    del arg_dict["Hvecs"]

    shared = uuid.uuid4().hex
    print("Got result", shared)
    np.savez(dr / spectra_name / f"{shared}.npz", spectrum=Z)
    json.dump(
        arg_dict,
        open(dr / gt_name / f"{shared}.json", "w"),
        indent=4,
        sort_keys=True,
    )
    return shared


def product_dict(inp):
    return (dict(zip(inp.keys(), values)) for values in product(*inp.values()))


if __name__ == "__main__":
    from multiprocessing import Pool

    np.random.seed(42)

    dr = Path("./data")
    spectra_name = "spectra-wide-interpolated"
    gt_name = "GT-wide-interpolated"
    os.makedirs(dr, exist_ok=True)
    os.makedirs(dr / gt_name, exist_ok=True)
    os.makedirs(dr / spectra_name, exist_ok=True)

    N = 8

    Ms1 = np.linspace(0.2, 1.8, 6)
    Ms2 = np.linspace(0.2, 1.8, 6)
    J = np.linspace(-1e-3, 1e-3, 5)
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
        max_f=80e9,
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
    iterable_dicts = product_dict(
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
    # print(f"Converted to list of len {len(iterable_dicts)}")
    with Pool(32) as pool:
        results = pool.map_async(base_fn, iterable_dicts)
        for i, out in enumerate(results.get()):
            print("Got result", i, out, flush=True)
