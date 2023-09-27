from collections import defaultdict
from typing import List

import numpy as np
from cmtj import CVector, Junction, Layer, ScalarDriver
from cmtj.models.general_sb import LayerSB, SolverSB, VectorObj
from cmtj.utils import FieldScan, mu0
from cmtj.utils.procedures import PIMM_procedure, ResistanceParameters


def simulate_sb(Hrange, Ms1, Ms2, Ks1, Ks2, Ku1, Ku2, K1phi, K2phi, J, Htheta, Hphi):
    Ms1_ = Ms1 / mu0
    Ms2_ = Ms2 / mu0
    layerA = LayerSB(
        _id=0,
        thickness=0.5e-9,
        Kv=VectorObj(np.deg2rad(0.0), np.deg2rad(K1phi), Ku1),
        Ks=Ks1,
        Ms=Ms1_,
    )
    layerB = LayerSB(
        _id=1,
        thickness=5e-9,
        Kv=VectorObj(np.deg2rad(0.0), np.deg2rad(K2phi), Ku2),
        Ks=Ks2,
        Ms=Ms2_,
    )

    # we indicate the "guess" of the initial position
    # it's generally good to align it with the field, but it's not necessary
    current_position = [
        np.deg2rad(Htheta),
        np.deg2rad(K1phi),
        np.deg2rad(Htheta),
        np.deg2rad(K2phi),
    ]
    result_dictionary = defaultdict(list)
    # we perform a sweep over the field magnitude
    for Hmag in Hrange:
        solver = SolverSB(
            layers=[layerA, layerB],
            J1=[J],
            J2=[0.0],
            H=VectorObj(np.deg2rad(Htheta), np.deg2rad(Hphi), Hmag),
        )
        # check for additional parameters in the solver
        # such as gradient convergence tolerance, max iterations, etc.
        # also in the solver there are root finding parameters
        (t1, p1, t2, p2), frequencies = solver.solve(
            init_position=current_position, perturbation=1e-4
        )
        # frequencies are already in GHz
        for frequency in frequencies:
            result_dictionary["frequency"].append(frequency)
            result_dictionary["Hmag"].append(Hmag)

        # we note the final position of the magnetisation in spherical coordinates
        result_dictionary["theta_1"].append(t1)
        result_dictionary["phi_1"].append(p1)
        result_dictionary["theta_2"].append(t2)
        result_dictionary["phi_2"].append(p2)
        # we reuse the previous solution as the initial guess for the next iteration
        current_position = [t1, p1, t2, p2]
    return result_dictionary


def simulate_pimm_x(
    Hrange: List[List],
    Ms1,
    Ku1,
    Ms2,
    Ku2,
    alpha=1e-5,
    J=1e-8,
    K1theta=0,
    K2theta=0,
    K1phi=0,
    K2phi=0,
    max_frequency=40e9,
) -> Junction:
    demagTensor = [
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 0.0),
        CVector(0.0, 0.0, 1.0),
    ]
    """
    Compute the current scan. 
    The facing area is thickness x width
    """
    HDL = 0
    HFL = 0

    Kdir1 = FieldScan.angle2vector(K1theta, K1phi)
    Kdir2 = FieldScan.angle2vector(K2theta, K2phi)
    pdir1 = CVector(0, 1.0, 0.0)
    pdir2 = CVector(0, -1.0, 0.0)
    layer_free = Layer.createSOTLayer(
        id="free",
        mag=Kdir1,
        anis=Kdir1,
        Ms=Ms1,
        thickness=0.75e-9,
        cellSurface=0,
        demagTensor=demagTensor,
        damping=alpha,
        dampingLikeTorque=HDL,
        fieldLikeTorque=HFL,
    )

    layer_bottom = Layer.createSOTLayer(
        id="bottom",
        mag=Kdir2,
        anis=Kdir2,
        Ms=Ms2,
        thickness=5e-9,
        cellSurface=0,
        demagTensor=demagTensor,
        damping=alpha,
        dampingLikeTorque=HDL,
        fieldLikeTorque=HFL,
    )
    j = Junction([layer_free, layer_bottom])
    j.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j.setLayerAnisotropyDriver("bottom", ScalarDriver.getConstantDriver(Ku2))
    j.setLayerReferenceLayer("free", pdir1)
    j.setLayerReferenceLayer("bottom", pdir2)
    j.setIECDriver("free", "bottom", ScalarDriver.getConstantDriver(J))
    rp = ResistanceParameters(
        Rxx0=100, Rxy0=1, Rsmr=-0.46, Rahe=-2.7, Ramr=-0.24, l=30, w=20
    )
    spectrum, freqs, output = PIMM_procedure(
        j,
        Hrange,
        1e-12,
        resistance_params=[rp, rp],
        Hoe_excitation=5e2,
        simulation_duration=10e-9,
        max_frequency=max_frequency,
        full_output=True,
    )
    return spectrum, freqs, output
