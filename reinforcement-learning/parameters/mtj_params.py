import numpy as np
from cmtj import *
from cmtj.utils import mu0

opt_params = {
    "Ku1": 312791.10180564417,
    "Ku2": 6353651.15193675,
    "Ms1": 0.9221300744291164,
    "Ms2": 1.210681812625111,
}
opt_params2 = {
    "Ku1": 312790.99780723354,
    "Ku2": 6353651.226981871,
    "Ms1": 1.0161865460682378,
    "Ms2": 1.0155782937597275,
}

N = 100
Ms1_range = np.concatenate(
    (
        np.linspace(0.9, opt_params["Ms1"], N),
        np.linspace(opt_params["Ms1"] + 0.005, 0.98, N),
    )
)
Ku1_range = np.concatenate(
    (
        np.linspace(0.3e6, opt_params["Ku1"], N),
        np.linspace(opt_params["Ku1"] + 0.01e6, 0.45e6, N),
    )
)

Ku1_range_sto = np.linspace(0.3e6, 0.5e6, 2 * N)
Ms1_range_sto = (0.9, 1.2)
# np.random.seed(42)


def sample_viable_single_params():
    # min Kus
    Ms1 = np.random.choice(Ms1_range)
    Ku_min = Ms1 / (2 * mu0) / 1e6
    Ku1 = np.random.uniform(min(Ku_min + 0.1e6, 0.49e6), 0.5e6)
    return Ms1, Ku1


def reset_mtj(mtj):
    mtj.setLayerMagnetisation("free", CVector(0.1, 0.1, 0.9))
    mtj.setLayerMagnetisation("bottom", CVector(1.0, 0, 0))
    mtj.clearLog()


def create_junction(Ms1, Ms2, Ku1, Ku2):
    # create junction
    damping = 1e-3
    thickness = 1.8e-9
    SLP = 0.69
    beta = np.sqrt(SLP)
    spin_polarisation = 1.0
    r = 150e-9
    surf = r * r * np.pi
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    ### Create MTJ ###
    l1 = Layer.createSTTLayer(
        "free",
        mag=CVector(0.1, 0.1, 0.9),
        anis=CVector(0.0, 0.0, 1.0),
        Ms=Ms1,
        thickness=thickness,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=SLP,
        beta=beta,
        spinPolarisation=spin_polarisation,
    )

    # we use pinning layers for the bottom layer
    l2 = Layer.createSTTLayer(
        "bottom",
        mag=CVector(1.0, 0.0, 0.0),
        anis=CVector(1.0, 0.0, 0.0),
        Ms=Ms2,
        thickness=thickness,
        cellSurface=surf,
        demagTensor=demag,
        damping=damping,
        SlonczewskiSpacerLayerParameter=SLP,
        beta=beta,
        spinPolarisation=spin_polarisation,
    )

    l1.setReferenceLayer(
        Reference.top
    )  # l1 references the top layer, l1+1 = bottom as array goes right

    l2.setReferenceLayer(CVector(0, 0, 0))
    j1 = Junction([l1, l2], 100, 200)
    j1.setLayerAlternativeSTT("all", True)
    j1.setLayerAnisotropyDriver("free", ScalarDriver.getConstantDriver(Ku1))
    j1.setLayerAnisotropyDriver("bottom", ScalarDriver.getConstantDriver(Ku2))
    reset_mtj(j1)
    return j1


def create_junction_single(Ms1, Ku1, damping=1e-2):
    surface = np.pi * 60e-9 * 60e-9
    thickness = 1.8e-9
    spinPolarisation = 0.54
    SLP = spinPolarisation**2
    BETA = damping
    spinPolarisation = 1
    demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1)]
    layer = Layer.createSTTLayer(
        "free",
        CVector(0.0, 0.0, 1.0),
        CVector(0.0, 0.0, 1.0),
        Ms1,
        thickness,
        surface,
        demag,
        damping,
        SLP,
        BETA,
        spinPolarisation,
    )
    layer.setReferenceLayer(CVector(1, 0.0, 0))
    layer.setAnisotropyDriver(constantDriver(Ku1))

    mtj = Junction(
        [layer],
        100,
        200,
    )

    mtj.setLayerMagnetisation("free", CVector(0.1, 0.1, 0.9))
    mtj.clearLog()
    return mtj
