import cmtj
import numpy as np
import matplotlib.pyplot as plt

from scipy.fft import fft
from cmtj import Layer, CVector, Junction
from tqdm import tqdm

TtoAm = 795774.715459

demag = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 1.)]
dipole = [CVector(0, 0, 0), CVector(0, 0, 0), CVector(0, 0, 0)]


Ms_top = 1.2
th_top = 3e-9
surface = 70e-9*70e-9

anis_top = 300e3
Hext = 0.3 * TtoAm
T = 0

layer1 = Layer(
    "free",
    CVector(0, 0, -1),
    CVector(0, 0, 1),
    Ms_top,
    th_top,
    cellSurface=surface,
    demagTensor=demag,
    dipoleTensor=dipole,
    temperature=T,
    damping=0.03,
    includeSTT=True,
    SlonczewskiSpacerLayerParameter=1,
    beta=1,
    spinPolarisation=1
)
layer1.setReferenceLayer(CVector(0., 1.,  1.))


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


def oscillator_spectrum(junction: Junction, H_start: float, H_stop: float, n_points: int = 10000, current_density: float = 1e9):
    time = 20e-9
    write = 10e-12
    steps = int(time/write)
    H_space = np.linspace(H_start, H_stop, n_points, endpoint=True)
    junction.setLayerCurrentDriver(
        "all", cmtj.ScalarDriver.getConstantDriver(current_density))

    cut = steps//2
    # spectrum = np.zeros((n_points, cut-1))
    spectrum = []
    for i, H in enumerate(tqdm(H_space)):
        junction.clearLog()
        junction.setLayerExternalFieldDriver("all",
                                             cmtj.AxialDriver(
                                                 cmtj.ScalarDriver.getConstantDriver(
                                                     H*np.sqrt(2)/2),
                                                 cmtj.ScalarDriver.getConstantDriver(
                                                     H*np.sqrt(2)/2),
                                                 cmtj.NullDriver()
                                             )
                                             )
        junction.runSimulation(time, write, write)
        log = junction.getLog()

        Rx, Ry = compute_magnetoresistance(
            log, "free", 100, 10, 0.5, 0.5, 0.5
        )
        mask = np.asarray(log['time']) >= 2e-9
        Rx = Rx[mask]
        # print(len(Rx))
        spec = np.abs(fft(Rx))
        spec = spec[1:len(spec)//2]
        spec = spec/np.max(spec)
        spectrum.append(spec)
    spectrum = np.asarray(spectrum, dtype=float)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(spectrum.T)
    ax.set_xlabel("H [A/m]")
    ax.set_ylabel("Frequency [Hz]")
    fig.savefig("STT_spectrum.png")


def spectrum_power(junction: Junction, current_start: float, current_stop: float, n_points=1000):
    """
    Compute stability spectrum of the junction element
    """
    time = 10e-9
    write = 10e-12
    steps = int(time/write)
    current_space = np.linspace(
        current_start, current_stop, n_points, endpoint=True)

    cut = steps
    spectrumRx = np.zeros((current_space.shape[0], cut-1))
    spectrumRy = np.zeros((current_space.shape[0], cut-1))
    for i, current in enumerate(tqdm(current_space)):
        junction.clearLog()
        junction.setLayerCurrentDriver("all",
                                       cmtj.ScalarDriver.getSineDriver(
                                           current, 1e4, 1e9, 0)
                                       )
        junction.runSimulation(time, write, write)
        log = junction.getLog()

        Rx, Ry = compute_magnetoresistance(
            log, "free", 100, 10, 0.5, 0.5, 0.5
        )
        specRx = np.abs(fft(Rx))
        specRy = np.abs(fft(Ry))
        spectrumRx[i, :] = np.power(specRx[1:cut], 2)
        spectrumRy[i, :] = np.power(specRy[1:cut], 2)
        spectrumRx[i, :] /= np.max(spectrumRx[i, :])
        spectrumRy[i, :] /= np.max(spectrumRy[i, :])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))
    ax1.imshow(spectrumRx.T)
    ax2.imshow(spectrumRy.T)
    fig.suptitle("Power spectrum")
    ax1.set_xlabel("Current density [A/m^2]")
    ax2.set_xlabel("Current density [A/m^2]")
    ax1.set_ylabel("Rx")
    ax2.set_ylabel("Ry")

    fig.savefig("CurrentPowerSpectrum.png")


if __name__ == "__main__":
    junction = Junction(layers=[layer1])
    junction.setLayerAnisotropyDriver(
        "free", cmtj.ScalarDriver.getConstantDriver(anis_top))

    # spectrum_power(
    #     junction, 0, 1e11
    # )
    oscillator_spectrum(
        junction, -800e3, 800e3, 100, 10e11
    )
