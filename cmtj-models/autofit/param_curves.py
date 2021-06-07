import time as tm
from itertools import repeat
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
from cmtj import (AxialDriver, CVector, Junction, Layer, NullDriver,
                  ScalarDriver)
from tests.parameter_search.utils import compute_magnetoresistance
from scipy.signal import butter, lfilter
from scipy.fft import fft
TtoAm = 795774.715459


def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y


# def compute_VSD(simulation_log, frequency, power, offset=0):
#     mx1 = np.asarray(simulation_log[f"free_mx"])
#     mx2 = np.asarray(simulation_log[f"bottom_mx"])

#     dynamicR = 2 * 100 + 0.1 * (mx1 + mx2)
#     Iss = 2000 * np.sin(
#         2 * np.pi * frequency * np.asarray(simulation_log['time']))
#     SD = butter_lowpass_filter(Iss * dynamicR,
#                                cutoff=10e6,
#                                fs=1.0 / 1e-12,
#                                order=3)
#     return -np.mean(SD)


def compute_classic_mr(simulation_log, Rp=100, Rap=200):
    m1x = np.asarray(simulation_log[f"free_mx"])
    m1y = np.asarray(simulation_log[f"free_my"])
    m1z = np.asarray(simulation_log[f"free_mz"])

    mag1 = np.sqrt(m1x**2 + m1y**2 + m1z**2)

    m2x = np.asarray(simulation_log[f"bottom_mx"])
    m2y = np.asarray(simulation_log[f"bottom_my"])
    m2z = np.asarray(simulation_log[f"bottom_mz"])

    mag2 = np.sqrt(m2x**2 + m2y**2 + m2z**2)
    cos = (m1x * m2x + m1y * m2y + m1z * m2z) / (mag1 * mag2)
    return Rp + ((Rap - Rp) / 2) * (1.0 - cos)


def compute_VSD(simulation_log, frequency, power, offset=0):

    Rx_free, _ = compute_magnetoresistance(simulation_log,
                                           tag='free',
                                           Rx0=100,
                                           Ry0=0,
                                           AMR=10,
                                           SMR=0,
                                           AHE=0)
    # Rx_bottom, _ = compute_magnetoresistance(simulation_log,
    #                                          tag='bottom',
    #                                          Rx0=100,
    #                                          Ry0=0,
    #                                          AMR=10,
    #                                          SMR=0,
    #                                          AHE=0)
    # Rx = 1 / ((1 / Rx_free) + (1 / Rx_bottom))
    # Rx = compute_classic_mr(simulation_log)
    # print(Rx)

    stime = np.asarray(simulation_log['time'])
    indx = np.argwhere(stime >= 8e-9).ravel()
    # Rx = np.asarray(simulation_log['R_free_bottom'])[indx]
    Rx = Rx_free[indx]
    avg_res = np.mean(Rx)
    current = np.sqrt(
        10e-6 / avg_res) * np.sin(2 * np.pi * frequency * stime[indx] + offset)
    voltage = current * Rx
    # voltage = butter_lowpass_filter(voltage,
    #                                  cutoff=10e6,
    #                                  fs=1.0 / 1e-10,
    #                                  order=3)
    return np.mean(voltage)


def bilayer_simulation(freq,
                       H_vals,
                       Ms=1.07 * TtoAm,
                       Hoe=500,
                       Ku_free=305e3,
                       Ku_bottom=728e3,
                       IEC=4e-5,
                       damping=0.035):
    demagTensor = [
        CVector(0.00022708623583019705, 0., 0.),
        CVector(0., 0.0011629799534817735, 0.),
        CVector(0., 0., 0.99861)
    ]
    dipoleTensor = [
        CVector(0., 0., 0.),
        CVector(0., 0., 0.),
        CVector(0., 0., 0.)
    ]

    l1 = Layer(
        id="free",
        mag=CVector(0., 0., 1.),
        anis=CVector(0, -0.0871557, 0.996195),
        Ms=Ms,
        thickness=1e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )
    l2 = Layer(
        id="bottom",
        mag=CVector(0., 0., 1.),
        anis=CVector(0.34071865, -0.08715574, 0.936116),
        Ms=Ms,
        thickness=1e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )

    junction = Junction([l1, l2], "", Rp=100, Rap=200)

    junction.setLayerAnisotropyDriver("free",
                                      ScalarDriver.getConstantDriver(Ku_free))
    junction.setLayerAnisotropyDriver(
        "bottom", ScalarDriver.getConstantDriver(Ku_bottom))
    junction.setLayerIECDriver("all", ScalarDriver.getConstantDriver(IEC))
    vsd_sets = []
    # print(l1.Ms)
    for H in H_vals:
        junction.clearLog()
        junction.setLayerOerstedFieldDriver(
            "all",
            AxialDriver([
                NullDriver(),
                ScalarDriver.getSineDriver(0, Hoe, freq, 0),
                NullDriver()
            ]))
        junction.setLayerExternalFieldDriver(
            "all",
            AxialDriver([
                ScalarDriver.getConstantDriver(H * np.sqrt(2) / 2),
                ScalarDriver.getConstantDriver(H * np.sqrt(2) / 2),
                NullDriver()
            ]))
        junction.runSimulation(12e-9, 1e-12, 1e-12, persist=False)
        log = junction.getLog()
        vsd = compute_VSD(log, frequency=freq, power=1)
        vsd_sets.append(vsd)
    return freq, vsd_sets


def compute_VSD_curves(frequencies,
                       H_vals,
                       Ms=1.,
                       Hoe=0.0005 * TtoAm,
                       Ku_free=305e3,
                       Ku_bottom=728e3,
                       IEC=4e-5,
                       damping=0.01):
    with Pool(4) as pool:
        results = pool.starmap(
            bilayer_simulation,
            zip(frequencies, repeat(H_vals), repeat(Ms), repeat(Hoe),
                repeat(Ku_free), repeat(Ku_bottom), repeat(IEC),
                repeat(damping)))
        freqs, freq_sets = zip(*results)
        freqs, freq_sets = zip(*sorted(zip(freqs, freq_sets)))
    return freq_sets


def compute_PIMM_FFT(simulation_log):
    PIMM_ = np.asarray(simulation_log["free_mz"]) + np.asarray(
        simulation_log["bottom_mz"])
    PIMM = np.abs(fft(PIMM_))
    return PIMM[:len(PIMM) // 30]


def compute_PIMM(H_vals,
                 Ms=1.,
                 Hoe=10000,
                 Ku_free=305e3,
                 Ku_bottom=728e3,
                 IEC=4e-5,
                 damping=0.01):

    demagTensor = [
        CVector(0.0, 0., 0.),
        CVector(0., 0.0, 0.),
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
        anis=CVector(0, -0.0871557, 0.996195),
        Ms=Ms,
        thickness=1e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )
    l2 = Layer(
        id="bottom",
        mag=CVector(1., 1., 0.),
        anis=CVector(0.34071865, -0.08715574, 0.936116),
        Ms=Ms,
        thickness=1e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )

    junction = Junction([l1, l2], "", Rp=100, Rap=200)

    junction.setLayerAnisotropyDriver("free",
                                      ScalarDriver.getConstantDriver(Ku_free))
    junction.setLayerAnisotropyDriver(
        "bottom", ScalarDriver.getConstantDriver(Ku_bottom))
    junction.setLayerIECDriver("all", ScalarDriver.getConstantDriver(IEC))

    PIMM = []
    for H in H_vals:
        junction.clearLog()
        junction.setLayerOerstedFieldDriver(
            "all",
            AxialDriver([
                NullDriver(),
                NullDriver(),
                ScalarDriver.getStepDriver(0, Hoe, 0e-9, 1e-12)
            ]))
        junction.setLayerExternalFieldDriver(
            "all",
            AxialDriver(ScalarDriver.getConstantDriver(H[0]),
                        ScalarDriver.getConstantDriver(H[1]),
                        ScalarDriver.getConstantDriver(H[2])))
        junction.runSimulation(8e-9, 1e-12, 1e-12, persist=False)
        log = junction.getLog()
        freqs = compute_PIMM_FFT(log)
        PIMM.append(freqs)
    return np.asarray(PIMM)


def get_stimulus2(Hmin, Hmax, ThetaMin, ThetaMax, PhiMin, PhiMax, STEPS, back,
                  mode):

    if mode == "H":
        theta = ThetaMin
        phi = PhiMin
        steps = int(STEPS)
        x_versor = np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
        y_versor = np.sin(np.deg2rad(theta)) * np.sin(np.deg2rad(phi))
        z_versor = np.cos(np.deg2rad(theta))
        Hx = np.around(np.linspace(Hmin, Hmax, steps) * x_versor, decimals=2)
        Hy = np.around(np.linspace(Hmin, Hmax, steps) * y_versor, decimals=2)
        Hz = np.around(np.linspace(Hmin, Hmax, steps) * z_versor, decimals=2)
        Hmag = (Hx**2 + Hy**2 + Hz**2)**0.5 * np.sign(
            np.cos(np.arctan2(Hx, Hy)))

    elif mode == "phi":
        theta = ThetaMin
        H = Hmin
        steps = int(STEPS)
        phi = np.linspace(PhiMin, PhiMax, steps)
        Hx = H * np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
        Hy = H * np.sin(np.deg2rad(theta)) * np.sin(np.deg2rad(phi))
        Hz = H * np.cos(np.deg2rad(theta)) + phi * 0
        Hmag = phi

    elif mode == "theta":
        phi = PhiMin
        H = Hmin
        steps = int(STEPS)
        theta = np.linspace(ThetaMin, ThetaMax, steps)
        Hx = H * np.sin(np.deg2rad(theta)) * np.cos(np.deg2rad(phi))
        Hy = H * np.sin(np.deg2rad(theta)) * np.sin(np.deg2rad(phi))
        Hz = H * np.cos(np.deg2rad(theta))
        Hmag = theta

    if (back != 0):
        Hx = np.append(Hx, -Hx)
        Hy = np.append(Hy, -Hy)
        Hz = np.append(Hz, -Hz)
        Hmag = np.append(Hmag, -Hmag)
    return np.vstack((Hx, Hy, Hz)).T, Hmag


if __name__ == "__main__":
    H_vals = np.linspace(start=-800e3, stop=800e3, num=100, endpoint=False)
    frequencies = np.arange(0e9, 48e9, 2e9)
    Hmin = -800e3
    Hmax = 800e3
    hsteps = 100
    theta = 90
    phi = 45
    H, _ = get_stimulus2(Hmin=Hmin,
                         Hmax=Hmax,
                         ThetaMin=theta,
                         ThetaMax=theta,
                         PhiMin=phi,
                         PhiMax=phi,
                         STEPS=hsteps,
                         back=False,
                         mode="H")

    print(f"Started processing")
    start = tm.time()
    PIMM = compute_PIMM(H_vals=H)
    end = tm.time()
    print(f"Processing time: {end-start:.2f}[s]")
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.imshow(PIMM.T,
              origin='lower',
              vmin=np.min(PIMM),
              vmax=np.mean(PIMM) +  np.std(PIMM))
    ax.set_xticks(np.arange(len(H_vals))[::4])
    ax.set_xticklabels(np.around(H_vals / TtoAm, 2)[::4])
    ax.set_xlabel("H")
    ax.set_ylabel("f")
    fig.savefig("PIMM.png")

    # print(f"Started processing")
    # start = tm.time()
    # freq_sets = compute_VSD_curves(frequencies=frequencies, H_vals=H_vals)
    # end = tm.time()
    # print(f"Processing time: {end-start:.2f}[s]")
    # fig, ax = plt.subplots(figsize=(14, 12))
    # ax.imshow(freq_sets[::-1])
    # ax.set_xticks(np.arange(len(H_vals))[::4])
    # ax.set_xticklabels(np.around(H_vals / TtoAm, 2)[::4])
    # ax.set_yticks(np.arange(len(frequencies)))
    # ax.set_yticklabels(np.around(frequencies[::-1] / 1e9, 2))
    # ax.set_xlabel("H")
    # ax.set_ylabel("f")

    # fig.savefig("VSD.png")