from scipy.fft import fft, fftfreq
from scipy.optimize import curve_fit
from cmtj.models.ensemble import symmetric_lorentz
import numpy as np
from typing import Tuple


def postprocess_fft(signal: np.ndarray, dt: float = 1.0):
    y = fft(signal)
    # skip constant term and trim negative frequencies
    y = y[1 : len(y) // 2]
    freqs = fftfreq(len(signal), dt)
    freqs = freqs[1 : len(freqs) // 2]
    return y, freqs


def postprocess_log(log, start_time, int_time, max_frequency):
    # compute frequency difference
    tm = np.asarray(log["time"])

    tm_indx = np.argwhere((tm >= start_time)).ravel()
    R = np.asarray(log["R_free_bottom"])[tm_indx]

    amp, freqs = postprocess_fft(R, dt=int_time)
    freq_indx = np.argwhere((freqs >= 0) & (freqs <= max_frequency)).ravel()
    freqs = freqs[freq_indx]
    amp = amp[freq_indx]
    amp = np.abs(amp)
    fmax = freqs[np.argmax(amp)]
    return amp, fmax, freqs


def normalize_fft_coefficients(fft_coefficients):
    return (fft_coefficients - fft_coefficients.min()) / (
        fft_coefficients.max() - fft_coefficients.min()
    )


def normalize_phase_coefficients(phase_coefs):
    phase_coefs = np.where(phase_coefs > np.pi, phase_coefs - 2 * np.pi, phase_coefs)
    return (phase_coefs - np.pi) / (np.pi)


def fit_lorentz(x, y, df0=0.5e9):
    res = x[np.argmax(y)]
    popt, _ = curve_fit(symmetric_lorentz, x, y, p0=(df0, res, np.max(y)))
    # fit curve
    yhat = symmetric_lorentz(x, *popt)
    return popt, yhat


def compute_qfactor(freqs, amps, fit=True) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute the Q-factor of the resonance peak.
    :param freqs: frequency array
    :param amps: amplitude array
    :param fit: whether to fit a lorentzian to the data
    :return: Q-factor, fit parameters, fit curve
    """
    if fit:
        # fit lorentzian
        popt, yhat = fit_lorentz(freqs, amps)
        # compute Q-factor [A/df]
        Q = popt[2] / (popt[0] / 1e9)
        return Q, popt, yhat

    # compute Q-factor [A/df]
    # at half maximum
    half_max = np.max(amps) / 2
    # find the two frequencies closest to the half maximum
    idx = np.argsort(np.abs(amps - half_max))[:2]
    # compute Q-factor
    Q = np.abs(freqs[idx[0]] - freqs[idx[1]])
    return Q, None, None
