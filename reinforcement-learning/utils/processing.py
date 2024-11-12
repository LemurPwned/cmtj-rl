from typing import Literal

import numpy as np
from cmtj.models.ensemble import symmetric_lorentz
from scipy.fft import fft, fftfreq
from scipy.optimize import curve_fit


def postprocess_fft(signal: np.ndarray, dt: float = 1.0):
    y = fft(signal)
    # skip constant term and trim negative frequencies
    y = y[1 : len(y) // 2]
    freqs = fftfreq(len(signal), dt)
    freqs = freqs[1 : len(freqs) // 2]
    return y, freqs


def postprocess_log(
    log, start_time, int_time, max_frequency, fft_key: str = "R_free_bottom"
):
    # compute frequency difference
    tm = np.asarray(log["time"])

    tm_indx = np.argwhere(tm >= start_time).ravel()
    R = np.asarray(log[fft_key])[tm_indx]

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


def approx_qfactor(freqs, amps, interp: Literal["quadratic", "linear"] = "linear"):
    """
    Compute the Q-factor of the resonance peak, appoximately.
    Use quadratic or linear approximation of the peak.
    :param freqs: frequency array
    :param amps: amplitude array
    :param interp: interpolation method -- linear or quadratic
    :return: Q-factor
    """
    # compute Q-factor [A/df]
    # at half maximum
    half_max = np.max(amps) / 2
    max_indx = np.argmax(amps)
    # find the closest index to half max closest to the peak
    idx = np.argmin(np.abs(amps[max_indx:] - half_max)) + max_indx
    value_at_half_max = amps[idx]

    # check if the resolution is good enough
    if value_at_half_max > amps[max_indx + 1]:
        # resolution is not good enough
        # we need to interpolate
        if interp == "linear":
            # linear interpolation
            max_freq = freqs[max_indx]
            next_max_freq = freqs[max_indx + 1]
            slope = (amps[max_indx + 1] - amps[max_indx]) / (next_max_freq - max_freq)
            c = amps[max_indx] - slope * max_freq
            # y = slope * x + c
            # half_max = slope * x + c
            # x = (half_max - c) / slope
            interpolated_half_max_freq = (half_max - c) / slope
            interpolated_bandwidth = (interpolated_half_max_freq - max_freq) * 2
            return np.max(amps) / interpolated_bandwidth, interpolated_half_max_freq
        elif interp == "quadratic":
            # quadratic interpolation
            x1 = freqs[max_indx - 1]
            x2 = freqs[max_indx]
            x3 = freqs[max_indx + 1]

            y1 = amps[max_indx - 1]
            y2 = amps[max_indx]
            y3 = amps[max_indx + 1]

            # find the coefficients of the quadratic equation
            a = (y1 - 2 * y2 + y3) / (x1 - x2) ** 2
            b = (y3 - y1) / (2 * (x3 - x2))
            c = y2

            x = np.linspace(x2, x3, 100)
            y = a * (x - x2) ** 2 + b * (x - x2) + c
            half_max = np.max(y) / 2
            idx = np.argmin(np.abs(y - half_max))
            interpolated_bandwidth = 2 * (x[idx] - x2)
            interpolated_half_max_freq = x[idx]
        else:
            raise ValueError(f"Invalid interpolation: {interp}")
        Q = np.divide(
            np.max(amps),
            interpolated_bandwidth,
            out=np.zeros_like(np.max(amps)),
            where=interpolated_bandwidth != 0,
        )
        return Q, interpolated_half_max_freq

    # assume the peak is symmetric
    Q = np.max(amps) / (2 * np.abs(freqs[idx] - freqs[max_indx]))

    return Q, idx


def compute_qfactor(freqs, amps, fit=True) -> tuple[float, np.ndarray, np.ndarray]:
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


def compute_normalized_qfactor(freqs, amps):
    """
    Compute normalized Q-factor that doesn't inherently favor higher frequencies.

    Args:
        freqs: Array of frequencies
        amps: Array of amplitude values

    Returns:
        normalized_q: Q-factor normalized by peak frequency
    """
    # Find peak and half maximum points
    peak_idx = np.argmax(amps)
    peak_amp = amps[peak_idx]
    half_max = peak_amp / 2

    # Find bandwidth at half maximum
    left_idx = np.where(amps[:peak_idx] <= half_max)[0]
    right_idx = np.where(amps[peak_idx:] <= half_max)[0] + peak_idx

    if len(left_idx) == 0 or len(right_idx) == 0:
        raise RuntimeError("Cannot find FWHM points")

    bandwidth = freqs[right_idx[0]] - freqs[left_idx[-1]]
    # Calculate normalized Q-factor (just using bandwidth)
    normalized_q = peak_amp / bandwidth

    return normalized_q


def amplitude_dropoff(
    freqs, amps, mode: Literal["derivative", "dropoff"] = "derivative", order=1
):
    """Compute the amplitude dropoff of the resonance peak.
    This is a substitute for the Q-factor, which is not well-defined
    for non-lorentzian peaks and numerically unstable for some peaks.

    In the derivative mode, the dropoff is computed as the derivative
    of the max amplitude - mean (at max idx +- 1) with respect to frequency
    at the peak (over constant dt effectively).
    So the smallest value of the derivative corresponds to the sharpest peak.

    In the dropoff mode, the dropoff is computed as the ratio of the max
    amplitude to the mean amplitude (at max idx +- 1).

    Those two modes are not equivalent, but they are both useful.
    Derivative pays more attention to the synchronisation
    of the resonance peak with the driving frequency, while dropoff
    pays more attention to shape of the resonance peak.

    :param freqs: frequency array
    :param amps: amplitude array
    :param mode: derivative or dropoff
    :return: amplitude dropoff
    """
    fmax = np.argmax(amps)
    amax = amps[fmax]
    a1, a2 = amps[fmax - order], amps[fmax + order]
    amean = (a1 + a2) / 2.0
    if mode == "derivative":
        dadf = abs(amax - amean) / abs(freqs[fmax + order] - freqs[fmax - order])
        return dadf
    elif mode == "dropoff":
        return amax / amean
    raise ValueError(f"Invalid mode: {mode}")
