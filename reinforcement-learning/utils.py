from scipy.fft import fft, fftfreq
import numpy as np

def postprocess_fft(signal: np.ndarray, dt: float = 1.):
    y = fft(signal)
    # skip constant term and trim negative frequencies
    y = y[1:len(y)//2]
    freqs = fftfreq(len(signal), dt)
    freqs = freqs[1:len(freqs)//2]
    return y, freqs


def normalize_fft_coefficients(fft_coefficients):
    return (fft_coefficients - fft_coefficients.min()) / (
        fft_coefficients.max() - fft_coefficients.min())


def normalize_phase_coefficients(phase_coefs):
    phase_coefs = np.where(phase_coefs > np.pi, phase_coefs - 2 * np.pi,
                           phase_coefs)
    return (phase_coefs - np.pi) / (np.pi)
