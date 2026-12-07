"""Blind line-PSF estimation and regularized full-frame deconvolution."""
from functools import lru_cache

import numpy as np
from scipy import fft

from .degrade import line_psf


def wiener(image, length, angle, k):
    """Apply H* / (|H|^2 + K) with reflected margins and preserve the DC gain."""
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Wiener K must be positive and finite")
    kernel = line_psf(length, angle)
    h, w = image.shape[:2]
    margin = kernel.shape[0]
    height, width = (fft.next_fast_len(n + 2 * margin) for n in (h, w))
    padded = np.pad(image, ((margin, height - h - margin), (margin, width - w - margin),
                            (0, 0)), mode="reflect").astype(np.float32)
    impulse = np.zeros((height, width), np.float32)
    impulse[:kernel.shape[0], :kernel.shape[1]] = kernel
    center = kernel.shape[0] // 2
    response = fft.rfft2(np.roll(impulse, (-center, -center), axis=(0, 1)))
    gain = response.conj() / (np.abs(response) ** 2 + k)
    gain[0, 0] = 1
    spectrum = fft.rfft2(padded, axes=(0, 1))
    restored = fft.irfft2(spectrum * gain[..., None], s=(height, width), axes=(0, 1))
    return np.clip(np.rint(restored[margin:margin + h, margin:margin + w]), 0, 255).astype(np.uint8)


SIDE = 128
LAGS = fft.fftfreq(SIDE) * SIDE
RADIUS = np.hypot(LAGS[:, None], LAGS)
# Exclude low quefrencies dominated by scene brightness and smooth spectral trends.
SUPPORT = (RADIUS >= 5) & (RADIUS <= 38)


@lru_cache(maxsize=1)
def cepstral_templates():
    """Real cepstra of candidate line kernels, independent of the evaluation images."""
    params, vectors = [], []
    for length in range(6, 36):
        for angle in range(0, 180, 3):
            spectrum = fft.rfft2(line_psf(length, angle), s=(SIDE, SIDE))
            log_amplitude = np.log(np.maximum(np.abs(spectrum), 0.025))
            vector = fft.irfft2(log_amplitude)[SUPPORT]
            vectors.append(vector / np.linalg.norm(vector))
            params.append((length, angle))
    return params, np.asarray(vectors, dtype=np.float32)


def estimate_psf(image):
    """Match the average patch log-spectrum in the real cepstral domain."""
    gray = image.mean(axis=2, dtype=np.float32)
    h, w = gray.shape
    gray = np.pad(gray, ((0, max(0, SIDE - h)), (0, max(0, SIDE - w))), mode="reflect")
    ys, xs = (np.linspace(0, n - SIDE, 4, dtype=int) for n in gray.shape)
    patches = np.stack([gray[y:y + SIDE, x:x + SIDE] for y in ys for x in xs])
    hann = np.hanning(SIDE).astype(np.float32)
    patches -= patches.mean(axis=(1, 2), keepdims=True)
    spectrum = fft.rfft2(patches * (hann[:, None] * hann))
    cepstrum = fft.irfft2(np.log(np.maximum(np.abs(spectrum), 1.0)).mean(axis=0))
    params, templates = cepstral_templates()
    scores = np.einsum("ij,j->i", templates, cepstrum[SUPPORT])
    return params[int(scores.argmax())]


def parameter_bin(length, sigma):
    """Partition estimated length and Haar noise on the 0-255 scale."""
    return f"{np.searchsorted([15, 25], length)}_{int(sigma >= 1.0)}"
