"""Synthetic degradations (proposal Sec. 4.3), applied to the full clean frame.

Every random draw is seeded by the frame's file name, so a given frame always gets the
same noise field and the same blur angle, whoever runs it and whichever method follows.
"""
import zlib

import numpy as np
from scipy.ndimage import convolve


def _rng(file, stream):
    return np.random.default_rng([zlib.crc32(file.encode()), stream])


def add_noise(frame, sigma, file):
    """Additive Gaussian noise, independent per colour channel, clipped to [0, 255]."""
    noise = _rng(file, 0).standard_normal(frame.shape, dtype=np.float32)
    return np.clip(np.rint(frame + sigma * noise), 0, 255).astype(np.uint8)


def blur_angle(file):
    """The fixed random motion direction of this frame, in degrees [0, 180)."""
    return float(_rng(file, 1).uniform(0, 180))


def line_psf(length, angle):
    """Integrate a uniform line exposure onto pixels by bilinear splatting.

    Length is the travel distance in pixels. Zero degrees points right and
    90 degrees points down. The odd support keeps even lengths centered.
    """
    if not np.isfinite(length) or length < 0 or not np.isfinite(angle):
        raise ValueError("Expected a finite angle and a finite, nonnegative length")
    radius = int(np.ceil(length / 2))
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float64)
    samples = max(1, int(np.ceil(8 * length)))
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * length
    theta = np.deg2rad(angle % 180)
    x = radius + offsets * np.cos(theta)
    y = radius + offsets * np.sin(theta)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x - ix, y - iy
    for j, wy in enumerate((1 - dy, dy)):
        for i, wx in enumerate((1 - dx, dx)):
            np.add.at(kernel, (np.minimum(iy + j, 2 * radius),
                               np.minimum(ix + i, 2 * radius)), wx * wy)
    return (kernel / kernel.sum()).astype(np.float32)


def motion_blur(frame, length, angle):
    """Blur each RGB channel with the same centered PSF and reflected borders."""
    kernel = line_psf(length, angle)
    blurred = convolve(frame, kernel[..., None], output=np.float32, mode="mirror")
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)


def degrade(frame, file, sigma=0, blur_len=0):
    """Blur first, then noise: the physical order (sensor noise is added after optical blur)."""
    if blur_len:
        frame = motion_blur(frame, blur_len, blur_angle(file))
    if sigma:
        frame = add_noise(frame, sigma, file)
    return frame
