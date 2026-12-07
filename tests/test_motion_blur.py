"""Geometry and restoration checks for the synthetic motion-blur model."""
import unittest

import numpy as np

from tsr.degrade import add_noise, blur_angle, degrade, line_psf, motion_blur
from tsr.wiener import estimate_psf, wiener


class MotionBlurTests(unittest.TestCase):
    def test_even_lengths_remain_centered(self):
        for length in (10, 20, 30):
            for angle in (0, 37, 90, 179):
                kernel = line_psf(length, angle)
                self.assertAlmostEqual(float(kernel.sum()), 1.0, places=6)
                np.testing.assert_allclose(kernel, kernel[::-1, ::-1], atol=1e-7)
                np.testing.assert_array_equal(kernel, line_psf(length, angle + 180))

    def test_axes_and_rgb_channels(self):
        image = np.zeros((65, 65, 3), np.uint8)
        image[32, 32, 0] = 255
        for angle, axis in ((0, 0), (90, 1)):
            blurred = motion_blur(image, 20, angle)
            self.assertFalse(blurred[..., 1:].any())
            coordinates = np.nonzero(blurred[..., 0])
            np.testing.assert_array_equal(np.unique(coordinates[axis]), [32])

    def test_blur_precedes_noise(self):
        image = np.random.default_rng(0).integers(256, size=(91, 117, 3), dtype=np.uint8)
        np.testing.assert_array_equal(degrade(image, "a.png"), image)
        blurred = motion_blur(image, 20, blur_angle("a.png"))
        np.testing.assert_array_equal(degrade(image, "a.png", sigma=25, blur_len=20),
                                      add_noise(blurred, 25, "a.png"))

    def test_blind_estimation_and_inverse_alignment(self):
        image = np.random.default_rng(12).integers(256, size=(145, 161, 3), dtype=np.uint8)
        for length, angle in ((10, 37), (20, 89), (30, 141)):
            blurred = motion_blur(image, length, angle)
            estimated_length, estimated_angle = estimate_psf(blurred)
            self.assertLessEqual(abs(estimated_length - length), 2)
            self.assertLessEqual(abs((estimated_angle - angle + 90) % 180 - 90), 4)
            restored = wiener(blurred, length, angle, 0.0003)
            def interior_mse(output):
                error = output[32:-32, 32:-32].astype(float) - image[32:-32, 32:-32]
                return np.mean(error ** 2)
            self.assertLess(interior_mse(restored), interior_mse(blurred))

    def test_reflected_edges_preserve_constant_channels(self):
        image = np.full((33, 45, 3), [5, 128, 221], np.uint8)
        blurred = motion_blur(image, 30, 34)
        np.testing.assert_array_equal(blurred, image)
        np.testing.assert_array_equal(wiener(blurred, 30, 34, 0.03), image)
