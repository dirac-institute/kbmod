"""The SIMD kernels of convolve_image_cpu must return exactly the bits of the scalar loop."""

import os
import unittest

import numpy as np

import kbmod.search as kb
from kbmod.core.psf import PSF

LANES = {"scalar": 1, "avx2": 8, "avx512": 16}


def supported_kernels():
    """The SIMD kernels this CPU can run."""
    found = []
    for mode in ("avx2", "avx512"):
        try:
            kb.set_convolve_simd(mode)
            found.append(mode)
        except RuntimeError:
            pass
    return found


def make_image(rng, height, width, bad_fraction=0.05):
    """An image with NaN, infinite and negative pixels mixed in."""
    img = (100.0 * rng.standard_normal((height, width))).astype(np.float32)
    img[rng.random((height, width)) < bad_fraction] = np.nan
    img[rng.random((height, width)) < bad_fraction / 4] = np.inf
    img[rng.random((height, width)) < bad_fraction / 4] = -np.inf
    return img


def make_psf(rng, radius):
    """An asymmetric kernel, so a swapped or mirrored tap order would change the result."""
    dim = 2 * radius + 1
    psf = (0.05 + rng.random((dim, dim))).astype(np.float32)
    return psf / psf.sum(dtype=np.float32)


def same_bits(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


class test_convolve_simd(unittest.TestCase):
    def setUp(self):
        self.default_mode = os.environ.get("KBMOD_CONVOLVE_SIMD", "auto")
        self.kernels = supported_kernels()
        kb.set_convolve_simd(self.default_mode)

    def tearDown(self):
        kb.set_convolve_simd(self.default_mode)

    def convolve(self, mode, img, psf):
        kb.set_convolve_simd(mode)
        return kb.convolve_image_cpu(img, psf)

    def test_modes(self):
        kb.set_convolve_simd("scalar")
        self.assertEqual(kb.get_convolve_simd(), "scalar")
        self.assertEqual(kb.get_convolve_simd_lanes(), 1)

        for mode in self.kernels:
            kb.set_convolve_simd(mode)
            self.assertEqual(kb.get_convolve_simd(), mode)
            self.assertEqual(kb.get_convolve_simd_lanes(), LANES[mode])

        # "auto" picks the widest supported kernel.
        kb.set_convolve_simd("auto")
        expected = self.kernels[-1] if self.kernels else "scalar"
        self.assertEqual(kb.get_convolve_simd(), expected)

        with self.assertRaises(RuntimeError):
            kb.set_convolve_simd("sse9")
        # A rejected mode leaves the setting unchanged.
        self.assertEqual(kb.get_convolve_simd(), expected)

    def test_same_bits_as_scalar(self):
        rng = np.random.default_rng(1001)
        # Widths on both sides of one and several registers (8 and 16 lanes, four per iteration),
        # and images narrower or shorter than the PSF.
        shapes = [
            (1, 1),
            (3, 40),
            (40, 3),
            (9, 9),
            (13, 24),
            (21, 37),
            (30, 64),
            (17, 65),
            (25, 97),
            (31, 133),
        ]
        for height, width in shapes:
            for radius in (0, 1, 2, 4, 6):
                img = make_image(rng, height, width)
                psf = make_psf(rng, radius)
                expected = self.convolve("scalar", img, psf)
                for mode in self.kernels:
                    with self.subTest(mode=mode, height=height, width=width, radius=radius):
                        self.assertTrue(same_bits(self.convolve(mode, img, psf), expected))

    def test_masked_regions(self):
        rng = np.random.default_rng(1002)
        psf = make_psf(rng, 2)
        cases = {}

        cases["no invalid pixels"] = make_image(rng, 40, 90, bad_fraction=0.0)
        cases["mostly invalid"] = make_image(rng, 40, 90, bad_fraction=0.7)
        cases["all invalid"] = np.full((40, 90), np.nan, dtype=np.float32)

        # A valid pixel whose whole neighbourhood is invalid keeps only its own weight.
        isolated = np.full((40, 90), np.nan, dtype=np.float32)
        isolated[20, 45] = 7.0
        cases["isolated pixel"] = isolated

        # Masked rows, columns and a block larger than the PSF.
        blocks = make_image(rng, 40, 90, bad_fraction=0.0)
        blocks[10, :] = np.nan
        blocks[:, 33] = np.nan
        blocks[22:34, 50:70] = np.nan
        cases["masked rows, columns and block"] = blocks

        # Signed zeros and values that cancel.
        zeros = np.zeros((40, 90), dtype=np.float32)
        zeros[::2, :] = -0.0
        zeros[5, 5] = 1.0e30
        zeros[5, 6] = -1.0e30
        cases["zeros and cancellation"] = zeros

        for name, img in cases.items():
            expected = self.convolve("scalar", img, psf)
            # Invalid pixels are returned unchanged.
            invalid = ~np.isfinite(img)
            self.assertTrue(same_bits(expected[invalid], img[invalid]))
            for mode in self.kernels:
                with self.subTest(mode=mode, case=name):
                    self.assertTrue(same_bits(self.convolve(mode, img, psf), expected))

    def test_psf_shapes(self):
        rng = np.random.default_rng(1003)
        img = make_image(rng, 35, 70)
        psfs = {
            "gaussian": PSF.make_gaussian_kernel(1.3),
            "zero sum": np.zeros((5, 5), dtype=np.float32),
            "negative taps": (rng.random((7, 7)) - 0.5).astype(np.float32),
            # A non-square kernel is computed by the scalar loop in every mode.
            "wide": make_psf(rng, 2)[1:4, :].copy(),
        }
        for name, psf in psfs.items():
            expected = self.convolve("scalar", img, psf)
            for mode in self.kernels:
                with self.subTest(mode=mode, psf=name):
                    self.assertTrue(same_bits(self.convolve(mode, img, psf), expected))

    def test_psi_and_phi(self):
        rng = np.random.default_rng(1004)
        sci = make_image(rng, 45, 83)
        var = (0.5 + rng.random((45, 83))).astype(np.float32)
        var[rng.random((45, 83)) < 0.03] = np.nan
        var[rng.random((45, 83)) < 0.01] = 0.0
        psf = PSF.make_gaussian_kernel(1.7)

        kb.set_convolve_simd("scalar")
        psi = kb.generate_psi(sci, var, psf, False)
        phi = kb.generate_phi(var, psf, False)
        for mode in self.kernels:
            with self.subTest(mode=mode):
                kb.set_convolve_simd(mode)
                self.assertTrue(same_bits(kb.generate_psi(sci, var, psf, False), psi))
                self.assertTrue(same_bits(kb.generate_phi(var, psf, False), phi))


if __name__ == "__main__":
    unittest.main()
