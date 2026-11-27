"""The multi-worker CPU psi/phi preparation must produce exactly what the serial one does."""

import unittest

import numpy as np

import kbmod.search as kb
from kbmod.core.psf import PSF

HEIGHT, WIDTH, NUM_TIMES = 33, 29, 11


def make_inputs(seed=11):
    rng = np.random.default_rng(seed)
    sci, var, psfs = [], [], []
    for i in range(NUM_TIMES):
        img = rng.standard_normal((HEIGHT, WIDTH)).astype(np.float32)
        v = (0.5 + rng.random((HEIGHT, WIDTH))).astype(np.float32)
        bad = rng.random((HEIGHT, WIDTH)) < 0.05
        img[bad] = np.nan
        v[rng.random((HEIGHT, WIDTH)) < 0.02] = np.nan
        v[rng.random((HEIGHT, WIDTH)) < 0.01] = 0.0
        v[rng.random((HEIGHT, WIDTH)) < 0.01] = -0.25  # finite, non-zero: still used
        img[rng.random((HEIGHT, WIDTH)) < 0.005] = np.inf
        sci.append(img)
        var.append(v)
        psfs.append(PSF.make_gaussian_kernel(0.8 + 0.15 * i))
    times = [0.01 * i for i in range(NUM_TIMES)]
    return sci, var, psfs, times


def build(num_bytes, threads):
    sci, var, psfs, times = make_inputs()
    kb.set_psi_phi_build_threads(threads)
    try:
        arr = kb.PsiPhiArray()
        kb.fill_psi_phi_array_from_image_arrays(arr, num_bytes, sci, var, psfs, times, False)
    finally:
        kb.set_psi_phi_build_threads(1)
    values = np.empty((NUM_TIMES, HEIGHT, WIDTH, 2), dtype=np.float32)
    for t in range(NUM_TIMES):
        for r in range(HEIGHT):
            for c in range(WIDTH):
                pp = arr.read_psi_phi(t, r, c)
                values[t, r, c, 0] = pp.psi
                values[t, r, c, 1] = pp.phi
    meta = (
        arr.num_bytes,
        arr.num_times,
        arr.height,
        arr.width,
        arr.psi_min_val,
        arr.psi_max_val,
        arr.psi_scale,
        arr.phi_min_val,
        arr.phi_max_val,
        arr.phi_scale,
        [arr.read_time(t) for t in range(NUM_TIMES)],
    )
    return values, meta


class test_psi_phi_parallel_build(unittest.TestCase):
    def test_thread_setting(self):
        self.assertEqual(kb.get_psi_phi_build_threads(), 1)
        kb.set_psi_phi_build_threads(3)
        self.assertEqual(kb.get_psi_phi_build_threads(), 3)
        kb.set_psi_phi_build_threads(1)
        with self.assertRaises(RuntimeError):
            kb.set_psi_phi_build_threads(0)

    def test_same_bits_as_serial(self):
        for num_bytes in (4, 2, 1):
            serial, serial_meta = build(num_bytes, 1)
            self.assertTrue(np.isnan(serial).any())
            self.assertTrue(np.isfinite(serial).any())
            for threads in (2, 4, 16):
                with self.subTest(num_bytes=num_bytes, threads=threads):
                    values, meta = build(num_bytes, threads)
                    self.assertEqual(kb.psi_phi_build_stats()["last_threads"], min(threads, NUM_TIMES))
                    self.assertEqual(meta, serial_meta)
                    # Bit patterns, so NaN pixels must be NaN in the same places with the same payload.
                    self.assertTrue(np.array_equal(values.view(np.uint32), serial.view(np.uint32)))

    def test_worker_error_reaches_the_caller(self):
        sci, var, psfs, times = make_inputs()
        var[7] = var[7][:-1, :]  # one layer with the wrong shape
        for threads in (1, 4):
            with self.subTest(threads=threads):
                kb.set_psi_phi_build_threads(threads)
                try:
                    arr = kb.PsiPhiArray()
                    with self.assertRaises(RuntimeError):
                        kb.fill_psi_phi_array_from_image_arrays(arr, 4, sci, var, psfs, times, False)
                finally:
                    kb.set_psi_phi_build_threads(1)
        # The module is still usable afterwards.
        values, _ = build(4, 4)
        self.assertEqual(values.shape, (NUM_TIMES, HEIGHT, WIDTH, 2))


if __name__ == "__main__":
    unittest.main()
