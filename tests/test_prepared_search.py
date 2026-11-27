"""Reuse of one psi/phi preparation across searches (kbmod.prepared_search)."""

import unittest
from unittest import mock

import numpy as np

import kbmod.search as kb
from kbmod.configuration import SearchConfiguration
from kbmod.core.image_stack_py import ImageStackPy
from kbmod.core.psf import PSF
from kbmod.prepared_search import PreparedSearch, PreparedStackMismatch, stack_fingerprint
from kbmod.run_search import SearchRunner
from kbmod.trajectory_generator import VelocityGridSearch

HEIGHT, WIDTH, NUM_TIMES = 41, 37, 9


def make_stack(seed=7):
    """A small deterministic stack with masked pixels, a mover and a different PSF per layer."""
    rng = np.random.default_rng(seed)
    times = 60000.0 + 0.01 * np.arange(NUM_TIMES) + 0.001 * rng.random(NUM_TIMES)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    sci, var, psfs = [], [], []
    for i in range(NUM_TIMES):
        sigma = 1.0 + 0.1 * i
        img = rng.standard_normal((HEIGHT, WIDTH)).astype(np.float32)
        px, py = 12.0 + 150.0 * (times[i] - times[0]), 20.0 - 60.0 * (times[i] - times[0])
        img += (
            40.0 / (2 * np.pi * sigma**2) * np.exp(-0.5 * ((xx - px) ** 2 + (yy - py) ** 2) / sigma**2)
        ).astype(np.float32)
        v = (1.0 + 0.2 * rng.random((HEIGHT, WIDTH))).astype(np.float32)
        bad = rng.random((HEIGHT, WIDTH)) < 0.03
        img[bad] = np.nan
        v[bad] = np.nan
        sci.append(img)
        var.append(v)
        psfs.append(PSF.make_gaussian_kernel(sigma))
    return ImageStackPy(times, sci, var, psfs=psfs)


def make_config(**overrides):
    values = {
        "cpu_only": True,
        "result_filename": None,
        "save_config": False,
        "stamp_type": None,
        "coadds": [],
        "do_clustering": False,
        "compute_ra_dec": False,
        "num_obs": 5,
        "lh_level": 2.0,
        "results_per_pixel": 4,
        "near_dup_thresh": 0,
        "sigmaG_filter": True,
        "gpu_filter": True,
        "generate_psi_phi": True,
        "x_pixel_bounds": [5, 25],
        "y_pixel_bounds": [8, 30],
    }
    values.update(overrides)
    return SearchConfiguration(values)


def make_generator():
    return VelocityGridSearch(7, -180.0, 180.0, 5, -90.0, 90.0)


def table_rows(results):
    """The science content of a result table as a sorted list of byte strings (a multiset of rows)."""
    table = results.table
    rows = []
    for i in range(len(table)):
        parts = []
        for name in sorted(table.colnames):
            if name == "uuid":
                continue
            parts.append(name.encode())
            parts.append(np.ascontiguousarray(table[name][i]).tobytes())
        rows.append(b"|".join(parts))
    return sorted(rows)


def run_cell(stack, config, prepared=None):
    return SearchRunner().run_search(config, stack, trj_generator=make_generator(), prepared=prepared)


class test_prepared_search(unittest.TestCase):
    def setUp(self):
        self.stack = make_stack()
        self.cell_a = dict()
        self.cell_b = dict(
            x_pixel_bounds=[20, 36], y_pixel_bounds=[0, 12], results_per_pixel=2, sigmaG_filter=False
        )
        self.cell_empty = dict(lh_level=1.0e6)

        # Count every psi/phi preparation, shared or not: each one is a StackSearch construction.
        patcher = mock.patch.object(kb, "StackSearch", wraps=kb.StackSearch)
        self.stack_search = patcher.start()
        self.addCleanup(patcher.stop)

    def builds(self):
        return self.stack_search.call_count

    def test_fingerprint_changes_with_every_input(self):
        base = stack_fingerprint(self.stack, -1)
        self.assertEqual(base, stack_fingerprint(make_stack(), 4))  # same values, new arrays; -1 == 4
        self.assertNotEqual(base, stack_fingerprint(self.stack, 2))

        changed = make_stack()
        changed.sci[3][10, 11] += np.float32(1e-3)
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        changed = make_stack()
        changed.var[5][0, 0] = np.nan  # a mask change
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        changed = make_stack()
        changed.psfs[2] = PSF.make_gaussian_kernel(1.25)
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        changed = make_stack()
        changed.zeroed_times[4] += 1e-9
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        changed = make_stack()
        changed.sci[1], changed.sci[2] = changed.sci[2], changed.sci[1]  # layer order
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        changed = make_stack()
        changed.filter_images(np.arange(NUM_TIMES) != 6)  # layer selection
        self.assertNotEqual(base, stack_fingerprint(changed, -1))

        # The threaded and single-threaded fingerprints are the same value.
        self.assertEqual(base, stack_fingerprint(self.stack, -1, workers=4))

    def test_one_build_serves_several_cells_and_matches_fresh_searches(self):
        fresh = {
            name: table_rows(run_cell(make_stack(), make_config(**cell)))
            for name, cell in (("a", self.cell_a), ("b", self.cell_b), ("empty", self.cell_empty))
        }
        self.assertGreater(len(fresh["a"]), 0)
        self.assertGreater(len(fresh["b"]), 0)
        self.assertEqual(len(fresh["empty"]), 0)
        self.assertNotEqual(fresh["a"], fresh["b"])

        prepared = PreparedSearch()
        before = self.builds()
        # A, a different cell, A again, an empty cell, A again, B again.
        order = ["a", "b", "a", "empty", "a", "b"]
        cells = {"a": self.cell_a, "b": self.cell_b, "empty": self.cell_empty}
        for name in order:
            got = table_rows(run_cell(self.stack, make_config(**cells[name]), prepared=prepared))
            self.assertEqual(got, fresh[name], f"cell {name} differs from a fresh search")
        self.assertEqual(self.builds() - before, 1)
        self.assertEqual(prepared.builds, 1)
        self.assertEqual(prepared.reuses, len(order) - 1)

    def test_bounds_and_filter_settings_do_not_leak_between_cells(self):
        full_frame = dict(x_pixel_bounds=None, y_pixel_bounds=None)
        fresh = table_rows(run_cell(make_stack(), make_config(**full_frame)))
        prepared = PreparedSearch()
        run_cell(self.stack, make_config(**self.cell_b), prepared=prepared)  # narrow bounds, sigma-G off
        got = table_rows(run_cell(self.stack, make_config(**full_frame), prepared=prepared))
        self.assertEqual(got, fresh)
        self.assertEqual(prepared.builds, 1)

    def test_changed_stack_is_rejected_by_default(self):
        prepared = PreparedSearch()
        run_cell(self.stack, make_config(), prepared=prepared)
        changed = make_stack()
        changed.sci[0][4, 4] = np.float32(123.0)
        with self.assertRaises(PreparedStackMismatch):
            run_cell(changed, make_config(), prepared=prepared)
        # The same pixels scaled in place (what color scaling does) are a different stack too.
        scaled = make_stack()
        for img in scaled.sci:
            img *= np.float32(1.5)
        with self.assertRaises(PreparedStackMismatch):
            run_cell(scaled, make_config(), prepared=prepared)
        # A different encoding of the same stack needs its own preparation.
        with self.assertRaises(PreparedStackMismatch):
            run_cell(self.stack, make_config(encode_num_bytes=2), prepared=prepared)
        # None of the rejected stacks was prepared.
        self.assertEqual(self.builds(), 1)
        # The prepared stack is still usable for the stack it was built from.
        self.assertEqual(
            table_rows(run_cell(self.stack, make_config(), prepared=prepared)),
            table_rows(run_cell(make_stack(), make_config())),
        )
        self.assertEqual(prepared.builds, 1)

    def test_changed_stack_can_trigger_a_fresh_preparation(self):
        prepared = PreparedSearch(on_mismatch="rebuild")
        run_cell(self.stack, make_config(), prepared=prepared)
        changed = make_stack()
        changed.sci[0][4, 4] = np.float32(123.0)
        expected = table_rows(run_cell(changed, make_config()))
        before = self.builds()
        got = table_rows(run_cell(changed, make_config(), prepared=prepared))
        self.assertEqual(got, expected)
        self.assertEqual(self.builds() - before, 1)
        self.assertEqual(prepared.builds, 2)

    def test_default_path_builds_every_time(self):
        before = self.builds()
        run_cell(self.stack, make_config())
        run_cell(self.stack, make_config())
        self.assertEqual(self.builds() - before, 2)

    def test_encodings(self):
        for num_bytes in (1, 2, 4):
            with self.subTest(num_bytes=num_bytes):
                prepared = PreparedSearch()
                config = dict(encode_num_bytes=num_bytes)
                expected = table_rows(run_cell(make_stack(), make_config(**config)))
                run_cell(self.stack, make_config(**config, **self.cell_b), prepared=prepared)
                got = table_rows(run_cell(self.stack, make_config(**config), prepared=prepared))
                self.assertEqual(got, expected)
                self.assertEqual(prepared.builds, 1)

    def test_close_releases_the_preparation(self):
        prepared = PreparedSearch()
        expected = table_rows(run_cell(self.stack, make_config(), prepared=prepared))
        prepared.close()
        self.assertIsNone(prepared.fingerprint)
        before = self.builds()
        self.assertEqual(table_rows(run_cell(self.stack, make_config(), prepared=prepared)), expected)
        self.assertEqual(self.builds() - before, 1)
        self.assertEqual(prepared.builds, 2)

    @unittest.skipIf(not kb.kb_has_gpu(), "Skipping test (no GPU detected)")
    def test_gpu_searches_share_one_preparation(self):
        gpu = dict(cpu_only=False)
        fresh = {
            name: table_rows(run_cell(make_stack(), make_config(**gpu, **cell)))
            for name, cell in (("a", self.cell_a), ("b", self.cell_b), ("empty", self.cell_empty))
        }
        self.assertGreater(len(fresh["a"]), 0)
        self.assertGreater(len(fresh["b"]), 0)
        cells = {"a": self.cell_a, "b": self.cell_b, "empty": self.cell_empty}

        prepared = PreparedSearch()
        before = self.builds()
        # GPU searches, then a CPU search of the same preparation, then the GPU again.
        for name, extra in (("a", gpu), ("b", gpu), ("empty", gpu), ("a", gpu), ("b", {}), ("b", gpu)):
            got = table_rows(run_cell(self.stack, make_config(**{**cells[name], **extra}), prepared=prepared))
            expected = (
                fresh[name] if extra else table_rows(run_cell(make_stack(), make_config(**cells[name])))
            )
            self.assertEqual(got, expected, f"search {name} differs from an unshared search")
        self.assertEqual(prepared.builds, 1)
        self.assertEqual(prepared.reuses, 5)


if __name__ == "__main__":
    unittest.main()
