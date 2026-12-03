"""Tests of the GPU-resident psi/phi build and GPU-side curve extraction.

The GPU-resident mode must give the same search results, psi/phi curves and
validity reasons as the default path, which keeps a host copy of the array.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import kbmod.search as kb
from kbmod.configuration import SearchConfiguration
from kbmod.core.image_stack_py import ImageStackPy
from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.results import Results
from kbmod.run_search import SearchRunner
from kbmod.search import Trajectory

HAS_GPU = kb.kb_has_gpu()


def _make_fake_data(width=72, height=60, num_times=14, seed=11):
    times = create_fake_times(num_times, t0=60000.0, obs_per_day=7, intra_night_gap=0.02)
    ds = FakeDataSet(width, height, times, mask_fraction=0.05, use_seed=seed)
    for x, y, vx, vy in [(20, 25, 1.0, -0.5), (45, 30, -0.75, 0.8), (30, 12, 0.3, 1.2)]:
        ds.insert_object(Trajectory(x=x, y=y, vx=vx, vy=vy, flux=400.0))
    # One image that max_masked_pixels drops and one with a masked band that is kept.
    if num_times > 9:
        ds.stack_py.sci[4][:, :50] = np.nan
        ds.stack_py.var[4][:, :50] = np.nan
        ds.stack_py.sci[9][:25, :] = np.nan
    return ds


def _make_config(result_filename, **overrides):
    params = {
        "generator_config": {
            "name": "VelocityGridSearch",
            "vx_steps": 21,
            "min_vx": -2.0,
            "max_vx": 2.0,
            "vy_steps": 21,
            "min_vy": -2.0,
            "max_vy": 2.0,
        },
        "result_filename": None if result_filename is None else str(result_filename),
        "save_config": False,
        "num_obs": 5,
        "lh_level": 3.0,
        "results_per_pixel": 4,
        "max_masked_pixels": 0.5,
        "near_dup_thresh": 3,
        "sigmaG_filter": True,
        "gpu_filter": True,
        "generate_psi_phi": True,
        "do_clustering": False,
        "max_results": -1,
        "coadds": [],
        "stamp_type": None,
        "save_all_stamps": False,
        "separate_col_files": [],
        "compute_ra_dec": False,
    }
    params.update(overrides)
    return SearchConfiguration.from_dict(params)


class TestGpuResidentConfig(unittest.TestCase):
    def test_conflicting_settings_are_rejected(self):
        self.assertTrue(_make_config(None).validate())
        self.assertTrue(_make_config(None, gpu_resident_psi_phi=True).validate())
        for bad in (
            {"cpu_only": True},
            {"encode_num_bytes": 2},
            {"coadds": ["mean"]},
            {"stamp_type": "sum"},
            {"save_all_stamps": True},
        ):
            self.assertFalse(_make_config(None, gpu_resident_psi_phi=True, **bad).validate(), bad)
            # The same settings are fine in the default mode.
            self.assertTrue(_make_config(None, **bad).validate(), bad)


@unittest.skipIf(not HAS_GPU, "Skipping test (no GPU detected)")
class TestGpuResidentSearch(unittest.TestCase):
    def _run(self, tmp_dir, name, **flags):
        out = Path(tmp_dir) / f"{name}.parquet"
        work = _make_fake_data().get_work_unit()
        work.config = _make_config(out, **flags)
        SearchRunner().run_search_from_work_unit(work)
        return Results.read_table(out), work

    def _assert_same_tables(self, a, b):
        self.assertGreater(len(a), 0)
        self.assertEqual(len(a), len(b))
        self.assertEqual(a.colnames, b.colnames)
        for col in a.colnames:
            if col == "uuid":
                continue
            x, y = np.ascontiguousarray(a[col]), np.ascontiguousarray(b[col])
            self.assertEqual(x.dtype, y.dtype, col)
            self.assertEqual(x.tobytes(), y.tobytes(), f"column {col} differs")
        for key in ("image_selection", "num_img", "dims"):
            self.assertEqual(a.table.meta.get(key), b.table.meta.get(key), key)

    def test_search_matches_default_path(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            stock, work = self._run(tmp_dir, "stock")
            self.assertEqual(len(stock.table.meta["image_selection"]["kept_indices"]), 13)
            self.assertTrue(all(img is not None for img in work.im_stack.sci))

            resident, work = self._run(tmp_dir, "resident", gpu_resident_psi_phi=True)
            self._assert_same_tables(stock, resident)
            # The images are released as they are consumed; the rest of the stack is kept.
            self.assertTrue(all(img is None for img in work.im_stack.sci))
            self.assertTrue(all(img is None for img in work.im_stack.var))
            self.assertEqual(work.im_stack.num_times, 13)
            self.assertEqual(len(work.im_stack.times), 13)

    def test_second_search_on_released_stack_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            _, work = self._run(tmp_dir, "first", gpu_resident_psi_phi=True)
            for flags in ({"gpu_resident_psi_phi": True}, {}):
                work.config = _make_config(Path(tmp_dir) / "second.parquet", **flags)
                with self.assertRaisesRegex(ValueError, "released"):
                    SearchRunner().run_search_from_work_unit(work)

    def test_pixel_features_are_refused(self):
        work = _make_fake_data().get_work_unit()
        work.config = _make_config(None, gpu_resident_psi_phi=True, coadds=["mean"])
        with self.assertRaises(ValueError):
            SearchRunner().run_search_from_work_unit(work)

    def _build_pair(self):
        stack = _make_fake_data(width=64, height=48, num_times=9, seed=5).stack_py
        host = kb.StackSearch(stack.sci, stack.var, stack.psfs, stack.zeroed_times, -1)
        device = kb.StackSearch(stack.num_times, stack.height, stack.width)
        for idx in range(stack.num_times):
            device.append_layer(stack.sci[idx], stack.var[idx], stack.psfs[idx])
        device.finalize_layers(stack.zeroed_times)
        return stack, host, device

    def test_curves_and_validity_match_host(self):
        """GPU-side extraction is bit-identical to the host functions, including
        trajectories that leave the image and positions that fall on pixel boundaries.

        The kernel computes ``x + time * vx`` without a fused multiply-add, to match a
        host build that does not fuse. If the host library is built so that the compiler
        fuses that expression (for example arm64, or x86-64 with ``-march=native``), the
        two paths can differ by one pixel for positions on a half-pixel boundary and this
        equality test can fail. That would not indicate a fault in the search itself.
        """
        stack, host, device = self._build_pair()
        self.assertTrue(device.gpu_resident)
        self.assertFalse(host.gpu_resident)

        rng = np.random.default_rng(3)
        trjs = []
        for _ in range(4000):
            trjs.append(
                Trajectory(
                    x=int(rng.integers(-10, stack.width + 10)),
                    y=int(rng.integers(-10, stack.height + 10)),
                    vx=float(np.float32(rng.uniform(-40.0, 40.0))),
                    vy=float(np.float32(rng.uniform(-40.0, 40.0))),
                )
            )
        # Velocities chosen so predicted positions land exactly on or next to half-pixel
        # boundaries at the image times.
        for t in stack.zeroed_times[1:]:
            for k in (-3, -1, 1, 2, 5):
                for eps in (0.0, 1e-7, -1e-7):
                    v = float(np.float32((k + 0.5) / t + eps))
                    trjs.append(Trajectory(x=20, y=20, vx=v, vy=-v))

        curves_host = host.get_all_psi_phi_curves(trjs)
        curves_dev = device.get_all_psi_phi_curves(trjs)
        self.assertEqual(curves_host.shape, curves_dev.shape)
        self.assertEqual(curves_host.tobytes(), curves_dev.tobytes())

        valid_host = host.get_pixel_invalidity_reason(trjs)
        valid_dev = device.get_pixel_invalidity_reason(trjs)
        self.assertEqual(valid_host.tobytes(), valid_dev.tobytes())
        # The comparison is only meaningful if every outcome occurs.
        self.assertEqual(set(np.unique(valid_host).tolist()), {0, 1, 2})
        self.assertGreater(np.count_nonzero(curves_host), 0)

        self.assertEqual(device.get_all_psi_phi_curves([]).shape, (0, 2 * stack.num_times))

    def test_default_float64_psf_is_accepted(self):
        """An ImageStackPy built without PSFs holds float64 kernels, which must work."""
        data = _make_fake_data(width=32, height=24, num_times=3, seed=2).stack_py
        stack = ImageStackPy(times=data.times, sci=data.sci, var=data.var)
        self.assertEqual(stack.psfs[0].dtype, np.float64)
        host = kb.StackSearch(stack.sci, stack.var, stack.psfs, stack.zeroed_times, -1, True)
        search = kb.StackSearch(3, stack.height, stack.width)
        for idx in range(3):
            search.append_layer(stack.sci[idx], stack.var[idx], stack.psfs[idx])
        search.finalize_layers(stack.zeroed_times)
        trjs = [Trajectory(x=5, y=6, vx=1.0, vy=0.5), Trajectory(x=20, y=10, vx=-2.0, vy=1.5)]
        np.testing.assert_array_equal(host.get_all_psi_phi_curves(trjs), search.get_all_psi_phi_curves(trjs))
        # The large images are still required to be float32.
        with self.assertRaises(TypeError):
            search2 = kb.StackSearch(3, stack.height, stack.width)
            search2.append_layer(stack.sci[0].astype(np.float64), stack.var[0], stack.psfs[0])

    def test_gpu_resident_guards(self):
        stack = _make_fake_data(width=32, height=24, num_times=3, seed=2).stack_py
        search = kb.StackSearch(3, stack.height, stack.width)
        self.assertFalse(search.layers_finalized)
        with self.assertRaises(RuntimeError):
            search.search_all([Trajectory()], True)  # not finalized
        with self.assertRaises(RuntimeError):
            search.append_layer(
                np.ones((5, 5), dtype=np.float32), np.ones((5, 5), dtype=np.float32), stack.psfs[0]
            )
        search.append_layer(stack.sci[0], stack.var[0], stack.psfs[0])
        with self.assertRaises(RuntimeError):
            search.finalize_layers([0.0])  # too few layers appended
        search.append_layer(stack.sci[1], stack.var[1], stack.psfs[1])
        search.append_layer(stack.sci[2], stack.var[2], stack.psfs[2])
        with self.assertRaises(RuntimeError):
            search.append_layer(stack.sci[2], stack.var[2], stack.psfs[2])  # too many
        with self.assertRaises(RuntimeError):
            search.finalize_layers([0.0, 1.0])  # wrong number of times
        search.finalize_layers([0.0, 1.0, 2.0])
        self.assertTrue(search.layers_finalized)
        with self.assertRaises(RuntimeError):
            search.search_all([Trajectory()], False)  # CPU search needs a host array
        with self.assertRaises(RuntimeError):
            search.unload_psi_phi_array()
        with self.assertRaises(RuntimeError):
            search.evaluate_single_trajectory(Trajectory(), False)


if __name__ == "__main__":
    unittest.main()
