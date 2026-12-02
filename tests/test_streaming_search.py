"""Tests of the streaming psi/phi build and streamed result output.

The streaming modes must give the same result file as the in-memory path when
both read the same sharded WorkUnit.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import kbmod.search as kb
from kbmod.configuration import SearchConfiguration
from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.results import Results
from kbmod.run_search import SearchRunner
from kbmod.search import Trajectory
from kbmod.work_unit import WorkUnit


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
        "cpu_only": not kb.HAS_CUDA,
    }
    params.update(overrides)
    return SearchConfiguration.from_dict(params)


class TestStreamingSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        num_times = 14
        times = create_fake_times(num_times, t0=60000.0, obs_per_day=7, intra_night_gap=0.02)
        ds = FakeDataSet(72, 60, times, mask_fraction=0.05, use_seed=11)
        for x, y, vx, vy in [(20, 25, 1.0, -0.5), (45, 30, -0.75, 0.8), (30, 12, 0.3, 1.2)]:
            ds.insert_object(Trajectory(x=x, y=y, vx=vx, vy=vy, flux=400.0))
        # One image that max_masked_pixels must drop, and one near (but under) the limit.
        ds.stack_py.sci[4][:, :50] = np.nan
        ds.stack_py.var[4][:, :50] = np.nan
        ds.stack_py.sci[9][:25, :] = np.nan
        work = ds.get_work_unit()
        work.to_sharded_fits("wu.fits", str(cls.dir))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, name, lazy, **flags):
        out = self.dir / f"{name}.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=lazy)
        work.config = _make_config(out, **flags)
        returned = SearchRunner().run_search_from_work_unit(work)
        return Results.read_table(out), returned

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
        for key in ("image_selection", "num_img", "dims", "dropped_columns", "separate_col_files"):
            self.assertEqual(a.table.meta.get(key), b.table.meta.get(key), key)
        self.assertEqual(np.asarray(a.mjd_mid).tolist(), np.asarray(b.mjd_mid).tolist())

    def test_modes_match_in_memory(self):
        stock, _ = self._run("stock", lazy=False)
        sel = stock.table.meta["image_selection"]
        self.assertEqual(len(sel["kept_indices"]), 13)  # image 4 was dropped
        self.assertNotIn(4, sel["kept_indices"])

        psi_phi, _ = self._run("psi_phi", lazy=True, streaming_psi_phi=True)
        self._assert_same_tables(stock, psi_phi)

        results, returned = self._run("results", lazy=False, streaming_results=True)
        self._assert_same_tables(stock, results)
        self.assertEqual(len(returned), 0)
        self.assertEqual(returned.table.meta["streamed_rows"], len(stock))

        both, _ = self._run("both", lazy=True, streaming_psi_phi=True, streaming_results=True)
        self._assert_same_tables(stock, both)

    def test_streamed_results_in_several_batches(self):
        stock, _ = self._run("stock_b", lazy=False)
        out = self.dir / "batched.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=True)
        work.config = _make_config(out, streaming_psi_phi=True, streaming_results=True)
        runner = SearchRunner()
        original = runner.load_and_filter_results
        runner.load_and_filter_results = lambda search, config, **kw: original(
            search, config, batch_size=max(1, len(stock) // 5), **kw
        )
        runner.run_search_from_work_unit(work)
        import pyarrow.parquet as pq

        self.assertGreater(pq.ParquetFile(out).metadata.num_row_groups, 1)
        self._assert_same_tables(stock, Results.read_table(out))

    def test_streamed_empty_result(self):
        stock, _ = self._run("stock_e", lazy=False, lh_level=1.0e9)
        streamed, returned = self._run(
            "stream_e", lazy=True, lh_level=1.0e9, streaming_psi_phi=True, streaming_results=True
        )
        self.assertEqual(len(stock), 0)
        self.assertEqual(len(streamed), 0)
        self.assertEqual(returned.table.meta["streamed_rows"], 0)
        self.assertEqual(stock.table.meta["image_selection"], streamed.table.meta["image_selection"])

    def test_streaming_requires_lazy_work_unit(self):
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
        work.config = _make_config(self.dir / "x.parquet", streaming_psi_phi=True)
        with self.assertRaises(ValueError):
            SearchRunner().run_search_from_work_unit(work)

    def test_conflicting_settings_are_rejected(self):
        out = self.dir / "c.parquet"
        self.assertTrue(_make_config(out, streaming_psi_phi=True, streaming_results=True).validate())
        for bad in (
            {"streaming_psi_phi": True, "coadds": ["mean"]},
            {"streaming_psi_phi": True, "encode_num_bytes": 2},
            {"streaming_psi_phi": True, "compute_ra_dec": True},
            {"streaming_results": True, "do_clustering": True},
            {"streaming_results": True, "max_results": 100},
        ):
            self.assertFalse(_make_config(out, **bad).validate(), bad)
        self.assertFalse(_make_config(None, streaming_results=True).validate())
        self.assertFalse(_make_config(self.dir / "c.ecsv", streaming_results=True).validate())

    def test_stack_search_streaming_guards(self):
        search = kb.StackSearch(3, 20, 30)
        self.assertFalse(search.layers_finalized)
        sci = np.ones((20, 30), dtype=np.float32)
        var = np.full((20, 30), 2.0, dtype=np.float32)
        psf = np.ones((1, 1), dtype=np.float32)
        with self.assertRaises(RuntimeError):
            search.search_all([Trajectory()], False)  # not finalized
        with self.assertRaises(RuntimeError):
            search.append_layer(np.ones((5, 5), dtype=np.float32), np.ones((5, 5), dtype=np.float32), psf)
        search.append_layer(sci, var, psf, False)
        search.append_layer(sci, var, psf, False)
        with self.assertRaises(RuntimeError):
            search.finalize_layers([0.0])  # wrong number of times
        search.finalize_layers([0.0, 1.0])
        self.assertTrue(search.layers_finalized)
        self.assertEqual(search.num_images, 2)
        with self.assertRaises(RuntimeError):
            search.append_layer(sci, var, psf, False)  # already finalized


if __name__ == "__main__":
    unittest.main()
