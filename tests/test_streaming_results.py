"""Tests of streamed result output and the block-wise near-duplicate filter.

Both modes, alone and combined with the GPU-resident psi/phi build, must give
the same result file as the default path.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import kbmod.search as kb
from kbmod.configuration import SearchConfiguration
from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.results import Results, ResultsStreamWriter
from kbmod.run_search import SearchRunner
from kbmod.search import Trajectory
from kbmod.wcs_utils import make_fake_wcs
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


class TestStreamingResults(unittest.TestCase):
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

    def _run(self, name, lazy=False, **flags):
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
        for col in a.colnames:
            self.assertIs(type(a.table[col]), type(b.table[col]), f"column class of {col} differs")
            self.assertEqual(a.table[col].shape, b.table[col].shape, col)
            self.assertEqual(a.table[col].dtype, b.table[col].dtype, col)
            np.testing.assert_array_equal(np.ma.getmaskarray(a.table[col]), np.ma.getmaskarray(b.table[col]))
        for key in ("image_selection", "num_img", "dims", "dropped_columns", "separate_col_files"):
            self.assertEqual(a.table.meta.get(key), b.table.meta.get(key), key)
        self.assertEqual(np.asarray(a.mjd_mid).tolist(), np.asarray(b.mjd_mid).tolist())

    def _footer(self, name):
        """The Astropy table description stored in a result file (column types and classes)."""
        import pyarrow.parquet as pq
        from astropy.table import meta as astropy_meta

        raw = pq.read_metadata(self.dir / f"{name}.parquet").metadata[b"table_meta_yaml"].decode("utf-8")
        header = astropy_meta.get_header_from_yaml(raw.splitlines())
        return header["datatype"], header["meta"].get("__serialized_columns__")

    def _run_batched(self, name, batch_size, **flags):
        """Run with a small batch size, so that the result is built from several batches."""
        out = self.dir / f"{name}.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
        work.config = _make_config(out, **flags)
        runner = SearchRunner()
        original = runner.load_and_filter_results
        runner.load_and_filter_results = lambda search, config, **kw: original(
            search, config, batch_size=batch_size, **kw
        )
        returned = runner.run_search_from_work_unit(work)
        return Results.read_table(out), returned

    def test_modes_match_default(self):
        stock, _ = self._run("stock")
        sel = stock.table.meta["image_selection"]
        self.assertEqual(len(sel["kept_indices"]), 13)  # image 4 was dropped
        self.assertNotIn(4, sel["kept_indices"])

        results, returned = self._run("results", streaming_results=True)
        self._assert_same_tables(stock, results)
        self.assertEqual(len(returned), 0)
        self.assertEqual(returned.table.meta["streamed_rows"], len(stock))

        chunked, _ = self._run("chunked", chunked_near_dup=True)
        self._assert_same_tables(stock, chunked)

        both, _ = self._run("both", streaming_results=True, chunked_near_dup=True)
        self._assert_same_tables(stock, both)

    @unittest.skipIf(not kb.HAS_CUDA, "Skipping test (no GPU detected)")
    def test_modes_match_default_gpu_resident(self):
        stock, _ = self._run("stock_g")
        everything, returned = self._run(
            "all_g", gpu_resident_psi_phi=True, streaming_results=True, chunked_near_dup=True
        )
        self._assert_same_tables(stock, everything)
        self.assertEqual(returned.table.meta["streamed_rows"], len(stock))

    def test_results_view_and_indexing(self):
        """The result view shares the buffer layout and get_results_at follows the given order."""
        img = np.ones((8, 8), dtype=np.float32)
        search = kb.StackSearch([img], [img], [np.ones((1, 1), dtype=np.float32)], [0.0], -1, False)
        trjs = [
            Trajectory(x=i, y=2 * i, vx=0.5 * i, vy=-1.0 * i, flux=3.0, lh=10.0 - i, obs_count=i)
            for i in range(6)
        ]
        search.set_results(trjs)
        view = search.get_results_view()
        self.assertEqual(len(view), 6)
        self.assertFalse(view.flags.writeable)
        self.assertEqual(view["x"].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(view["y"].tolist(), [0, 2, 4, 6, 8, 10])
        self.assertEqual(view["obs_count"].tolist(), [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(view["vx"], np.float32(0.5) * np.arange(6, dtype=np.float32))
        np.testing.assert_array_equal(view["lh"], np.float32(10.0) - np.arange(6, dtype=np.float32))
        del view
        picked = search.get_results_at(np.array([4, 0, 4]))
        self.assertEqual([t.x for t in picked], [4, 0, 4])
        self.assertEqual([t.vy for t in picked], [-4.0, 0.0, -4.0])
        with self.assertRaises(IndexError):
            search.get_results_at(np.array([6]))

    def test_streamed_results_in_several_batches(self):
        stock, _ = self._run("stock_b")
        out = self.dir / "batched.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
        work.config = _make_config(out, streaming_results=True, chunked_near_dup=True)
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
        stock, _ = self._run("stock_e", lh_level=1.0e9)
        streamed, returned = self._run("stream_e", lh_level=1.0e9, streaming_results=True)
        self.assertEqual(len(stock), 0)
        self.assertEqual(len(streamed), 0)
        self.assertEqual(returned.table.meta["streamed_rows"], 0)
        self.assertEqual(stock.table.meta["image_selection"], streamed.table.meta["image_selection"])

    def test_streamed_file_keeps_the_wcs(self):
        """A streamed result file carries the WorkUnit's WCS, with rows or without.

        The stream writer sets ``Results.wcs``, which is what ``write_table`` saves. The
        in-memory path's own assignment is corrected separately, so only streamed files
        are checked here.
        """
        wcs = make_fake_wcs(20.0, -5.0, 60, 72, deg_per_pixel=0.001)
        expected = dict(wcs.to_header(relax=True))
        cases = (
            ("wcs_stream", {"streaming_results": True, "chunked_near_dup": True}),
            ("wcs_stream_empty", {"streaming_results": True, "lh_level": 1.0e9}),
        )
        for name, flags in cases:
            out = self.dir / f"{name}.parquet"
            work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
            work.wcs = wcs
            work.config = _make_config(out, **flags)
            SearchRunner().run_search_from_work_unit(work)
            read = Results.read_table(out)
            self.assertEqual(len(read) == 0, "empty" in name, name)
            self.assertIsNotNone(read.wcs, name)
            self.assertEqual(dict(read.wcs.to_header(relax=True)), expected, name)
            self.assertEqual(tuple(read.wcs.pixel_shape), tuple(wcs.pixel_shape), name)

    def test_file_records_the_same_column_classes(self):
        """The file must describe its columns as the in-memory path does (masked per-observation
        columns), for one batch and for several."""
        stock, _ = self._run("cls_stock")
        size = max(1, len(stock) // 4)
        self._run_batched("cls_stock_b", size)
        self._run("cls_stream", streaming_results=True)
        streamed, _ = self._run_batched("cls_stream_b", size, streaming_results=True, chunked_near_dup=True)
        datatype, serialized = self._footer("cls_stock")
        self.assertIsNotNone(serialized)
        self.assertIn("psi_curve", serialized)
        for name in ("cls_stock_b", "cls_stream", "cls_stream_b"):
            self.assertEqual(self._footer(name), (datatype, serialized), name)
        self._assert_same_tables(stock, streamed)
        self.assertTrue(hasattr(streamed.table["psi_curve"], "mask"))
        self.assertFalse(np.ma.getmaskarray(streamed.table["obs_valid"]).any())

    def test_all_rows_filtered_out(self):
        """Candidates reach the batch filter but none survive: the empty output must have the
        filtered columns, as it does without streaming."""

        def reject_all(clipper, result_data):
            result_data.table["likelihood"] = np.zeros(len(result_data), dtype=np.float32)

        with mock.patch("kbmod.run_search.apply_clipped_sigma_g", reject_all):
            stock, _ = self._run_batched("none_stock", 50)
            streamed, returned = self._run_batched("none_stream", 50, streaming_results=True)
        self.assertEqual(len(stock), 0)
        self.assertEqual(len(streamed), 0)
        self.assertIn("psi_curve", stock.colnames)
        self.assertEqual(returned.table.meta["streamed_rows"], 0)
        self.assertEqual(stock.colnames, streamed.colnames)
        for col in stock.colnames:
            self.assertIs(type(stock.table[col]), type(streamed.table[col]), col)
            self.assertEqual(stock.table[col].dtype, streamed.table[col].dtype, col)
            self.assertEqual(stock.table[col].shape, streamed.table[col].shape, col)
        self.assertEqual(self._footer("none_stock"), self._footer("none_stream"))
        self.assertEqual(sorted(p.name for p in self.dir.glob("none_stream*")), ["none_stream.parquet"])

    def test_result_view_blocks_changes(self):
        """The result buffer cannot be changed while a view of it is alive."""
        img = np.ones((8, 8), dtype=np.float32)
        search = kb.StackSearch([img], [img], [np.ones((1, 1), dtype=np.float32)], [0.0], -1, False)
        trjs = [Trajectory(x=i, y=i, vx=0.0, vy=0.0, flux=1.0, lh=5.0 - i, obs_count=1) for i in range(4)]
        search.set_results(trjs)
        view = search.get_results_view()
        xs = view["x"]
        for change in (
            lambda: search.set_results(trjs * 50),
            search.clear_results,
            lambda: search.search_all(trjs, False),
        ):
            with self.assertRaises(RuntimeError):
                change()
        self.assertEqual(xs.tolist(), [0, 1, 2, 3])
        del view
        with self.assertRaises(RuntimeError):
            search.clear_results()  # A column sliced from the view still counts.
        self.assertEqual(xs.tolist(), [0, 1, 2, 3])
        del xs
        search.set_results(trjs * 50)
        self.assertEqual(search.get_number_total_results(), 200)
        second = search.get_results_view()
        del search  # The view keeps the search object alive.
        self.assertEqual(len(second), 200)

    def test_original_do_core_search_signature_still_works(self):
        """A runner subclass written against the three-argument do_core_search keeps working."""
        calls = []

        class OldStyleRunner(SearchRunner):
            def do_core_search(self, config, stack, trj_generator):
                calls.append(1)
                return super().do_core_search(config, stack, trj_generator)

        stock, _ = self._run("old_stock")
        out = self.dir / "old_runner.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
        work.config = _make_config(out)
        OldStyleRunner().run_search_from_work_unit(work)
        self.assertEqual(calls, [1])
        self._assert_same_tables(stock, Results.read_table(out))

    def test_temporary_files(self):
        """Temporary files sit beside the output under fixed names, are removed on success and on
        failure, and leftovers from a killed run are cleared by the next run."""
        out = self.dir / "tmpfiles.parquet"
        partial = self.dir / "tmpfiles.parquet.partial"
        batch_file = self.dir / "tmpfiles.partial-batch.parquet"
        partial.write_bytes(b"stale")
        batch_file.write_bytes(b"stale")

        def one_row():
            return Results.from_trajectories(
                [Trajectory(x=1, y=2, vx=0.0, vy=0.0, flux=1.0, lh=5.0, obs_count=3)]
            )

        writer = ResultsStreamWriter(out)
        self.assertFalse(partial.exists() or batch_file.exists())  # Stale files were cleared.
        writer.write(one_row())
        self.assertTrue(partial.exists())
        self.assertFalse(batch_file.exists() or out.exists())
        writer.close()
        self.assertEqual(sorted(p.name for p in self.dir.glob("tmpfiles*")), ["tmpfiles.parquet"])
        self.assertEqual(len(Results.read_table(out)), 1)
        writer.abort()  # No effect once closed.
        self.assertTrue(out.exists())

        # An aborted run leaves nothing behind.
        aborted = self.dir / "aborted.parquet"
        writer = ResultsStreamWriter(aborted)
        writer.write(one_row())
        writer.abort()
        self.assertEqual(list(self.dir.glob("aborted*")), [])

        # The batch file can be sent elsewhere.
        other = self.dir / "elsewhere"
        other.mkdir()
        seen = []
        writer = ResultsStreamWriter(self.dir / "redirect.parquet", temp_dir=other)
        original = writer._write_single
        writer._write_single = lambda results, path: (seen.append(Path(path).parent), original(results, path))
        writer.write(one_row())
        writer.close()
        self.assertEqual(seen, [other])
        self.assertEqual(list(other.iterdir()), [])

        # An empty file is renamed into place, so it is written beside the output and
        # never in temp_dir, which may be on another filesystem.
        seen = []
        writer = ResultsStreamWriter(self.dir / "redirect_empty.parquet", temp_dir=other)
        original_empty = writer._write_single
        writer._write_single = lambda results, path: (
            seen.append(Path(path).parent),
            original_empty(results, path),
        )
        writer.close()
        self.assertEqual(seen, [self.dir])
        self.assertEqual(len(Results.read_table(self.dir / "redirect_empty.parquet")), 0)
        self.assertEqual(list(other.iterdir()), [])
        self.assertEqual(list(self.dir.glob("*.partial*")), [])

    def test_failure_after_the_search_drops_the_partial_file(self):
        """A failure while finishing the file must not leave a partial file behind."""
        out = self.dir / "fail_close.parquet"
        work = WorkUnit.from_sharded_fits("wu.fits", str(self.dir), lazy=False)
        work.config = _make_config(out, streaming_results=True)
        with mock.patch("kbmod.results.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                SearchRunner().run_search_from_work_unit(work)
        self.assertEqual(list(self.dir.glob("fail_close*")), [])

    def test_validation_reports_every_conflict(self):
        out = self.dir / "v.parquet"
        config = _make_config(
            out, streaming_results=True, do_clustering=True, max_results=100, compute_ra_dec=True
        )
        self.assertEqual(len(config.streaming_results_conflicts()), 3)
        with self.assertLogs("kbmod.configuration", level="WARNING") as logs:
            self.assertFalse(config.validate())
        self.assertEqual(len(logs.output), 3)
        # The defaults alone conflict: clustering, max_results, the stamp type and RA/dec are all on.
        defaults = SearchConfiguration.from_dict({"streaming_results": True, "result_filename": str(out)})
        self.assertEqual(len(defaults.streaming_results_conflicts()), 4)
        # Any max_results at or below -1 means no limit, as in the runner.
        self.assertTrue(_make_config(out, streaming_results=True, max_results=-5).validate())

    def test_separate_col_files_are_refused(self):
        out = self.dir / "sep.parquet"
        self.assertTrue(
            _make_config(out, streaming_results=True, separate_col_files=["all_stamps"]).validate()
        )
        for patterns in (["psi_curve"], ["all_stamps", ".*_curve"], ["obs_valid"], ["("]):
            self.assertFalse(
                _make_config(out, streaming_results=True, separate_col_files=patterns).validate(), patterns
            )
            self.assertTrue(
                _make_config(out, separate_col_files=patterns[:1] if patterns != ["("] else []).validate()
            )
        # The writer also refuses, in case a column appears that the configuration check does not know.
        writer = ResultsStreamWriter(out, separate_col_files=["extra"])
        batch = Results.from_trajectories(
            [Trajectory(x=1, y=2, vx=0.0, vy=0.0, flux=1.0, lh=5.0, obs_count=3)]
        )
        batch.table["extra"] = [1.0]
        with self.assertRaises(ValueError):
            writer.write(batch)
        writer.abort()
        self.assertFalse(out.exists())

    def test_conflicting_settings_are_rejected(self):
        out = self.dir / "c.parquet"
        self.assertTrue(_make_config(out, streaming_results=True, chunked_near_dup=True).validate())
        for bad in (
            {"streaming_results": True, "do_clustering": True},
            {"streaming_results": True, "max_results": 100},
            {"streaming_results": True, "track_filtered": True},
        ):
            self.assertFalse(_make_config(out, **bad).validate(), bad)
        self.assertFalse(_make_config(None, streaming_results=True).validate())
        self.assertFalse(_make_config(self.dir / "c.ecsv", streaming_results=True).validate())


if __name__ == "__main__":
    unittest.main()
