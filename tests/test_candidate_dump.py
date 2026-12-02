"""Tests of the candidate dump: the dump must hold everything needed to finish the
search on the CPU and reproduce the default result file exactly."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import kbmod.search as kb
from kbmod.candidate_dump import candidate_dump_paths, iter_candidate_dump, read_candidate_dump_info
from kbmod.configuration import SearchConfiguration
from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.filters.sigma_g_filter import SigmaGClipping, apply_clipped_sigma_g
from kbmod.results import Results
from kbmod.run_search import SearchRunner
from kbmod.search import InvalidPixelReason, Trajectory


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


def _finish_from_dump(result_filename):
    """Redo the CPU-only steps of ``load_and_filter_results`` from a dump."""
    info = read_candidate_dump_info(result_filename)
    config = SearchConfiguration.from_yaml(info["config"])
    bnds = config["sigmaG_lims"] if config["sigmaG_lims"] is not None else [25, 75]
    clipper = SigmaGClipping(bnds[0], bnds[1], 2, config["clip_negative"])
    keep = Results()
    for batch in iter_candidate_dump(result_filename):
        trjs = [
            Trajectory(
                x=int(x),
                y=int(y),
                vx=float(vx),
                vy=float(vy),
                flux=float(flux),
                lh=float(lh),
                obs_count=int(n),
            )
            for x, y, vx, vy, lh, flux, n in zip(
                batch["x"],
                batch["y"],
                batch["vx"],
                batch["vy"],
                batch["likelihood"],
                batch["flux"],
                batch["obs_count"],
            )
        ]
        part = Results.from_trajectories(trjs)
        reasons = batch["obs_invalid_reason"].astype(np.int32)
        part.update_obs_valid(reasons == InvalidPixelReason.VALID, reason=reasons, drop_empty_rows=False)
        part.add_psi_phi_data(batch["psi_curve"], batch["phi_curve"])
        apply_clipped_sigma_g(clipper, part)
        row_mask = part["obs_count"] >= config["num_obs"]
        if config["lh_level"] > 0.0:
            row_mask = row_mask & (part["likelihood"] >= config["lh_level"])
        part.filter_rows(row_mask, "sigma-g")
        keep.extend(part)
    return keep, info


class TestCandidateDump(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def _make_work_unit(self):
        # Built fresh for every run, since a search filters its WorkUnit's images in place.
        times = create_fake_times(14, t0=60000.0, obs_per_day=7, intra_night_gap=0.02)
        ds = FakeDataSet(72, 60, times, mask_fraction=0.05, use_seed=11)
        for x, y, vx, vy in [(20, 25, 1.0, -0.5), (45, 30, -0.75, 0.8), (30, 12, 0.3, 1.2)]:
            ds.insert_object(Trajectory(x=x, y=y, vx=vx, vy=vy, flux=400.0))
        ds.stack_py.sci[4][:, :50] = np.nan
        ds.stack_py.var[4][:, :50] = np.nan
        return ds.get_work_unit()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, name, batch_size=None, **flags):
        out = self.dir / f"{name}.parquet"
        work = self._make_work_unit()
        work.config = _make_config(out, **flags)
        runner = SearchRunner()
        if batch_size is not None:
            original = runner.load_and_filter_results
            runner.load_and_filter_results = lambda search, config, **kw: original(
                search, config, batch_size=batch_size, **kw
            )
        return out, runner.run_search_from_work_unit(work)

    def _check_dump_reproduces(self, **flags):
        stock_path, _ = self._run("stock")
        stock = Results.read_table(stock_path)
        self.assertGreater(len(stock), 0)

        out, returned = self._run("dump", batch_size=max(1, len(stock) // 3), dump_candidates=True, **flags)
        self.assertFalse(out.exists())  # No result table is written.
        self.assertEqual(len(returned), 0)
        data_path, sidecar_path = candidate_dump_paths(out)
        self.assertTrue(data_path.is_file() and sidecar_path.is_file())

        rebuilt, info = _finish_from_dump(out)
        self.assertGreater(len(info["batches"]), 1)
        self.assertTrue(info["kbmod"]["version"])
        self.assertIn("git_commit", info["kbmod"])
        self.assertGreaterEqual(info["num_rows"], len(stock))
        self.assertEqual(returned.table.meta["dumped_candidates"], info["num_rows"])
        self.assertEqual(info["meta"]["image_selection"], stock.table.meta["image_selection"])
        self.assertEqual(info["meta"]["num_img"], stock.table.meta["num_img"])
        self.assertEqual(info["mjd_utc_mid"], np.asarray(stock.mjd_mid).tolist())

        self.assertEqual(len(rebuilt), len(stock))
        for col in (
            "x",
            "y",
            "vx",
            "vy",
            "likelihood",
            "flux",
            "obs_count",
            "obs_valid",
            "psi_curve",
            "phi_curve",
        ):
            a, b = np.ascontiguousarray(stock[col]), np.ascontiguousarray(rebuilt[col])
            self.assertEqual(a.dtype, b.dtype, col)
            self.assertEqual(a.tobytes(), b.tobytes(), f"column {col} differs")
        if "obs_invalid_reason" in stock.colnames:
            np.testing.assert_array_equal(stock["obs_invalid_reason"], rebuilt["obs_invalid_reason"])

    def test_dump_reproduces_default_results(self):
        self._check_dump_reproduces()

    @unittest.skipIf(not kb.HAS_CUDA, "Skipping test (no GPU detected)")
    def test_dump_reproduces_default_results_gpu_resident(self):
        self._check_dump_reproduces(gpu_resident_psi_phi=True)

    def test_corruption_and_incomplete_dumps_are_rejected(self):
        out, _ = self._run("dump", dump_candidates=True)
        data_path, sidecar_path = candidate_dump_paths(out)
        info = read_candidate_dump_info(out)
        self.assertGreater(info["num_rows"], 0)

        # Flip one byte in the middle of the data.
        raw = bytearray(data_path.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        data_path.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            for _ in iter_candidate_dump(out):
                pass

        # A truncated data file and a missing sidecar are both refused.
        data_path.write_bytes(bytes(raw[:-10]))
        with self.assertRaises(ValueError):
            read_candidate_dump_info(out)
        sidecar_path.unlink()
        with self.assertRaises(FileNotFoundError):
            read_candidate_dump_info(out)

    def test_settings(self):
        self.assertTrue(_make_config(self.dir / "a.parquet", dump_candidates=True).validate())
        self.assertFalse(_make_config(None, dump_candidates=True).validate())
        self.assertFalse(
            _make_config(self.dir / "a.parquet", dump_candidates=True, generate_psi_phi=False).validate()
        )


if __name__ == "__main__":
    unittest.main()
