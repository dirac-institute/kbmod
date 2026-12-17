"""Test some of the functions needed for running the search."""

import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.table import Table
from astropy.time import Time

from kbmod.configuration import SearchConfiguration
from kbmod.fake_data.fake_data_creator import FakeDataSet, create_fake_times
from kbmod.reprojection_utils import fit_barycentric_wcs
from kbmod.results import Results
from kbmod.run_search import (
    SearchRunner,
    _get_coadd_types,
    append_positions_to_results,
    configure_kb_search_stack,
)
from kbmod.search import *
from kbmod.trajectory_generator import VelocityGridSearch
from kbmod.wcs_utils import make_fake_wcs
from kbmod.work_unit import WorkUnit


class test_run_search(unittest.TestCase):
    def test_image_selection_provenance(self):
        # Duplicate epochs cannot identify input images on their own.
        times = [60676.0, 60677.0, 60677.0, 60678.0]
        for with_workunit in [False, True]:
            for threshold, indices in [(0.5, [0, 2, 3]), (1.0, [0, 1, 2, 3])]:
                with self.subTest(workunit=with_workunit, threshold=threshold):
                    with tempfile.TemporaryDirectory() as tmp:
                        stack = FakeDataSet(10, 6, times).stack_py
                        stack.sci[1][:] = np.nan
                        stack.sci[2][:3] = np.nan  # Exactly at the inclusive threshold.
                        path = Path(tmp) / "results.parquet"
                        config = SearchConfiguration(
                            {
                                "max_masked_pixels": threshold,
                                "stamp_type": None,
                                "do_clustering": False,
                                "compute_ra_dec": False,
                                "save_config": False,
                                "result_filename": str(path),
                            }
                        )
                        work = None
                        if with_workunit:
                            # Existing WorkUnit format: no new provenance field needed.
                            work = WorkUnit(stack, config)
                            work.to_sharded_fits("legacy.fits", tmp)
                            work = WorkUnit.from_sharded_fits("legacy.fits", tmp)
                            stack = work.im_stack
                        runner = SearchRunner()
                        rows = Results.from_trajectories([Trajectory(x=1, y=1)])
                        rows.table["obs_valid"] = [[False] + [True] * (len(indices) - 1)]
                        with patch.object(runner, "do_core_search", return_value=rows):
                            result = runner.run_search(
                                config,
                                stack,
                                trj_generator=[],
                                workunit=work,
                                extra_meta={"image_selection": "stale caller metadata"},
                            )
                        expected = {
                            "version": 1,
                            "stage": "max_masked_pixels",
                            "threshold": threshold,
                            "input_mjd_utc_mid": times,
                            "masked_fractions": [0.0, 1.0, 0.5, 0.0],
                            "kept_indices": indices,
                        }
                        loaded = Results.read_table(path)
                        chunk = next(Results.read_table_chunks(path, chunk_size=1))
                        for res in [result, loaded, chunk]:
                            self.assertEqual(res.table.meta["image_selection"], expected)
                            np.testing.assert_array_equal(res.mjd_mid, np.asarray(times)[indices])
                            self.assertFalse(res["obs_valid"][0][0])
                        # Older results have no record; both readers must still load them.
                        del loaded.table.meta["image_selection"]
                        loaded.write_table(path)
                        self.assertIsNone(Results.read_table(path).table.meta.get("image_selection"))
                        self.assertIsNone(
                            next(Results.read_table_chunks(path)).table.meta.get("image_selection")
                        )

    def test_image_selection_empty_results(self):
        stack = FakeDataSet(10, 6, [60676.0, 60677.0]).stack_py
        runner = SearchRunner()
        config = SearchConfiguration({"stamp_type": None, "do_clustering": False})
        with patch.object(runner, "do_core_search", return_value=Results()):
            results = runner.run_search(config, stack, trj_generator=[])
        self.assertEqual(len(results), 0)
        self.assertEqual(results.table.meta["image_selection"]["kept_indices"], [0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in ["parquet", "ecsv"]:
                path = Path(tmp) / f"empty.{suffix}"
                results.write_table(path)
                self.assertEqual(
                    Results.read_table(path).table.meta["image_selection"],
                    results.table.meta["image_selection"],
                )

    def test_required_coadd_types(self):
        config = SearchConfiguration()
        self.assertEqual(_get_coadd_types(config), {"sum"})

        config.set("stamp_type", None)
        self.assertEqual(_get_coadd_types(config), set())

        config.set("coadds", ["median"])
        self.assertEqual(_get_coadd_types(config), {"median"})

        config.set("peak_offset_max", 2)
        self.assertEqual(_get_coadd_types(config), {"mean", "median"})

        config.set("cnn_filter", True)
        config.set("cnn_coadd_type", "sum")
        self.assertEqual(_get_coadd_types(config), {"mean", "median", "sum"})

    def test_optional_result_stamp_columns(self):
        fake_ds = FakeDataSet(15, 10, create_fake_times(3, t0=60676.0))
        trj = Trajectory(x=7, y=5, vx=0.0, vy=0.0, obs_count=3, lh=100.0)

        def run_with(config):
            runner = SearchRunner()
            with patch.object(
                runner,
                "do_core_search",
                return_value=Results.from_trajectories([trj]),
            ):
                return runner.run_search(config, fake_ds.stack_py)

        config = SearchConfiguration({"do_clustering": False})
        results = run_with(config)
        self.assertIn("stamp", results.colnames)
        self.assertIn("coadd_sum", results.colnames)

        config = SearchConfiguration({"do_clustering": False, "stamp_type": None})
        with patch("kbmod.run_search.append_coadds") as append:
            results = run_with(config)
        append.assert_not_called()
        self.assertNotIn("stamp", results.colnames)
        self.assertFalse(any(col.startswith("coadd_") for col in results.colnames))

        config = SearchConfiguration({"do_clustering": False, "stamp_type": None, "coadds": ["mean"]})
        results = run_with(config)
        self.assertNotIn("stamp", results.colnames)
        self.assertIn("coadd_mean", results.colnames)

        config = SearchConfiguration({"do_clustering": False, "stamp_type": None, "save_all_stamps": True})
        results = run_with(config)
        self.assertNotIn("stamp", results.colnames)
        self.assertFalse(any(col.startswith("coadd_") for col in results.colnames))
        self.assertIn("all_stamps", results.colnames)

    @unittest.skipIf(not kb_has_gpu(), "Skipping test (no GPU detected)")
    def test_run_search_bad_config(self):
        """Test cases where the search configuration is bad."""
        num_times = 20
        width = 150
        height = 100

        fake_times = create_fake_times(num_times, t0=60676.0)
        fake_ds = FakeDataSet(width, height, fake_times)

        runner = SearchRunner()

        # Turn off the warnings for this test.
        logging.disable(logging.CRITICAL)

        # Bad results_per_pixel.
        config = SearchConfiguration()
        config.set("results_per_pixel", -1)
        self.assertRaises(ValueError, runner.run_search, config, fake_ds.stack_py)

        # Bad search bounds.
        config = SearchConfiguration()
        config.set("x_pixel_bounds", [20, 10])
        self.assertRaises(ValueError, runner.run_search, config, fake_ds.stack_py)

        config = SearchConfiguration()
        config.set("y_pixel_bounds", [20, 10])
        self.assertRaises(ValueError, runner.run_search, config, fake_ds.stack_py)

        # Re-enable warnings.
        logging.disable(logging.NOTSET)

    @unittest.skipIf(not kb_has_gpu(), "Skipping test (no GPU detected)")
    def test_run_search_auto_config(self):
        """Test that if we set num_obs to high, we down scale it."""
        num_times = 10
        width = 15
        height = 10

        fake_times = create_fake_times(num_times, t0=60676.0)
        fake_ds = FakeDataSet(width, height, fake_times)
        runner = SearchRunner()

        config = SearchConfiguration()
        config.set("num_obs", 21)

        # We also set the generator config so we do not get warnings about
        # a lack of ecliptic angles.
        generator_config = {
            "name": "EclipticCenteredSearch",
            "velocities": [92.0, 526.0, 257],
            "angles": [-np.pi / 15, np.pi / 15, 129],
            "angle_units": "radian",
            "velocity_units": "pix / d",
            "given_ecliptic": 0.0,
        }
        config.set("generator_config", generator_config)

        _ = runner.run_search(config, fake_ds.stack_py)
        self.assertEqual(config["num_obs"], 10)

    def test_load_and_filter_results(self):
        num_times = 50
        width = 20
        height = 5
        num_trjs = 10

        # Create a series of (unmoving) fake Trajectories to check.
        trjs = [Trajectory(x=i, y=0, vx=0.0, vy=0.0, obs_count=num_times, lh=100.0) for i in range(num_trjs)]

        # Create a fake dataset.
        fake_times = create_fake_times(num_times, t0=60676.0)
        fake_ds = FakeDataSet(width, height, fake_times)

        # Trajectory x is given x outliers.
        for i in range(num_times):
            sci = fake_ds.stack_py.sci[i]
            for x, trj in enumerate(trjs):
                if i < 2 * x:
                    sci[trj.y, trj.x] = 2000.0
                else:
                    sci[trj.y, trj.x] = 10.0

        # Set up the search object.  We turn off near duplicate filtering because
        # the trajectories are all near duplicates.
        config = SearchConfiguration()
        config.set("num_obs", 39)
        config.set("lh_level", 1.0)
        config.set("sigmaG_filter", True)
        config.set("sigmaG_lims", [10, 90])
        config.set("near_dup_thresh", None)

        search = StackSearch(
            fake_ds.stack_py.sci,
            fake_ds.stack_py.var,
            fake_ds.stack_py.psfs,
            fake_ds.stack_py.zeroed_times,
        )
        configure_kb_search_stack(search, config)

        # Try extracting before we have inserted any results. We should get an empty Results.
        runner = SearchRunner()
        results_empty = runner.load_and_filter_results(search, config, batch_size=10)
        self.assertEqual(len(results_empty), 0)

        # Insert the fake results.
        search.set_results(trjs)

        # Extract the (fake) results from the runner. We filter a bunch of
        # results that fall below 10 observations.
        runner = SearchRunner()
        results = runner.load_and_filter_results(search, config, batch_size=10)
        self.assertLess(len(results), 10)
        self.assertGreater(len(results), 2)

        # Reload with a different batch size and confirm we get the same results.
        results2 = runner.load_and_filter_results(search, config, batch_size=2)
        self.assertEqual(len(results2), len(results))
        results1 = runner.load_and_filter_results(search, config, batch_size=1)
        self.assertEqual(len(results1), len(results))

        # Re-extract without sigma-G filtering. We do not filter any results, but
        # still generate the psi and phi curves.
        config.set("sigmaG_filter", False)
        results = runner.load_and_filter_results(search, config)
        self.assertEqual(len(results), 10)
        self.assertTrue("psi_curve" in results.colnames)
        self.assertTrue("phi_curve" in results.colnames)

        # Turn off psi and phi curve generation and confirm we do not produce those.
        config.set("generate_psi_phi", False)
        results = runner.load_and_filter_results(search, config)
        self.assertEqual(len(results), 10)
        self.assertFalse("psi_curve" in results.colnames)
        self.assertFalse("phi_curve" in results.colnames)

    def test_append_positions_to_results_global(self):
        # Create a fake WorkUnit with 20 times, a completely random image stack,
        # and no trajectories.
        num_times = 20
        width = 800
        height = 600
        t0 = 60676.0
        bary_dist = 500.0

        fake_times = create_fake_times(num_times, t0=t0)
        fake_ds = FakeDataSet(width, height, fake_times)

        # Create a global fake WCS,  one for each time (slightly shifted), and the EBD information.
        global_wcs = make_fake_wcs(20.0, 0.0, 800, 600, deg_per_pixel=0.5 / 3600.0)

        per_image_wcs = []
        for idx in range(num_times):
            # Each WCS is slight shifted from the global one.
            curr = make_fake_wcs(
                20.001 + idx / 1000.0,
                0.001 + idx / 1000.0,
                800,
                600,
                deg_per_pixel=0.5 / 3600.0,
            )
            per_image_wcs.append(curr)

        ebd_wcs, geo_dist = fit_barycentric_wcs(
            global_wcs,
            width,
            height,
            bary_dist,
            Time(t0, format="mjd"),
            EarthLocation.of_site("ctio"),
        )

        # Create the fake WorkUnit with this information.
        org_image_meta = Table(
            {
                "ebd_wcs": np.array([ebd_wcs] * num_times),
                "geocentric_distance": np.array([geo_dist] * num_times),
                "per_image_wcs": np.array(per_image_wcs),
            }
        )
        fake_wu = WorkUnit(
            im_stack=fake_ds.stack_py,
            config=SearchConfiguration(),
            wcs=ebd_wcs,
            reprojected=True,
            reprojection_frame="ebd",
            per_image_indices=[i for i in range(num_times)],
            barycentric_distance=bary_dist,
            obstimes=fake_times,
            org_image_meta=org_image_meta,
        )

        # Create three fake trajectories in the bounds of the images. We don't
        # bother actually inserting them into the pixels.
        trjs = [
            Trajectory(x=5, y=10, vx=1, vy=1, flux=1000.0, lh=1000.0, obs_count=num_times),
            Trajectory(x=400, y=300, vx=-5, vy=-2, flux=1000.0, lh=1000.0, obs_count=num_times),
            Trajectory(x=100, y=500, vx=10, vy=-10, flux=1000.0, lh=1000.0, obs_count=num_times),
        ]

        results = Results.from_trajectories(trjs)
        self.assertEqual(len(results), 3)

        append_positions_to_results(fake_wu, results)

        # The global RA should exist and be close to 20.0 for all observations.
        self.assertEqual(len(results["global_ra"]), 3)
        for i in range(3):
            self.assertEqual(len(results["global_ra"][i]), num_times)
            self.assertTrue(np.all(results["global_ra"][i] > 19.0))
            self.assertTrue(np.all(results["global_ra"][i] < 21.0))

        # The global Dec should exist and be close to 0.0 for all observations.
        self.assertEqual(len(results["global_dec"]), 3)
        for i in range(3):
            self.assertEqual(len(results["global_dec"][i]), num_times)
            self.assertTrue(np.all(results["global_dec"][i] > -1.0))
            self.assertTrue(np.all(results["global_dec"][i] < 1.0))

        # The per-image RA should exist, be close to (but not the same as)
        # the global RA for all observations.
        self.assertEqual(len(results["img_ra"]), 3)
        for i in range(3):
            self.assertEqual(len(results["img_ra"][i]), num_times)
            ra_diffs = np.abs(results["img_ra"][i] - results["global_ra"][i])
            self.assertTrue(np.all(ra_diffs > 0.0))
            self.assertTrue(np.all(ra_diffs < 1.0))

        # The per-image dec should exist, be close to (but not the same as)
        # the global dec for all observations.
        self.assertEqual(len(results["img_dec"]), 3)
        for i in range(3):
            self.assertEqual(len(results["img_dec"][i]), num_times)
            dec_diffs = np.abs(results["img_dec"][i] - results["global_dec"][i])
            self.assertTrue(np.all(dec_diffs > 0.0))
            self.assertTrue(np.all(dec_diffs < 1.0))

    def test_ebd_positions_round_trip_to_original_icrs(self):
        # Issue #1193: a mosaic position mapped back through the common WCS and the
        # nominal-distance inverse must give the observed direction of the original pixel
        # that the EBD WCS warped there, in both reverse callers.
        num_times = 3
        width, height = 400, 300
        bary_dist = 5.2
        observatory = EarthLocation.of_site("ctio")
        fake_times = create_fake_times(num_times, t0=60652.0903)
        fake_ds = FakeDataSet(width, height, fake_times)

        orig_wcs = make_fake_wcs(37.8715, 6.6963, height, width, deg_per_pixel=0.2 / 3600.0)
        ebd_wcses, geo_dists = [], []
        for t in fake_times:
            ebd, geo = fit_barycentric_wcs(
                orig_wcs, width, height, bary_dist, Time(t, format="mjd"), observatory, npoints=100, seed=1193
            )
            ebd_wcses.append(ebd)
            geo_dists.append(geo)
        common_wcs = ebd_wcses[0]

        work = WorkUnit(
            im_stack=fake_ds.stack_py,
            config=SearchConfiguration(),
            wcs=common_wcs,
            reprojected=True,
            reprojection_frame="ebd",
            per_image_indices=[[i] for i in range(num_times)],
            barycentric_distance=bary_dist,
            obstimes=fake_times,
            org_image_meta=Table(
                {
                    "ebd_wcs": np.array(ebd_wcses),
                    "geocentric_distance": np.array(geo_dists),
                    "per_image_wcs": np.array([orig_wcs] * num_times),
                }
            ),
            observatory=observatory,
        )

        # Stationary trajectories at a few mosaic pixels.
        pixels = [(200, 150), (20, 30), (380, 270)]
        trjs = [
            Trajectory(x=x, y=y, vx=0.0, vy=0.0, flux=100.0, lh=100.0, obs_count=num_times) for x, y in pixels
        ]
        results = Results.from_trajectories(trjs)
        append_positions_to_results(work, results)

        for i in range(num_times):
            from_wu = work.image_positions_to_original_icrs(
                [i] * len(pixels),
                [(float(x), float(y)) for x, y in pixels],
                input_format="xy",
                output_format="radec",
                filter_in_frame=False,
            )
            for k, (x, y) in enumerate(pixels):
                # Truth: the original pixel the warp sampled for this mosaic pixel.
                orig_xy = ebd_wcses[i].world_to_pixel(common_wcs.pixel_to_world(x, y))
                expected = orig_wcs.pixel_to_world(*orig_xy)

                from_results = SkyCoord(results["img_ra"][k][i], results["img_dec"][k][i], unit="deg")
                self.assertLess(from_results.separation(expected).arcsec, 1e-3)
                self.assertLess(from_wu[k].separation(expected).arcsec, 1e-3)

    def test_append_positions_to_results_no_global(self):
        # Create a fake WorkUnit with 20 times, a completely random image stack,
        # and no trajectories.
        num_times = 20
        fake_times = create_fake_times(num_times, t0=60676.0)
        fake_ds = FakeDataSet(800, 600, fake_times)

        # Append a global fake WCS and one for each time.
        all_wcs = []
        for idx in range(num_times):
            curr = make_fake_wcs(
                20.01 + idx / 100.0,
                0.01 + idx / 100.0,
                800,
                600,
                deg_per_pixel=0.5 / 3600.0,
            )
            all_wcs.append(curr)

        fake_wu = WorkUnit(
            im_stack=fake_ds.stack_py,
            config=SearchConfiguration(),
            wcs=None,
            per_image_wcs=all_wcs,
            reprojected=False,
            per_image_indices=[i for i in range(num_times)],
            obstimes=fake_times,
        )

        trjs = [
            Trajectory(x=5, y=10, vx=1, vy=1, flux=1000.0, lh=1000.0, obs_count=num_times),
            Trajectory(x=400, y=300, vx=-5, vy=-2, flux=1000.0, lh=1000.0, obs_count=num_times),
            Trajectory(x=100, y=500, vx=10, vy=-10, flux=1000.0, lh=1000.0, obs_count=num_times),
        ]

        results = Results.from_trajectories(trjs)
        self.assertEqual(len(results), 3)

        append_positions_to_results(fake_wu, results)

        # The global RA and global dec should not exist.
        self.assertNotIn("global_ra", results.colnames)
        self.assertNotIn("global_dec", results.colnames)

        # The per-image RA should exist, be close to 20.0 for all observations.
        self.assertEqual(len(results["img_ra"]), 3)
        for i in range(3):
            self.assertEqual(len(results["img_ra"][i]), num_times)
            self.assertTrue(np.all(results["img_ra"][i] > 19.0))
            self.assertTrue(np.all(results["img_ra"][i] < 21.0))

        # The global Dec should exist and be close to 0.0 for all observations.
        self.assertEqual(len(results["img_dec"]), 3)
        for i in range(3):
            self.assertEqual(len(results["img_dec"][i]), num_times)
            self.assertTrue(np.all(results["img_dec"][i] > -1.0))
            self.assertTrue(np.all(results["img_dec"][i] < 1.0))

    def test_core_search_cpu(self):
        # Create a very small fake data set.
        num_times = 20
        width = 50
        height = 60
        fake_times = [59000.0 + float(i) / num_times for i in range(num_times)]
        fake_ds = FakeDataSet(width, height, fake_times, psf_val=0.01)

        # Create a Trajectory for the object and insert it into the image stack.
        trj = Trajectory(x=17, y=12, vx=21.0, vy=16.0, flux=250.0)
        fake_ds.insert_object(trj)

        # Use a small grid of search trajectories around the true velocity.
        trj_gen = VelocityGridSearch(5, 15.0, 27.0, 5, 10.0, 22.0)
        config = SearchConfiguration()
        config.set("cpu_only", True)

        # Run the core search algorithm and confirm we find the inserted fake.
        runner = SearchRunner()
        keep = runner.do_core_search(config, fake_ds.stack_py, trj_gen)

        self.assertGreater(len(keep), 0)
        self.assertEqual(keep["x"][0], 17)
        self.assertEqual(keep["y"][0], 12)
        self.assertAlmostEqual(keep["vx"][0], 21.0)
        self.assertAlmostEqual(keep["vy"][0], 16.0)

    def test_core_search_dedup(self):
        # Create a very small fake data set.
        num_times = 20
        width = 50
        height = 60
        fake_times = [59000.0 + float(i) / num_times for i in range(num_times)]
        fake_ds = FakeDataSet(width, height, fake_times, psf_val=0.01)

        # Create a Trajectory for the object and insert it into the image stack.
        trj = Trajectory(x=17, y=12, vx=21.0, vy=15.0, flux=250.0)
        fake_ds.insert_object(trj)

        # Use a small grid of search trajectories around the true velocity. With de-duplication,
        # we should only evaluate 3 trajectory per pixel (vx=19, 21, and 23).
        trj_gen = VelocityGridSearch(21, 19.0, 23.5, 21, 14.0, 16.0)
        config = SearchConfiguration()
        config.set("cpu_only", True)
        config.set("candidate_dup_px", 2)
        config.set("lh_level", 0.0)  # No LH filter.
        config.set("results_per_pixel", 1000)  # No per pixel filtering.
        config.set("near_dup_thresh", 0)  # No post duplicate filtering.
        config.set("num_obs", 1)  # No num_obs_filtering
        config.set("sigmaG_filter", False)  # No sigmaG filtering.

        # Only search a 3 x 3 region of pixels.
        config.set("x_pixel_bounds", [16, 19])
        config.set("y_pixel_bounds", [11, 14])

        # Run the core search algorithm and confirm that we get fewer than 100 results per pixel.
        # Without de-duplication, we would have 21*21=441 trajectories per pixel.
        runner = SearchRunner()
        keep = runner.do_core_search(config, fake_ds.stack_py, trj_gen)
        self.assertGreater(len(keep), 18)  # More than 2 results per pixel
        self.assertLess(len(keep), 90)  # Less than 10 results per pixel

    @unittest.skipIf(not kb_has_gpu(), "Skipping test (no GPU detected)")
    def test_core_search_gpu(self):
        # Create a very small fake data set.
        num_times = 20
        width = 50
        height = 60
        fake_times = [59000.0 + float(i) / num_times for i in range(num_times)]
        fake_ds = FakeDataSet(width, height, fake_times, psf_val=0.01)

        # Create a Trajectory for the object and insert it into the image stack.
        trj = Trajectory(x=17, y=12, vx=21.0, vy=16.0, flux=250.0)
        fake_ds.insert_object(trj)

        # Use a small grid of search trajectories around the true velocity.
        trj_gen = VelocityGridSearch(5, 15.0, 27.0, 5, 10.0, 22.0)
        config = SearchConfiguration()

        # Run the core search algorithm and confirm we find the inserted fake.
        runner = SearchRunner()
        keep = runner.do_core_search(config, fake_ds.stack_py, trj_gen)
        self.assertGreater(len(keep), 0)
        self.assertEqual(keep["x"][0], 17)
        self.assertEqual(keep["y"][0], 12)
        self.assertAlmostEqual(keep["vx"][0], 21.0)
        self.assertAlmostEqual(keep["vy"][0], 16.0)

    def test_core_search_max_results(self):
        # Create a very small fake data set.
        num_times = 10
        width = 20
        height = 15
        fake_times = [59000.0 + float(i) / num_times for i in range(num_times)]
        fake_ds = FakeDataSet(width, height, fake_times, psf_val=0.01)

        # Create a Trajectory for the object and insert it into the image stack.
        trj = Trajectory(x=17, y=12, vx=21.0, vy=16.0, flux=250.0)
        fake_ds.insert_object(trj)

        # Use a small grid of search trajectories around the true velocity.
        trj_gen = VelocityGridSearch(3, 15.0, 27.0, 3, 10.0, 22.0)

        # Do a CPU only search with no filtering.
        config = SearchConfiguration()
        config.set("cpu_only", True)
        config.set("do_clustering", False)
        config.set("lh_level", 0.0)
        config.set("max_results", 50)
        config.set("near_dup_thresh", 1)
        config.set("num_obs", 1)
        config.set("sigmaG_filter", False)

        # Run the core search algorithm with a two different values for max_results
        # and confirm we get the expected number of results (and the best are the same).
        runner = SearchRunner()
        keep1 = runner.run_search(config, fake_ds.stack_py, trj_generator=trj_gen)
        self.assertEqual(len(keep1), 50)

        config.set("max_results", 10)
        keep2 = runner.run_search(config, fake_ds.stack_py, trj_generator=trj_gen)
        self.assertEqual(len(keep2), 10)
        for i in range(10):
            self.assertEqual(keep1["x"][i], keep2["x"][i])
            self.assertEqual(keep1["y"][i], keep2["y"][i])
            self.assertAlmostEqual(keep1["vx"][i], keep2["vx"][i])
            self.assertAlmostEqual(keep1["vy"][i], keep2["vy"][i])
            self.assertAlmostEqual(keep1["likelihood"][i], keep2["likelihood"][i])

        config.set("max_results", -1)
        keep3 = runner.run_search(config, fake_ds.stack_py, trj_generator=trj_gen)
        self.assertGreater(len(keep3), 100)

    def test_search_runner_filtering_masked(self):
        """Test that the SearchRunner correctly filters images based on max_masked_pixels."""
        num_times = 10
        width = 15
        height = 10

        # Mask out everything except one row at times 1, 3, and 4.
        fake_times = create_fake_times(num_times, t0=60676.0)
        fake_ds = FakeDataSet(width, height, fake_times)
        for time_idx in [1, 3, 4]:
            sci = fake_ds.stack_py.sci[time_idx]
            var = fake_ds.stack_py.var[time_idx]
            sci[:, 1:width] = np.nan
            var[:, 1:width] = np.nan

        work = fake_ds.get_work_unit()
        work.org_img_meta["filter"] = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
        work.config.set("max_masked_pixels", 0.5)
        work.config.set("cnn_filter", False)
        work.config.set("cpu_only", True)
        work.config.set("do_clustering", False)
        work.config.set("generator_config", {"name": "SingleVelocitySearch", "vx": 0.0, "vy": 0.0})
        work.config.set("lh_level", 0.0)
        work.config.set("num_obs", 5)
        work.config.set("pred_line_cluster", False)

        with tempfile.TemporaryDirectory() as dir_name:
            res_file = f"{dir_name}/results.ecsv"
            work.config.set("result_filename", res_file)

            runner = SearchRunner()
            results = runner.run_search_from_work_unit(work)
            self.assertGreater(len(results), 0)

            # We should have time steps 1, 3, and 4 filtered out.
            self.assertTrue(
                np.array_equal(
                    results.mjd_mid,
                    [fake_times[i] for i in range(num_times) if i not in [1, 3, 4]],
                )
            )

            # Check that we correctly saved the meta data.
            table = Table.read(res_file)
            self.assertEqual(table.meta["num_img"], 7)
            self.assertEqual(len(table.meta["data_loc"]), 7)
            self.assertEqual(table.meta["filter"], ["a", "c", "f", "g", "h", "i", "j"])

    def test_search_runner_saves_wcs(self):
        """The WorkUnit's global WCS is returned with the results and saved in the result file."""
        wcs = make_fake_wcs(20.0, -5.0, 10, 15, deg_per_pixel=0.001)
        expected = dict(wcs.to_header(relax=True))

        with tempfile.TemporaryDirectory() as dir_name:
            # With results and with none, in both table formats.
            for lh_level, file_name in (
                (0.0, "found.ecsv"),
                (0.0, "found.parquet"),
                (1.0e9, "empty.parquet"),
            ):
                fake_ds = FakeDataSet(15, 10, create_fake_times(10, t0=60676.0))
                fake_ds.set_wcs(wcs)
                work = fake_ds.get_work_unit()
                work.config.set("cnn_filter", False)
                work.config.set("cpu_only", True)
                work.config.set("do_clustering", False)
                work.config.set("compute_ra_dec", False)
                work.config.set("generator_config", {"name": "SingleVelocitySearch", "vx": 0.0, "vy": 0.0})
                work.config.set("lh_level", lh_level)
                work.config.set("num_obs", 5)
                work.config.set("pred_line_cluster", False)
                res_file = f"{dir_name}/{file_name}"
                work.config.set("result_filename", res_file)

                results = SearchRunner().run_search_from_work_unit(work)
                self.assertEqual(len(results) == 0, lh_level > 1.0, file_name)
                self.assertIsNotNone(results.wcs, file_name)

                saved = Results.read_table(res_file)
                self.assertIsNotNone(saved.wcs, file_name)
                self.assertEqual(dict(saved.wcs.to_header(relax=True)), expected, file_name)
                self.assertEqual(tuple(saved.wcs.pixel_shape), tuple(wcs.pixel_shape), file_name)

    def test_run_search_timeout(self):
        # Create a small fake data set.
        num_times = 20
        width = 50
        height = 60
        fake_times = [59000.0 + float(i) / num_times for i in range(num_times)]
        fake_ds = FakeDataSet(width, height, fake_times, psf_val=0.01)

        # Use a small grid of search trajectories around the true velocity.
        trj_gen = VelocityGridSearch(5, 15.0, 27.0, 5, 10.0, 22.0)
        config = SearchConfiguration()
        config.set("cpu_only", True)
        config.set("timeout_hours", 0.001 / 3600.0)  # 0.001 seconds

        # Run the core search algorithm and confirm we find the inserted fake.
        runner = SearchRunner()
        with self.assertRaises(TimeoutError):
            _ = runner.run_search(config, fake_ds.stack_py, trj_gen)


if __name__ == "__main__":
    unittest.main()
