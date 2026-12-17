import unittest
from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from utils.utils_for_tests import get_absolute_data_path
import tempfile
from astropy.coordinates import EarthLocation

from kbmod.core.image_stack_py import ImageStackPy
from kbmod.core.psf import PSF
from kbmod.reprojection import (
    reproject_work_unit,
    _get_first_psf_at_time,
    _validate_original_wcs,
)
from kbmod.search import pixel_value_valid
from kbmod.work_unit import WorkUnit


class test_reprojection(unittest.TestCase):
    def setUp(self):
        self.data_path = get_absolute_data_path("shifted_wcs_diff_dimms_tiled.fits")
        self.test_wunit = WorkUnit.from_fits(self.data_path, show_progress=False)
        self.test_wunit.observatory = EarthLocation.from_geodetic(-70.81489, -30.16606, 2215.0)
        self.common_wcs = self.test_wunit.get_wcs(0)

        # Set the data_loc metadata to make sure it propagates correctly.
        self.num_org_images = len(self.test_wunit.im_stack)
        self.data_locs = [f"test_data_loc_{i}" for i in range(self.num_org_images)]
        self.test_wunit.org_img_meta["data_loc"] = self.data_locs

    def test_shard_layout_and_legacy_reads(self):
        # The small tiled fixture has four inputs, including two at the same time.
        times, groups = self.test_wunit.get_unique_obstimes_and_indices()
        self.assertEqual(list(groups[2]), [2, 3])
        for parallel, lazy in [(False, False), (True, False), (True, True)]:
            with self.subTest(parallel=parallel, lazy=lazy), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = self.test_wunit
                if lazy:
                    source.to_sharded_fits("input", directory)
                    source = WorkUnit.from_sharded_fits("input", directory, lazy=True)
                reproject_work_unit(
                    source,
                    self.common_wcs,
                    parallelize=parallel,
                    max_parallel_processes=2,
                    write_output=True,
                    directory=directory,
                    filename="new",
                    show_progress=False,
                )
                (root / "old").write_bytes((root / "new").read_bytes())
                for i, indices in enumerate(groups):
                    shard = root / f"{i}_new"
                    with fits.open(shard) as hdus:
                        names = [f"SCI_{i}", f"VAR_{i}", f"MSK_{i}", f"PSF_{i}"]
                        self.assertIsInstance(hdus[0], fits.PrimaryHDU)
                        # Older Astropy writes an empty primary before the compressed SCI.
                        first = int(hdus[0].header["NAXIS"] == 0)
                        if first:
                            names.insert(0, "PRIMARY")
                            self.assertIsInstance(hdus[1], fits.CompImageHDU)
                        self.assertEqual([hdu.name for hdu in hdus], names)
                        header = hdus[first].header
                        self.assertEqual(header["NIND"], len(indices))
                        self.assertEqual([header[f"IND_{j}"] for j in range(len(indices))], list(indices))
                        for hdu in hdus[first : first + 3]:
                            self.assertEqual(hdu.header["MJD"], times[i])
                            self.assertTrue(WCS(hdu.header).wcs.compare(self.common_wcs.wcs, tolerance=1e-9))
                        np.testing.assert_array_equal(
                            hdus[first + 3].data, self.test_wunit.im_stack.psfs[indices[0]]
                        )
                        # Reproduce the old trailing SCI without requantizing any pixels.
                        legacy = root / f"{i}_old"
                        data = shard.read_bytes()
                        if first:
                            extension = data[hdus.fileinfo(1)["hdrLoc"] : hdus.fileinfo(2)["hdrLoc"]]
                            legacy.write_bytes(data + extension)
                        else:
                            legacy.write_bytes(data)
                            fits.append(legacy, hdus[0].data, header=header.copy())

                expected = WorkUnit.from_sharded_fits("new", directory)
                for name, lazy_read in [("new", True), ("old", False), ("old", True)]:
                    actual = WorkUnit.from_sharded_fits(name, directory, lazy=lazy_read)
                    if lazy_read:
                        actual.load_images()
                    self.assertEqual(actual._per_image_indices, [list(g) for g in groups])
                    self.assertTrue(actual.reprojected)
                    self.assertTrue(actual.wcs.wcs.compare(expected.wcs.wcs))
                    np.testing.assert_array_equal(actual.get_constituent_meta("data_loc"), self.data_locs)
                    np.testing.assert_array_equal(actual.im_stack.times, times)
                    for i in range(len(times)):
                        a, b = actual.im_stack, expected.im_stack
                        np.testing.assert_array_equal(a.sci[i], b.sci[i])
                        np.testing.assert_array_equal(a.var[i], b.var[i])
                        np.testing.assert_array_equal(a.get_mask(i), b.get_mask(i))
                        np.testing.assert_array_equal(a.psfs[i], b.psfs[i])

    def test_reproject(self):
        # test exception conditions
        self.assertRaises(
            ValueError,
            reproject_work_unit,
            work_unit=self.test_wunit,
            common_wcs=self.common_wcs,
            write_output=True,
            show_progress=False,
        )

        self.test_wunit.lazy = True
        self.assertRaises(
            ValueError,
            reproject_work_unit,
            work_unit=self.test_wunit,
            common_wcs=self.common_wcs,
            show_progress=False,
        )
        self.test_wunit.lazy = False

        test_conditions = [
            (True, False, True),
            (True, False, True),
            (True, True, True),
            (False, False, True),
            (False, False, False),
        ]
        for parallelize, lazy, write_out in test_conditions:
            with self.subTest(parallelize=parallelize, lazy=lazy, write_out=write_out):
                if write_out:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        if lazy:
                            self.test_wunit.to_sharded_fits("test_wunit.fits", tmpdir)
                            wunit = WorkUnit.from_sharded_fits("test_wunit.fits", tmpdir, lazy=True)
                        else:
                            wunit = self.test_wunit
                        reproject_work_unit(
                            wunit,
                            self.common_wcs,
                            "original",
                            parallelize=parallelize,
                            write_output=write_out,
                            directory=tmpdir,
                            filename="repr_wu.fits",
                            show_progress=False,
                        )
                        reprojected_wunit = WorkUnit.from_sharded_fits("repr_wu.fits", tmpdir)
                else:
                    reprojected_wunit = reproject_work_unit(
                        self.test_wunit,
                        self.common_wcs,
                        parallelize=parallelize,
                        show_progress=False,
                    )

                assert reprojected_wunit.wcs != None
                np.testing.assert_allclose(
                    [v.value for v in reprojected_wunit.observatory.to_geocentric()],
                    [v.value for v in self.test_wunit.observatory.to_geocentric()],
                )
                assert reprojected_wunit.im_stack.width == 60
                assert reprojected_wunit.im_stack.height == 50

                test_dists = self.test_wunit.get_constituent_meta("geocentric_distance")
                reproject_dists = reprojected_wunit.get_constituent_meta("geocentric_distance")
                assert test_dists == reproject_dists

                # Make sure the data_loc metadata is propagated correctly.
                loaded_data_locs = reprojected_wunit.get_constituent_meta("data_loc")
                for i in range(self.num_org_images):
                    assert loaded_data_locs[i] == self.data_locs[i]

                # will be 3 as opposed to the four in the original `WorkUnit`,
                # as the last two images have the same obstime and therefore
                # get condensed to one image.
                assert len(reprojected_wunit.im_stack) == 3
                data = [
                    [
                        reprojected_wunit.im_stack.sci[i],
                        reprojected_wunit.im_stack.var[i],
                        reprojected_wunit.im_stack.get_mask(i),
                    ]
                    for i in range(3)
                ]

                for img in data:
                    # test that mask values are binary
                    assert np.all(np.array(img[2] == 1.0) | np.array(img[2] == 0.0))

                test_vals = np.array(
                    [
                        115.519264,
                        94.1921,
                        114.12677,
                        4.0,
                        1.0,
                    ]
                ).astype("float32")

                # Make sure the PSF for the object hasn't been warped in the no-op case.
                # We allow a little error in case the result is compressed as it is written
                # to a file.
                self.assertAlmostEqual(data[0][0][5][53], test_vals[0], delta=0.05)

                # test other object locations
                self.assertAlmostEqual(data[1][0][30][36], test_vals[1], delta=0.05)
                self.assertAlmostEqual(data[2][0][4][18], test_vals[2], delta=0.05)

                # test variance
                assert not pixel_value_valid(data[2][1][25][0])
                self.assertAlmostEqual(data[2][1][25][9], test_vals[3], delta=0.05)

                # test that mask values are projected without interpolation/bleeding
                assert len(data[2][2][36][data[2][2][36] == 1.0]) == 9
                assert len(data[2][2][34][data[2][2][34] == 1.0]) == 9

                assert len(reprojected_wunit._per_image_indices) == 3
                assert reprojected_wunit._per_image_indices[2] == [2, 3]

    def test_except_add_overlapping_images(self):
        """Make sure that the reprojection fails when images at the same time
        have overlapping pixels."""
        new_times = np.copy(self.test_wunit.im_stack.times)
        new_times[1] = new_times[0]
        new_stack = ImageStackPy(
            new_times,
            self.test_wunit.im_stack.sci,
            self.test_wunit.im_stack.var,
            psfs=self.test_wunit.im_stack.psfs,
        )
        self.test_wunit.im_stack = new_stack

        for parallelize in [True, False]:
            with self.subTest(parallelize=parallelize):
                try:
                    reproject_work_unit(
                        self.test_wunit,
                        self.common_wcs,
                        parallelize=parallelize,
                        show_progress=False,
                    )
                except ValueError as e:
                    assert str(e) == "Images with the same obstime are overlapping."

    def test_get_first_psf_at_time(self):
        """Make sure that the expected PSF is returned for a given time."""
        obstimes = np.array(self.test_wunit.get_all_obstimes())
        psf = self.test_wunit.im_stack.psfs[0]

        _psf = _get_first_psf_at_time(self.test_wunit, obstimes[0])
        assert np.allclose(psf, _psf)

    def test_reproject_in_memory_keeps_per_image_psfs(self):
        """Each reprojected image must keep its own PSF.

        Regression test: the in-memory (write_output=False) path used a leftover
        loop variable instead of each result's own obstime, so every image was
        given the last epoch's PSF. Invisible unless the PSFs actually differ.
        """
        wunit = WorkUnit.from_fits(self.data_path, show_progress=False)

        # Give every image a distinguishable PSF so a mix-up is detectable.
        n_img = len(wunit.im_stack)
        widths = [1.0 + 0.5 * i for i in range(n_img)]
        wunit.im_stack.psfs = [PSF.make_gaussian_kernel(w) for w in widths]
        # Images can share an obstime (multi-chip); reprojection collapses those
        # into one image that takes the FIRST PSF at that obstime.
        expected = {}
        for i, t in enumerate(wunit.get_all_obstimes()):
            expected.setdefault(float(t), wunit.im_stack.psfs[i])
        self.assertGreater(len({p.shape for p in wunit.im_stack.psfs}), 1)

        reprojected = reproject_work_unit(
            work_unit=wunit,
            common_wcs=self.common_wcs,
            write_output=False,
            show_progress=False,
        )

        for i, t in enumerate(reprojected.get_all_obstimes()):
            got = reprojected.im_stack.psfs[i]
            want = expected[float(t)]
            self.assertEqual(
                got.shape,
                want.shape,
                f"image {i} (obstime {t}) got a PSF of shape {got.shape}, expected {want.shape}",
            )
            self.assertTrue(np.allclose(got, want), f"image {i} (obstime {t}) has the wrong PSF")

    def test_get_first_psf_at_time_exception(self):
        """Make sure that an exception is raised when the obstime is not found."""
        obstimes = np.array(self.test_wunit.get_all_obstimes())
        time = obstimes[0] - 1
        try:
            _get_first_psf_at_time(self.test_wunit, time)
        except ValueError as e:
            assert str(e) == f"Observation time {time} not found in work unit."

    @staticmethod
    def _distinct_psf_kernels():
        """Three deliberately distinct, normalized 3x3 PSF kernels.

        They differ in peak position and asymmetry, not merely in scale, so that
        selecting the wrong one cannot be masked by a loose numerical tolerance.
        The shipped reprojection fixture stores four *identical* PSFs, which makes
        a wrong-PSF selection undetectable; these replace them.
        """
        k0 = np.array([[0.5, 0.2, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        k1 = np.array([[0.0, 0.2, 0.0], [0.2, 0.2, 0.2], [0.0, 0.2, 0.0]], dtype=np.float32)
        k2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.2], [0.0, 0.2, 0.5]], dtype=np.float32)
        kernels = [k0 / k0.sum(), k1 / k1.sum(), k2 / k2.sum()]

        # Validate that the PSFs are distinct.
        for a in range(len(kernels)):
            for b in range(a + 1, len(kernels)):
                assert not np.allclose(kernels[a], kernels[b])
        return kernels

    def test_reproject_selects_psf_of_matching_time(self):
        """Each reprojected image must carry the PSF of *its own* obstime.

        Regression test for the leaked-loop-variable defect in the parallel
        reprojection path, where the PSF was looked up with the final value of the
        submission loop's `obstime` rather than the time of the result being
        processed. That gave every output image the last obstime's PSF.

        Images that share an obstime are deliberately given the *same* kernel so
        that this test isolates the wrong-time defect from the separate question of
        which of several same-time constituent PSFs should be chosen.
        """
        unique_times, unique_indices = self.test_wunit.get_unique_obstimes_and_indices()
        kernels = self._distinct_psf_kernels()
        self.assertEqual(len(unique_times), len(kernels))

        # Assign one distinct PSF kernel per unique time; images sharing a time share a kernel.
        expected_by_time = {}
        for kernel, time, indices in zip(kernels, unique_times, unique_indices):
            for i in indices:
                self.test_wunit.im_stack.psfs[i] = kernel.copy()
            expected_by_time[float(time)] = kernel

        for parallelize in [False, True]:
            with self.subTest(parallelize=parallelize):
                reprojected = reproject_work_unit(
                    self.test_wunit,
                    self.common_wcs,
                    parallelize=parallelize,
                    show_progress=False,
                )

                self.assertEqual(len(reprojected.im_stack), len(unique_times))
                for i, time in enumerate(reprojected.im_stack.times):
                    expected_kernel = expected_by_time[float(time)]
                    actual_kernel = reprojected.im_stack.psfs[i]
                    np.testing.assert_allclose(
                        actual_kernel,
                        expected_kernel,
                        err_msg=(
                            f"image {i} at obstime {time} carries the wrong PSF "
                            f"(parallelize={parallelize})"
                        ),
                    )

    def test_validate_original_wcs(self):
        """Make sure that the original WCS is validated correctly."""
        wcs = self.test_wunit.get_wcs(0)
        _wcs = _validate_original_wcs(self.test_wunit, [0])
        assert np.all(wcs.pixel_scale_matrix == _wcs[0].pixel_scale_matrix)


if __name__ == "__main__":
    unittest.main()
