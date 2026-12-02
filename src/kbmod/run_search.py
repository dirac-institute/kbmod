import logging
import os
import time

import astropy.units as u
import numpy as np
import psutil
from astropy.coordinates import SkyCoord

import kbmod.search as kb


from .filters.clustering_filters import apply_clustering
from .filters.clustering_grid import apply_trajectory_grid_filter, apply_trajectory_grid_filter_columns
from .filters.sigma_g_filter import SigmaGClipping, apply_clipped_sigma_g
from .filters.sns_filters import peak_offset_filter, predictive_line_cluster
from .filters.stamp_filters import append_all_stamps, append_coadds, filter_stamps_by_cnn
from .search import InvalidPixelReason
from .reprojection_utils import invert_correct_parallax_vectorized
from .results import Results, ResultsStreamWriter, write_results_to_files_destructive
from .trajectory_generator import create_trajectory_generator, generate_all_trajectories
from .trajectory_utils import predict_pixel_locations
from .core.image_stack_py import ImageStackPy
from .work_unit import load_layered_image_from_shard

logger = kb.Logging.getLogger(__name__)


def _get_coadd_types(config):
    """Return the coadd types needed for output and enabled filters."""
    coadds = set(config["coadds"])
    if config["stamp_type"] is not None:
        coadds.add(config["stamp_type"])
    if config["peak_offset_max"] is not None:
        coadds.add("mean")
    if config["cnn_filter"]:
        coadds.add(config["cnn_coadd_type"])
    return coadds


def configure_kb_search_stack(search, config):
    """Configure the kbmod SearchStack object from a search configuration.

    Parameters
    ----------
    search : `kb.StackSearch`
        The SearchStack object.
    config : `SearchConfiguration`
        The configuration parameters
    """
    width = search.get_image_width()
    height = search.get_image_height()

    # Set the filtering parameters.
    search.set_min_obs(int(config["num_obs"]))
    search.set_min_lh(config["lh_level"])

    # Set the search bounds.
    if config["x_pixel_bounds"] and len(config["x_pixel_bounds"]) == 2:
        search.set_start_bounds_x(config["x_pixel_bounds"][0], config["x_pixel_bounds"][1])
    elif config["x_pixel_buffer"] and config["x_pixel_buffer"] > 0:
        search.set_start_bounds_x(-config["x_pixel_buffer"], width + config["x_pixel_buffer"])

    if config["y_pixel_bounds"] and len(config["y_pixel_bounds"]) == 2:
        search.set_start_bounds_y(config["y_pixel_bounds"][0], config["y_pixel_bounds"][1])
    elif config["y_pixel_buffer"] and config["y_pixel_buffer"] > 0:
        search.set_start_bounds_y(-config["y_pixel_buffer"], height + config["y_pixel_buffer"])

    # Set the results per pixel.
    search.set_results_per_pixel(config["results_per_pixel"])

    # If we are using gpu_filtering, enable it and set the parameters.
    if config["sigmaG_filter"] and config["gpu_filter"]:
        logger.debug("Using in-line GPU sigmaG filtering methods")
        coeff = SigmaGClipping.find_sigma_g_coeff(
            config["sigmaG_lims"][0],
            config["sigmaG_lims"][1],
        )
        search.enable_gpu_sigmag_filter(
            np.array(config["sigmaG_lims"]) / 100.0,
            coeff,
            config["lh_level"],
        )
    else:
        search.disable_gpu_sigmag_filter()

    # Clear the cached results.
    search.clear_results()


def check_gpu_memory(config, stack, trj_generator=None):
    """Check whether we can run this search on the GPU.

    Parameters
    ----------
    config : `SearchConfiguration`
        The configuration parameters
    stack : `ImageStackPy`
        The stack of image data.
    trj_generator : `TrajectoryGenerator`, optional
        The object to generate the candidate trajectories for each pixel.

    Returns
    -------
    valid : `bool`
        Returns True if the search will fit on GPU and False otherwise.
    """
    bytes_free = kb.get_gpu_free_memory()
    logger.debug(f"Checking GPU memory needs (Free memory = {bytes_free} bytes):")

    # Compute the size of the PSI/PHI images using the encoded size (-1 means 4 bytes).
    gpu_float_size = config["encode_num_bytes"] if config["encode_num_bytes"] > 0 else 4
    img_stack_size = stack.get_total_pixels() * gpu_float_size
    logger.debug(
        f"  PSI/PHI encoding at {gpu_float_size} bytes per pixel.\n"
        f"  PSI = {img_stack_size} bytes\n  PHI = {img_stack_size} bytes"
    )

    # Compute the size of the candidates
    num_candidates = 0 if trj_generator is None else len(trj_generator)
    candidate_memory = kb.TrajectoryList.estimate_memory(num_candidates)
    logger.debug(f"  Candidates ({num_candidates}) = {candidate_memory} bytes.")

    # Compute the size of the results.  We use the bounds from the search dimensions
    # (not the raw image dimensions).
    search_width = stack.width
    if config["x_pixel_bounds"] and len(config["x_pixel_bounds"]) == 2:
        search_width = config["x_pixel_bounds"][1] - config["x_pixel_bounds"][0]
    elif config["x_pixel_buffer"] and config["x_pixel_buffer"] > 0:
        search_width += 2 * config["x_pixel_buffer"]

    search_height = stack.height
    if config["y_pixel_bounds"] and len(config["y_pixel_bounds"]) == 2:
        search_height = config["y_pixel_bounds"][1] - config["y_pixel_bounds"][0]
    elif config["y_pixel_buffer"] and config["y_pixel_buffer"] > 0:
        search_height += 2 * config["y_pixel_buffer"]

    num_results = search_width * search_height * config["results_per_pixel"]
    result_memory = kb.TrajectoryList.estimate_memory(num_results)
    logger.debug(f"  Results ({num_results}) = {result_memory} bytes.")

    return bytes_free > (2 * img_stack_size + result_memory + candidate_memory)


class SearchRunner:
    """A class to run the KBMOD grid search.

    Attributes
    ----------
    config : `SearchConfiguration`
        The configuration parameters.
    debug : `bool`
        If True, enable debug logging (and additional computation).
    phase_times : `dict`
        A dictionary mapping the search phase to the timing information,
        a list of [starting time, ending time] in seconds.
    phase_memory : `dict`
        A dictionary mapping the search phase the memory information,
        a list of [starting memory, ending memory] in bytes.
    timeout : `float` or `None`
        The time at which the search should timeout, in seconds since the epoch.
        This is a soft timeout that will not interrupt during a processing stage.
        None means no timeout is set.
    """

    def __init__(self, config=None):
        self.phase_times = {}
        self.phase_memory = {}
        self.timeout = None
        self.debug = False
        self.apply_config(config)

    def apply_config(self, config):
        """Apply the configuration parameters to the search runner.

        This function is designed to be called at multiple points
        allow it to be used regardless of which level of the search
        is being run.

        Parameters
        ----------
        config : `SearchConfiguration`
            The configuration parameters
        """
        if config is None:
            return  # Nothing to apply

        if not config.validate():
            raise ValueError("Invalid configuration")
        self.config = config

        if config["debug"]:
            logging.basicConfig(level=logging.DEBUG)
            self.debug = True

        if self.timeout is None and config["timeout_hours"] is not None:
            logger.debug(f"Setting search timeout to {config['timeout_hours']} hours.")
            self.timeout = time.time() + config["timeout_hours"] * 3600.0
            logger.debug(f"Search will timeout at {time.ctime(self.timeout)}.")

    def _check_timeout(self):
        """Check if the search has exceeded the timeout.  This is a soft timeout
        that will only quit between phases, so that each phase can correctly
        free its resources (for C++ GPU functions).
        """
        if self.timeout is not None and time.time() > self.timeout:
            self.display_phase_stats()  # Display which phases have been run so far.
            raise TimeoutError("Search has exceeded the maximum allowed time.")

    def _start_phase(self, phase_name):
        """Start recording stats for the current phase.

        Parameters
        ----------
        phase_name : `str`
            The current phase.
        """
        self._check_timeout()
        logger.debug(f"Starting {phase_name}.")

        # Record the start time.
        self.phase_times[phase_name] = [time.time(), None]

        # Record the starting memory.
        memory_info = psutil.Process().memory_info()
        self.phase_memory[phase_name] = [memory_info.rss, None]

    def _end_phase(self, phase_name):
        """Finish recording stats for the current phase.

        Parameters
        ----------
        phase_name : `str`
            The current phase.
        """
        self._check_timeout()

        if phase_name not in self.phase_times:
            raise KeyError(f"Phase {phase_name} has not been started.")

        # Record the end time.
        self.phase_times[phase_name][1] = time.time()
        delta_t = self.phase_times[phase_name][1] - self.phase_times[phase_name][0]
        logger.debug(f"Finished {phase_name} in {delta_t} seconds.")

        # Record the starting memory.
        memory_info = psutil.Process().memory_info()
        self.phase_memory[phase_name][1] = memory_info.rss

    def display_phase_stats(self):
        """Output the statistics for each phase."""
        for phase in self.phase_times:
            print(f"{phase}:")

            if self.phase_times[phase][1] is not None:
                delta_t = self.phase_times[phase][1] - self.phase_times[phase][0]
                print(f"    Time (sec) = {delta_t}")
            else:
                print(f"    Time (sec) = Unfinished")

            print(f"    Memory Start (mb) = {self.phase_memory[phase][0] / (1024.0 * 1024.0)}")
            if self.phase_memory[phase][1] is not None:
                print(f"    Memory End (mb) = {self.phase_memory[phase][1] / (1024.0 * 1024.0)}")
            else:
                print(f"    Memory End (mb) = Unfinished")

    def load_and_filter_results(self, search, config, batch_size=100_000, result_writer=None):
        """This function loads results that are output by the grid search.
        It can then generate psi + phi curves and perform sigma-G filtering
        (depending on the parameter settings).

        Parameters
        ----------
        search : `kbmod.search`
            The search function object.
        config : `SearchConfiguration`
            The configuration parameters
        batch_size : `int`
            The number of results to load at once. This is used to limit the
            memory usage when loading results.
            Default is 100000.
        result_writer : `ResultsStreamWriter`, optional
            If provided, each batch is written out as it is produced and the
            returned `Results` is empty.

        Returns
        -------
        keep : `Results`
            A Results object containing values from trajectories.
        """
        self._start_phase("load_and_filter_results")
        num_times = search.get_num_images()

        # Set up the clipped sigmaG filter.
        if config["sigmaG_lims"] is not None:
            bnds = config["sigmaG_lims"]
        else:
            bnds = [25, 75]
        clipper = SigmaGClipping(bnds[0], bnds[1], 2, config["clip_negative"])

        keep = Results(track_filtered=config["track_filtered"])

        near_dup = config["near_dup_thresh"] is not None and config["near_dup_thresh"] > 0
        if near_dup and config["chunked_near_dup"]:
            # Filter near duplicates on a view of the raw result buffer, so that a Python
            # object is created only for each trajectory that survives.
            num_results = search.get_number_total_results()
            logger.info(f"Retrieving Results (total={num_results})")
            if num_results < 1:
                logger.info(f"No results found.")
                return keep
            columns = search.get_results_view()
            logger.info(f"Max Likelihood = {columns['lh'][0]}")
            logger.info(f"Min. Likelihood = {columns['lh'][-1]}")

            self._start_phase("near duplicate removal")
            bin_width = config["near_dup_thresh"]
            max_dt = np.max(search.zeroed_times) - np.min(search.zeroed_times)
            logger.info(f"Prefiltering Near Duplicates in blocks (bin_width={bin_width}, max_dt={max_dt})")
            keep_indices = apply_trajectory_grid_filter_columns(
                columns["x"], columns["y"], columns["vx"], columns["vy"], columns["lh"], bin_width, max_dt
            )
            del columns
            result_trjs = search.get_results_at(keep_indices)
            del keep_indices
            logger.info(f"After prefiltering {len(result_trjs)} remaining.")
            self._end_phase("near duplicate removal")
            near_dup = False  # Done.
        else:
            # Retrieve a reference to all the results and compile the results table.
            result_trjs = search.get_all_results()
            logger.info(f"Retrieving Results (total={len(result_trjs)})")
            if len(result_trjs) < 1:
                logger.info(f"No results found.")
                return keep
            logger.info(f"Max Likelihood = {result_trjs[0].lh}")
            logger.info(f"Min. Likelihood = {result_trjs[-1].lh}")

        # Perform near duplicate filtering.
        if near_dup:
            self._start_phase("near duplicate removal")
            bin_width = config["near_dup_thresh"]
            max_dt = np.max(search.zeroed_times) - np.min(search.zeroed_times)
            logger.info(f"Prefiltering Near Duplicates (bin_width={bin_width}, max_dt={max_dt})")
            result_trjs, _ = apply_trajectory_grid_filter(result_trjs, bin_width, max_dt)
            logger.info(f"After prefiltering {len(result_trjs)} remaining.")
            self._end_phase("near duplicate removal")

        # Transform the results into a Result table in batches while doing sigma-G filtering.
        batch_start = 0
        while batch_start < len(result_trjs):
            self._check_timeout()
            batch_end = min(batch_start + batch_size, len(result_trjs))
            batch = result_trjs[batch_start:batch_end]
            batch_results = Results.from_trajectories(batch, track_filtered=config["track_filtered"])

            # Always extract a "valid reason" to mark which points on each trajectory are
            # off the chip or masked.
            invalidity_reasons = search.get_pixel_invalidity_reason(batch)
            batch_results.update_obs_valid(
                invalidity_reasons == InvalidPixelReason.VALID,
                reason=invalidity_reasons,
                drop_empty_rows=False,
            )

            # Generate psi and phi curves for the batch if requested.
            if config["generate_psi_phi"]:
                psi_phi_batch = search.get_all_psi_phi_curves(batch)
                batch_results.add_psi_phi_data(psi_phi_batch[:, :num_times], psi_phi_batch[:, num_times:])

            # Do the sigma-G filtering and subsequent stats filtering.
            if config["sigmaG_filter"]:
                if not config["generate_psi_phi"]:
                    raise ValueError("Unable to do sigma-G filtering without psi and phi curves.")
                apply_clipped_sigma_g(clipper, batch_results)

                # Re-test the obs_count and likelihood after sigma-G has removed points.
                row_mask = batch_results["obs_count"] >= config["num_obs"]
                if config["lh_level"] > 0.0:
                    row_mask = row_mask & (batch_results["likelihood"] >= config["lh_level"])
                batch_results.filter_rows(row_mask, "sigma-g")
                logger.debug(f"After sigma-G filtering, batch size = {len(batch_results)}")

            # Append the unfiltered results to the final table.
            logger.debug(f"Added {len(batch_results)} results from batch [{batch_start}, {batch_end}).")
            if result_writer is not None:
                result_writer.write(batch_results)
                del batch_results
            else:
                keep.extend(batch_results)
            batch_start += batch_size

        # Save the timing information.
        self._end_phase("load_and_filter_results")

        # Return the extracted and unfiltered results.
        return keep

    def do_core_search(self, config, stack, trj_generator, search=None, result_writer=None):
        """Performs search on the GPU.

        Parameters
        ----------
        config : `SearchConfiguration`
            The configuration parameters
        stack : `ImageStackPy`
            The stack of image data.
        trj_generator : `TrajectoryGenerator`
            The object to generate the candidate trajectories for each pixel.
        search : `kb.StackSearch`, optional
            An already built search object (the streaming psi/phi build). If None,
            the search is built from ``stack``.
        result_writer : `ResultsStreamWriter`, optional
            If provided, result batches are written out as they are produced.

        Returns
        -------
        keep : `Results`
            The results. Empty if ``result_writer`` is provided.
        """
        self._start_phase("do_core_search")

        use_gpu = not config["cpu_only"]
        if search is None:
            if use_gpu and not check_gpu_memory(config, stack, trj_generator):
                raise ValueError("Insufficient GPU memory to conduct the search.")

            # Create the search object which will hold intermediate data and results.
            search = kb.StackSearch(
                stack.sci,
                stack.var,
                stack.psfs,
                stack.zeroed_times,
                config["encode_num_bytes"],
            )
        configure_kb_search_stack(search, config)

        # Generate the candidates and remove any duplicates (if needed).
        self._start_phase("grid search")
        candidates = generate_all_trajectories(
            trj_generator,
            candidate_dup_px=config["candidate_dup_px"],
            max_dt=np.max(search.zeroed_times) - np.min(search.zeroed_times),
        )

        # Do the actual search.
        try:
            search.search_all(candidates, use_gpu)
        except:
            # Delete the search object to force the memory cleanup.
            logger.error("Error during grid search. Cleaning up memory.")
            del search
            raise
        self._end_phase("grid search")

        # Load the results.
        if result_writer is not None:
            keep = self.load_and_filter_results(search, config, result_writer=result_writer)
        else:
            keep = self.load_and_filter_results(search, config)

        # Delete the search object to force the memory cleanup.
        # Of the psi/phi images on CPU and GPU.
        del search

        self._end_phase("do_core_search")
        return keep

    def run_search(
        self,
        config,
        stack,
        trj_generator=None,
        workunit=None,
        extra_meta=None,
    ):
        """This function serves as the highest-level python interface for starting
        a KBMOD search given an ImageStack and SearchConfiguration.

        Parameters
        ----------
        config : `SearchConfiguration`
            The configuration parameters
        stack : `ImageStackPy`
            The stack of image data.
        trj_generator : `TrajectoryGenerator`, optional
            The object to generate the candidate trajectories for each pixel.
            If None uses the default EclipticCenteredSearch
        workunit : `WorkUnit`, optional
            An optional WorkUnit with additional meta-data, including the per-image WCS.
        extra_meta : `dict`, optional
            Any additional metadata to save as part of the results file.

        Returns
        -------
        keep : `Results`
            The results.
        """
        self.apply_config(config)
        if self.debug:
            # Output basic binary information. Since this requires extra computing, we
            # only do this in debug mode.
            logger.debug(f"GPU Code Enabled: {kb.HAS_CUDA}")
            logger.debug(f"OpenMP Enabled: {kb.HAS_OMP}")
            logger.debug(kb.stat_gpu_memory_mb())
            logger.debug("Config:")
            logger.debug(str(config))

        # Filter invalid images if needed. We do this at the WorkUnit level if one is provided
        # so that the metadata is correctly handled. Otherwise we just filter the image stack.
        streaming_search = None
        if config["streaming_psi_phi"]:
            # Build the psi/phi array one image at a time. The images are read, filtered
            # and convolved here, so no full image stack is ever held.
            streaming_search, input_times, masked_fractions, keep_mask = self._build_streaming_search(
                config, workunit
            )
            stack = None
        else:
            masked_fractions = stack.get_masked_fractions()
            keep_mask = np.ones(stack.num_times, dtype=bool)
            if config["max_masked_pixels"] < 1.0:
                keep_mask = masked_fractions <= config["max_masked_pixels"]
            input_times = np.asarray(stack.times)
        image_selection = {
            "version": 1,
            "stage": "max_masked_pixels",
            "threshold": float(config["max_masked_pixels"]),
            "input_mjd_utc_mid": np.asarray(input_times).tolist(),
            "masked_fractions": masked_fractions.tolist(),
            "kept_indices": np.flatnonzero(keep_mask).tolist(),
        }
        if config["max_masked_pixels"] < 1.0:
            logger.debug(f"Filtering images from the stack. Keeping: {keep_mask}")
            if workunit is not None:
                workunit.filter_images(keep_mask)
                if streaming_search is None:
                    stack = workunit.im_stack
            else:
                stack.filter_images(keep_mask)

        # The times and dimensions of the images that will be searched.
        if streaming_search is not None:
            stack_times = np.asarray(input_times)[keep_mask]
            num_img = int(streaming_search.num_images)
            width, height = int(streaming_search.width), int(streaming_search.height)
        else:
            stack_times = np.asarray(stack.times)
            num_img = stack.num_times
            width, height = stack.width, stack.height
        logger.debug(f"Number of images to use in search: {num_img}")

        # Determine how many images have at least 10% valid pixels.  Make sure
        # num_obs is no larger than 80% of the valid images.
        img_count = np.count_nonzero(masked_fractions[keep_mask] < 0.9)
        if img_count == 0:
            raise ValueError("No valid images in input.")
        if config["num_obs"] == -1 or config["num_obs"] >= img_count:
            logger.info(f"Automatically setting num_obs = {img_count} (from {config['num_obs']}).")
            config.set("num_obs", int(img_count))

        self._start_phase("KBMOD")

        if not kb.HAS_CUDA:
            logger.warning("Code was compiled without GPU using CPU only.")
            config.set("cpu_only", True)

        # Perform the actual search.
        if trj_generator is None:
            trj_generator = create_trajectory_generator(config, work_unit=None)
        result_writer = None
        if config["streaming_results"]:
            # The table meta data depends only on the inputs, so it can be fixed before the search.
            result_writer = ResultsStreamWriter(
                config["result_filename"],
                extra_meta=self._result_meta(extra_meta, workunit, num_img, width, height, image_selection),
                wcs=None if workunit is None else workunit.wcs,
                mjd_utc_mid=stack_times,
                table_meta={"image_selection": image_selection},
                drop_columns=config["drop_columns"],
            )
        try:
            keep = self.do_core_search(
                config, stack, trj_generator, search=streaming_search, result_writer=result_writer
            )
        except:
            if result_writer is not None:
                result_writer.abort()
            raise
        finally:
            streaming_search = None  # Drop this reference so the psi/phi array can be freed.

        if config["do_clustering"] and len(keep) > 1:
            self._start_phase("clustering")
            cluster_params = {
                "cluster_type": config["cluster_type"],
                "cluster_eps": config["cluster_eps"],
                "cluster_v_scale": config["cluster_v_scale"],
                "times": stack_times,
            }
            apply_clustering(keep, cluster_params)
            self._end_phase("clustering")

        # Filter by max_results, keeping only the results with the highest likelihoods.
        # This should be the last step of the filtering phase, but before we add auxiliary
        # information like stamps.
        if config["max_results"] > -1 and config["max_results"] < len(keep):
            self._start_phase("max_results")
            logger.info(f"Filtering {len(keep)}results to max_results={config['max_results']}")
            keep.sort("likelihood", descending=True)
            keep.filter_rows(np.arange(config["max_results"]), "max_results")
            self._end_phase("max_results")

        # Generate any coadds needed for output or filtering.
        self._start_phase("stamp generation")
        stamp_radius = config["stamp_radius"]
        stamp_type = config["stamp_type"]
        coadds = _get_coadd_types(config)

        if coadds:
            self._start_phase("appending co-adds")
            append_coadds(keep, stack, coadds, stamp_radius, nightly=config["nightly_coadds"])
            self._end_phase("appending co-adds")

        # Keep the legacy "stamp" column only when explicitly configured.
        if stamp_type is not None:
            keep.table["stamp"] = keep.table[f"coadd_{stamp_type}"]

        # peak_offset_filter is used only if max offset is declared
        if config["peak_offset_max"] is not None:
            self._start_phase("peak_offset_filtering")
            peak_offset_filter(keep, peak_offset_max=config["peak_offset_max"])
            self._end_phase("peak_offset_filtering")

        # if predictive_line_cluster is enabled, it expects 3 parameters.
        # default values are [4.0, 2, 60]
        if config["pred_line_cluster"]:
            self._start_phase("predictive_line_clustering")
            if len(config["pred_line_params"]) != 3:
                raise ValueError("Exactly three predictive line cluster parameters must be set")
            dist_lim, min_samp, proc_distance = config["pred_line_params"]
            predictive_line_cluster(keep, stack_times, dist_lim, min_samp, proc_distance)
            self._end_phase("predictive_line_clustering")

        # if CNN is enabled, add the classification and probabilities to the results.
        if config["cnn_filter"]:
            if config["cnn_model"] is None:
                raise ValueError("cnn_model must be set to use cnn_filter.")
            self._start_phase("cnn filtering")
            filter_stamps_by_cnn(
                keep,
                config["cnn_model"],
                coadd_type=config["cnn_coadd_type"],
                stamp_radius=config["cnn_stamp_radius"],
                coadd_radius=config["stamp_radius"],
            )
            self._end_phase("cnn filtering")

        # Extract all the stamps for all time steps and append them onto the result rows.
        if config["save_all_stamps"]:
            append_all_stamps(keep, stack, stamp_radius)
        self._end_phase("stamp generation")

        # Append additional information derived from the WorkUnit if one is provided,
        # including a global WCS and per-time (RA, dec) predictions for each image.
        if workunit is not None:
            keep.table.wcs = workunit.wcs
            if config["compute_ra_dec"]:
                self._start_phase("append_positions_to_results")
                append_positions_to_results(workunit, keep)
                self._end_phase("append_positions_to_results")

        # Create and save any additional meta data that should be saved with the results,
        # including special fields to retrieve from the WorkUnit (if provided).
        self._start_phase("write results")
        meta_to_save = self._result_meta(extra_meta, workunit, num_img, width, height, image_selection)
        keep.table.meta["image_selection"] = image_selection
        keep.set_mjd_utc_mid(np.array(stack_times))

        if result_writer is not None:
            # The rows are already on disk. Finish the file (writing an empty table if
            # nothing was kept) and report the count on the otherwise empty table.
            result_writer.close(empty_results=keep)
            keep.table.meta["streamed_rows"] = result_writer.num_rows

        if config["result_filename"] is not None:
            if result_writer is None:
                write_results_to_files_destructive(
                    config["result_filename"],
                    keep,
                    extra_meta=meta_to_save,
                    separate_col_files=config["separate_col_files"],
                    drop_columns=config["drop_columns"],
                    overwrite=True,
                )

            if config["save_config"]:
                # create provenance directory write out the config file
                result_dir = os.path.dirname(config["result_filename"])
                base_file = os.path.basename(config["result_filename"])
                for ext in keep._supported_formats:
                    if base_file.endswith(ext):
                        base_file = base_file[: -len(ext)]
                        break
                provenance_dir = os.path.join(result_dir, base_file + "_provenance")
                os.makedirs(provenance_dir, exist_ok=True)
                config.to_file(os.path.join(provenance_dir, base_file + "_config.yaml"))
        self._end_phase("write results")

        # Display the stats for each of the search phases.
        self._end_phase("KBMOD")
        if config["debug"]:
            self.display_phase_stats()

        return keep

    @staticmethod
    def _result_meta(extra_meta, workunit, num_img, width, height, image_selection):
        """Build the meta data saved with a results table."""
        meta_to_save = extra_meta.copy() if extra_meta is not None else {}
        if workunit is not None:
            wu_meta = workunit.get_constituent_meta(["visit", "filter", "data_loc", "dataId", "color_scale"])
            meta_to_save.update(wu_meta)
        meta_to_save["num_img"] = num_img
        meta_to_save["dims"] = width, height
        # Record even when no output file is requested, including empty results.
        # Override caller metadata so it cannot replace the measured selection.
        meta_to_save["image_selection"] = image_selection
        return meta_to_save

    def _build_streaming_search(self, config, workunit):
        """Build a `kb.StackSearch` one image at a time from a lazily loaded WorkUnit.

        Each shard is read, masked and checked against ``max_masked_pixels`` exactly
        as the in-memory path does, and its psi/phi images are written straight into
        the search's array. Only one image is held at a time.

        Parameters
        ----------
        config : `SearchConfiguration`
            The configuration parameters
        workunit : `WorkUnit`
            A lazily loaded, sharded WorkUnit.

        Returns
        -------
        search : `kb.StackSearch`
            The search object, ready to configure and run.
        input_times : `numpy.ndarray`
            The time of every input image (before filtering).
        masked_fractions : `numpy.ndarray`
            The masked fraction of every input image.
        keep_mask : `numpy.ndarray`
            Which input images were kept.
        """
        if workunit is None or not workunit.lazy or not workunit.file_paths:
            raise ValueError("streaming_psi_phi requires a lazily loaded, sharded WorkUnit.")
        problems = config.streaming_conflicts()
        if problems:
            raise ValueError(" ".join(problems))
        self._start_phase("streaming psi/phi build")

        height, width = workunit.get_lazy_image_shape()
        num_input = len(workunit.file_paths)
        threshold = config["max_masked_pixels"]
        search = kb.StackSearch(num_input, height, width)
        input_times = np.zeros(num_input, dtype=float)
        masked_fractions = np.zeros(num_input, dtype=float)
        keep_mask = np.ones(num_input, dtype=bool)
        for idx, file_path in enumerate(workunit.file_paths):
            self._check_timeout()
            layer = ImageStackPy()
            layer.append_layered_image(load_layered_image_from_shard(file_path))
            input_times[idx] = layer.times[0]
            masked_fractions[idx] = layer.get_masked_fractions()[0]
            if threshold < 1.0:
                keep_mask[idx] = masked_fractions[idx] <= threshold
            if keep_mask[idx]:
                search.append_layer(layer.sci[0], layer.var[0], layer.psfs[0])
            del layer

        if not np.any(keep_mask):
            raise ValueError("No valid images in input.")
        kept_times = input_times[keep_mask]
        search.finalize_layers(kept_times - kept_times[0])
        logger.info(f"Built psi/phi for {search.num_images} of {num_input} images by streaming.")
        self._end_phase("streaming psi/phi build")
        return search, input_times, masked_fractions, keep_mask

    def run_search_from_work_unit(self, work):
        """Run a KBMOD search from a WorkUnit object.

        Parameters
        ----------
        work : `WorkUnit`
            The input data and configuration.

        Returns
        -------
        keep : `Results`
            The results.
        """
        if work.config["streaming_psi_phi"]:
            if not work.lazy:
                raise ValueError("streaming_psi_phi requires a lazily loaded, sharded WorkUnit.")
            # No pixels are loaded, so give the empty stack the image shape that the
            # trajectory generator needs to locate the image center.
            work.im_stack.height, work.im_stack.width = work.get_lazy_image_shape()
        trj_generator = create_trajectory_generator(work.config, work_unit=work)
        if work.config["color_scale"] is not None:
            work.im_stack.apply_color_scaling(work.config["color_scale"])

        return self.run_search(
            work.config,
            work.im_stack,
            trj_generator=trj_generator,
            workunit=work,
        )


def append_positions_to_results(workunit, results):
    """Appends predicted RA, Dec positions to the results table.

    Parameters
    ----------
    workunit : `WorkUnit`
        The WorkUnit with all the WCS information.
    results : `Results`
        The current table of results including the per-pixel trajectories.
        This is modified in-place.
    """
    num_results = len(results)
    if num_results == 0:
        return  # Nothing to do

    num_times = workunit.im_stack.num_times
    times = workunit.im_stack.zeroed_times

    # Predict pixel locations (same as original)
    xp = predict_pixel_locations(times, results["x"], results["vx"], as_int=False, centered=False)
    yp = predict_pixel_locations(times, results["y"], results["vy"], as_int=False, centered=False)
    results.table["pred_x"] = xp
    results.table["pred_y"] = yp

    all_ra = np.zeros((num_results, num_times))
    all_dec = np.zeros((num_results, num_times))

    if workunit.wcs is not None:
        logger.info("Found common WCS. Adding global_ra and global_dec columns (vectorized).")

        # Compute the global (RA, dec) for all results and all times in one call
        skypos = workunit.wcs.pixel_to_world(xp, yp)
        results.table["global_ra"] = skypos.ra.degree
        results.table["global_dec"] = skypos.dec.degree

        # Now compute img_ra, img_dec by iterating over time (not per-result)
        # This allows us to batch all results for a given time step
        if workunit.reprojected and workunit.reprojection_frame != "ebd":
            logger.warning("No EBD reprojection found. Skipping img_ra and img_dec columns.")
        else:
            # For EBD reprojection, use the vectorized invert function
            obstimes = workunit.get_all_obstimes()

            for time_idx in range(num_times):
                # Get all results' sky positions at this time
                time_skypos = SkyCoord(
                    ra=skypos.ra[:, time_idx],
                    dec=skypos.dec[:, time_idx],
                    distance=workunit.barycentric_distance * u.AU,
                )
                # Invert parallax for all results at this time step
                original_icrs = invert_correct_parallax_vectorized(
                    time_skypos,
                    obstimes=obstimes[time_idx],
                    point_on_earth=workunit.observatory,
                )
                all_ra[:, time_idx] = original_icrs.ra.degree
                all_dec[:, time_idx] = original_icrs.dec.degree
    else:
        logger.info("No common WCS found. Skipping global_ra and global_dec columns (vectorized).")
        # No global WCS: iterate over time, batch over results
        for time_idx in range(num_times):
            wcs = workunit.get_wcs(time_idx)
            if wcs is not None:
                skypos = wcs.pixel_to_world(xp[:, time_idx], yp[:, time_idx])
                all_ra[:, time_idx] = skypos.ra.degree
                all_dec[:, time_idx] = skypos.dec.degree

    results.table["img_ra"] = all_ra
    results.table["img_dec"] = all_dec
