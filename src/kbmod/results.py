"""Results is a column-based data structure for tracking results with additional global data
and helper functions for filtering and maintaining consistency between different attributes in each row.
"""

import copy
import csv
import logging
import numpy as np
import os
import re
import uuid

from astropy.io import fits
from astropy.io.misc.yaml import load as astropy_yaml_load
from astropy.table import Column, Table, vstack
from astropy.time import Time
from pathlib import Path
import pyarrow.parquet as pq

from kbmod.search import (
    extract_all_trajectory_flux,
    extract_all_trajectory_lh,
    extract_all_trajectory_obs_count,
    extract_all_trajectory_vx,
    extract_all_trajectory_vy,
    extract_all_trajectory_x,
    extract_all_trajectory_y,
    InvalidPixelReason,
    Trajectory,
)
from kbmod.wcs_utils import deserialize_wcs, serialize_wcs

logger = logging.getLogger(__name__)


class Results:
    """This class stores a collection of related data from all of the kbmod results.

    At a minimum it contains columns for the trajectory information:
    (x, y, vx, vy, likelihood, flux, obs_count)
    but additional columns can be added as needed.

    Attributes
    ----------
    table : `astropy.table.Table`
        The stored results data.
    wcs : `astropy.wcs.WCS`
        A global WCS for all the results. This is optional and primarily used when saving
        the results to a file so as to preserve the WCS for future analysis.
    mjd_mid : `np.ndarray`
        An array of the times (mid-MJD) for each observation in UTC. This is optional
        and primarily used when saving the results to a file so as to preserve the times
        for future analysis.
    track_filtered : `bool`
        Whether to track (save) the filtered trajectories. This will use
        more memory and is recommended only for analysis.
    filtered : `dict`
        A dictionary mapping a string of filtered name to a table
        of the results removed by that filter.
    filtered_stats : `dict`
        A dictionary mapping a string of filtered name to a count of how
        many results were removed by that filter.
        This is maintained even if ``track_filtered`` is ``False``.
    """

    # The required columns list gives a list of tuples containing
    # (column name, dype, default value) for each required column.
    required_cols = [
        ("x", int, 0),
        ("y", int, 0),
        ("vx", float, 0.0),
        ("vy", float, 0.0),
        ("likelihood", float, 0.0),
        ("flux", float, 0.0),
        ("obs_count", int, 0),
    ]
    _required_col_names = set([rq_col[0] for rq_col in required_cols])

    # We only support a few output formats since we need to save metadata.
    _supported_formats = [".ecsv", ".parq", ".parquet", ".hdf5"]

    def __init__(self, data=None, track_filtered=False, wcs=None):
        """Create a ResultTable class.

        Parameters
        ----------
        data : `dict`, `astropy.table.Table`
            The data for the results table.
        track_filtered : `bool`
            Whether to track (save) the filtered trajectories. This will use
            more memory and is recommended only for analysis.
        wcs : `astropy.wcs.WCS`, optional
            A global WCS for the results.
        """
        self.wcs = wcs
        self.mjd_mid = None

        # Set up information to track which row is filtered at which round.
        self.track_filtered = track_filtered
        self.filtered = {}
        self.filtered_stats = {}

        if data is None:
            # Set up the basic table meta data.
            self.table = Table(
                names=[col[0] for col in self.required_cols],
                dtype=[col[1] for col in self.required_cols],
            )
        elif isinstance(data, dict):
            self.table = Table(data)
        elif isinstance(data, Table):
            self.table = data
        else:
            raise TypeError(f"Incompatible data type {type(data)}")

        # Check if there is a uuid column and, if not, generate one. We set it as
        # a Column object so we can set the dtype even in the case of empty results.
        if "uuid" not in self.table.colnames:
            col = Column(
                data=[uuid.uuid4().hex for i in range(len(self.table))],
                name="uuid",
                dtype="str",
            )
            self.table.add_column(col)

        # Check that we have the correct columns.
        for col in self.required_cols:
            if col[0] not in self.table.colnames:
                raise KeyError(f"Column {col[0]} missing from input data.")

    def __len__(self):
        return len(self.table)

    def __str__(self):
        return str(self.table)

    def __repr__(self):
        return repr(self.table).replace("Table", "Results")

    def _repr_html_(self):
        return self.table._repr_html_().replace("Table", "Results")

    def __getitem__(self, key):
        return self.table[key]

    @property
    def mjd_utc_mid(self):
        return self.mjd_mid

    @property
    def mjd_tai_mid(self):
        return Time(self.mjd_mid, format="mjd", scale="utc").tai.mjd

    def set_mjd_utc_mid(self, times):
        """Set the midpoint times in UTC MJD."""
        self.mjd_mid = times

    @property
    def colnames(self):
        return self.table.colnames

    def get_num_times(self):
        """Get the number of observations times in the data as computed
        from the lightcurves or the marked valid observations. Returns 0 if
        there is no time series information.

        Returns
        -------
        result : `int`
            The number of time steps. Returns 0 if there is no such information.
        """
        if self.mjd_mid is not None:
            return len(self.mjd_mid)
        if "psi_curve" in self.table.colnames:
            return self.table["psi_curve"].shape[1]
        if "phi_curve" in self.table.colnames:
            return self.table["phi_curve"].shape[1]
        if "obs_valid" in self.table.colnames:
            return self.table["obs_valid"].shape[1]
        return 0

    def copy(self):
        """Return a deep copy of the current Results object."""
        return copy.deepcopy(self)

    @classmethod
    def from_trajectories(cls, trajectories, track_filtered=False):
        """Extract data from a list of Trajectory objects.

        Parameters
        ----------
        trajectories : `list[Trajectory]`
            A list of trajectories to include in these results.
        track_filtered : `bool`
            Indicates whether to track future filtered points.
        """
        # Create a table object from the Trajectories.
        input_table = Table()
        input_table["x"] = extract_all_trajectory_x(trajectories)
        input_table["y"] = extract_all_trajectory_y(trajectories)
        input_table["vx"] = extract_all_trajectory_vx(trajectories)
        input_table["vy"] = extract_all_trajectory_vy(trajectories)
        input_table["likelihood"] = extract_all_trajectory_lh(trajectories)
        input_table["flux"] = extract_all_trajectory_flux(trajectories)
        input_table["obs_count"] = extract_all_trajectory_obs_count(trajectories)

        # Check for any missing columns and fill in the default value.
        for col in cls.required_cols:
            if col[0] not in input_table.colnames:
                input_table[col[0]] = [col[2]] * len(trajectories)

        # Create the table and add the unfiltered (and filtered) results.
        results = Results(input_table, track_filtered=track_filtered)
        return results

    @classmethod
    def read_table(cls, filename, track_filtered=False, load_aux_files=False):
        """Read the Results from a table file. The file format is automatically
        determined from the file name's suffix which must be one of ".ecsv",
        ".parquet", ".parq", or ".hdf5".

        Parameters
        ----------
        filename : `str`
            The name of the file to load.
        track_filtered : `bool`
            Indicates whether the object should track future filtered points.
        load_aux_files : `bool`
            If True the code will check the file path for any auxiliary files
            that share the same base name as the main file and load them.
            Default: False

        Raises
        ------
        Raises a FileNotFoundError if the file is not found.
        Raises a KeyError if any of the columns are missing.
        """
        logger.info(f"Reading results from {filename}")

        filepath = Path(filename)
        if not filepath.is_file():
            raise FileNotFoundError(f"File {filename} not found.")
        if filepath.suffix not in cls._supported_formats:
            raise ValueError(
                f"Unsupported file type '{filepath.suffix}' " f"use one of {cls._supported_formats}."
            )
        data = Table.read(filename)

        # Parse metadata (WCS, times, image column shapes)
        wcs, mjd_mid, image_column_shapes = cls._parse_table_metadata(data.meta)

        # Create the results object.
        results = Results(data, track_filtered=track_filtered, wcs=wcs)

        # Attach the mjd_mid if found (already np.array from _parse_table_metadata)
        if mjd_mid is not None:
            results.set_mjd_utc_mid(mjd_mid)

        if load_aux_files:
            # Check for any auxiliary files that share the same base name,
            # but have _colname in the stem.
            aux_files = filepath.parent.glob(f"{filepath.stem}_*")
            for aux_file in aux_files:
                colname = aux_file.stem.replace(f"{filepath.stem}_", "")
                logger.info(f"Loading column {colname} results from {aux_file}")
                results.load_column(aux_file, colname=colname)

        # Reshape image columns if we have stored shape metadata
        # (parquet flattens multi-dimensional arrays to 1D)
        # This must happen after loading aux files since they may contain image columns.
        results._reshape_image_columns(image_column_shapes)

        return results

    @classmethod
    def read_table_chunks(cls, filename, chunk_size=10000):
        """Read the Results from a table file in chunks.

        This is a generator that yields `Results` objects for each chunk of data.
        It is designed to handle very large result files that cannot fit into memory.

        It also does not load any auxiliary files for this result file.

        Filenme must be one of  ".parquet", ".parq", since chunked reading is
        currently only supported for parquet files.

        Parameters
        ----------
        filename : `str`
            The name of the file to load. Must be a parquet file.
        chunk_size : `int`
            Number of rows to include in each chunk. Default is 10000.

        Yields
        ------
        results : `Results`
            A Results object containing a chunk of the data.
        """
        logger.info(f"Reading results from {filename} in chunks of {chunk_size}")
        filepath = Path(filename)

        if not filepath.is_file():
            raise FileNotFoundError(f"File {filename} not found.")
        if ".parquet" not in filepath.suffix and ".parq" not in filepath.suffix:
            raise ValueError("Chunked reading currently only supported for parquet files.")

        # Open the parquet file
        pf = pq.ParquetFile(filename)

        # Extract metadata from the parquet file without reading all data
        meta_dict = cls._extract_parquet_metadata(pf)

        # Parse metadata (WCS, times, image column shapes)
        wcs, mjd_mid, image_column_shapes = cls._parse_table_metadata(meta_dict)

        # Iterate over batches
        for batch in pf.iter_batches(batch_size=chunk_size):
            # Convert pyarrow batch to Astropy Table
            # Converting to pandas first is often more robust for astropy conversion
            batch_table = Table.from_pandas(batch.to_pandas())
            batch_table.meta = copy.deepcopy(meta_dict)

            # Create a mini-Results object
            # Note: We don't use track_filtered for chunks usually as it's for streaming analysis
            results = Results(batch_table, track_filtered=False, wcs=wcs)

            # Attach the global mjd_mid if found
            if mjd_mid is not None:
                results.set_mjd_utc_mid(mjd_mid)

            # Reshape image columns if we have stored shape metadata
            # (parquet flattens multi-dimensional arrays to 1D)
            results._reshape_image_columns(image_column_shapes)

            yield results

    @staticmethod
    def _extract_parquet_metadata(pf):
        """Extract Astropy table metadata from a parquet file without reading all data.

        Astropy stores table metadata in a YAML-encoded format within the parquet
        schema's key-value metadata under the key 'table_meta_yaml'.

        Parameters
        ----------
        pf : `pyarrow.parquet.ParquetFile`
            An open parquet file object.

        Returns
        -------
        meta_dict : `dict`
            A dictionary containing the extracted metadata. Returns an empty dict
            if no metadata is found or parsing fails.
        """
        arrow_metadata = pf.schema_arrow.metadata
        if not arrow_metadata or b"table_meta_yaml" not in arrow_metadata:
            return {}

        try:
            yaml_bytes = arrow_metadata[b"table_meta_yaml"]
            yaml_str = yaml_bytes.decode("utf-8")
            meta_obj = astropy_yaml_load(yaml_str)

            # Extract the 'meta' field from the YAML structure
            # Astropy serializes table.meta as a list of tuples (OrderedDict format)
            meta_dict = {}
            if isinstance(meta_obj, dict) and "meta" in meta_obj:
                raw_meta = meta_obj["meta"]
                # Convert list of tuples to dict
                if isinstance(raw_meta, list):
                    for item in raw_meta:
                        if isinstance(item, (tuple, list)) and len(item) == 2:
                            key, value = item
                            meta_dict[key] = value
                        elif isinstance(item, dict):
                            meta_dict.update(item)
                elif isinstance(raw_meta, dict):
                    meta_dict = raw_meta

            return meta_dict
        except Exception as e:
            logger.warning(f"Failed to parse astropy metadata from parquet: {e}")
            return {}

    @staticmethod
    def _parse_table_metadata(meta_dict):
        """Parse common metadata fields from a table's metadata dictionary.

        Extracts WCS, observation times, and image column shape information
        from the metadata. This is used by both `read_table` and `read_table_chunks`.

        Parameters
        ----------
        meta_dict : `dict`
            A dictionary containing table metadata (e.g., from `table.meta` or
            extracted from parquet metadata).

        Returns
        -------
        wcs : `astropy.wcs.WCS` or `None`
            The deserialized WCS object, or None if not present.
        mjd_mid : `np.ndarray` or `None`
            The observation midpoint times in MJD UTC as a numpy array,
            or None if not present.
        image_column_shapes : `dict` or `None`
            A dictionary mapping column names to their original shapes,
            or None if not present.
        """
        if not meta_dict:
            return None, None, None

        # Extract WCS
        wcs = None
        if "wcs" in meta_dict:
            wcs = deserialize_wcs(meta_dict["wcs"])

        # Extract observation times (check mjd_utc_mid first for compatibility)
        # Normalize to np.array for consistent type across read_table and read_table_chunks
        mjd_mid = None
        if "mjd_utc_mid" in meta_dict:
            mjd_mid = np.array(meta_dict["mjd_utc_mid"])
        elif "mjd_mid" in meta_dict:
            mjd_mid = np.array(meta_dict["mjd_mid"])

        # Extract image column shapes
        image_column_shapes = meta_dict.get("image_column_shapes")

        logger.debug(
            f"Parsed metadata: wcs={wcs is not None}, "
            f"mjd_mid len={len(mjd_mid) if mjd_mid is not None else 0}, "
            f"image_columns={list(image_column_shapes.keys()) if image_column_shapes else []}"
        )

        return wcs, mjd_mid, image_column_shapes

    def _reshape_image_columns(self, image_column_shapes):
        """Reshape image columns back to their original dimensions.

        Parquet serialization (via Astropy) flattens multi-dimensional arrays to 1D.
        This method uses stored shape metadata to restore the original dimensions.

        Parameters
        ----------
        image_column_shapes : `dict` or `None`
            A dictionary mapping column names to their original shapes.
            If None or empty, no reshaping is performed.
        """
        if not image_column_shapes or len(self) == 0:
            return

        for colname, shape in image_column_shapes.items():
            if colname in self.colnames:
                shape = tuple(shape) if isinstance(shape, list) else shape
                logger.debug(f"Reshaping column '{colname}' to {shape}")
                try:
                    new_shape = tuple([len(self)] + list(shape))
                    self.table[colname] = np.reshape(self.table[colname], new_shape)
                except ValueError as e:
                    logger.warning(
                        f"Could not reshape column '{colname}' to {shape}: {e}. "
                        "Shape may have changed or data is incompatible."
                    )

    def remove_column(self, colname):
        """Remove a column from the results table.

        Parameters
        ----------
        colname : `str`
            The name of column to drop.

        Raises
        ------
        Raises a ``KeyError`` if the column does not exist or
        is a required column.
        """
        if colname not in self.table.colnames:
            raise KeyError(f"Column {colname} not found.")
        if colname in self._required_col_names:
            raise KeyError(f"Unable to drop required column {colname}.")
        self.table.remove_column(colname)

    def extend(self, results2):
        """Append the results in a second `Results` object to the current one.

        Parameters
        ----------
        results2 : `Results`
            The data structure containing additional results to add.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.

        Raises
        ------
        Raises a ValueError if the columns of the results do not match.
        """
        # Confirm that, if the current table is non-empty, both tables have matching columns.
        if len(self) > 0 and set(self.colnames) != set(results2.colnames):
            raise ValueError("Column mismatch when merging results")

        self.table = vstack([self.table, results2.table])

        # Combine the statistics (even if track_filtered is False).
        for key in results2.filtered_stats.keys():
            if key in self.filtered_stats:
                self.filtered_stats[key] += results2.filtered_stats[key]
            else:
                self.filtered_stats[key] = results2.filtered_stats[key]

        # When merging the filtered results extend lists with the
        # same key and create new lists for new keys.
        for key in results2.filtered.keys():
            if key in self.filtered:
                self.filtered[key] = vstack([self.filtered[key], results2.filtered[key]])
            else:
                self.filtered[key] = results2.filtered[key]

        return self

    def make_trajectory_list(self):
        """Create a list of ``Trajectory`` objects.

        Returns
        -------
        trajectories : `list[Trajectory]`
            The ``Trajectory`` objects.
        """
        trajectories = [
            Trajectory(
                x=row["x"],
                y=row["y"],
                vx=row["vx"],
                vy=row["vy"],
                flux=row["flux"],
                lh=row["likelihood"],
                obs_count=row["obs_count"],
            )
            for row in self.table
        ]
        return trajectories

    def sort(self, colname, descending=True):
        """Sort the results by a given column.

        Parameters
        ----------
        colname : `str`
            The name of the column to sort by.
        reversdescendinge : `bool`
            Whether to sort in descending order. By default this is true,
            so that the highest likelihoods and num obs are the the top.
            Default: True.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.

        Raises
        ------
        Raises a KeyError if the column is not in the data.
        """
        if colname not in self.table.colnames:
            raise KeyError(f"Column {colname} not found.")
        self.table.sort(colname, reverse=descending)
        return self

    def compute_likelihood_curves(self, filter_obs=True, mask_value=0.0):
        """Create a matrix of likelihood curves where each row has a likelihood
        curve for a single trajectory.

        Parameters
        ----------
        filter_obs : `bool`
            Filter any indices marked as invalid in the 'obs_valid' column.
            Substitutes the value of ``mask_value`` in their place.
        mask_value : `float`
            A floating point value to substitute into the masked entries.
            Commonly used values are 0.0 and np.NAN, which allows filtering
            for some numpy operations.

        Returns
        -------
        lh_matrix : `numpy.ndarray`
            The likleihood curves for each trajectory.

        Raises
        ------
        Raises an IndexError if the necessary columns are missing.
        """
        if "psi_curve" not in self.table.colnames:
            raise IndexError("Missing column 'phi_curve'. Use add_psi_phi_data()")
        if "phi_curve" not in self.table.colnames:
            raise IndexError("Missing column 'phi_curve'. Use add_psi_phi_data()")

        psi = self.table["psi_curve"]
        phi = self.table["phi_curve"]

        # Create a mask of valid data.
        valid = (phi != 0) & np.isfinite(psi) & np.isfinite(phi)
        if filter_obs and "obs_valid" in self.table.colnames:
            valid = valid & self.table["obs_valid"]

        lh_matrix = np.full(psi.shape, mask_value, dtype=np.float32)
        lh_matrix[valid] = psi[valid] / np.sqrt(phi[valid])
        return lh_matrix

    def _update_likelihood(self):
        """Update the likelihood related trajectory information from the
        psi and phi information. Requires the existence of the columns
        'psi_curve' and 'phi_curve' which can be set with add_psi_phi_data().
        Uses the (optional) 'valid_indices' if it exists.

        This should be called any time that the psi_curve, phi_curve, or
        obs_valid columns are modified.

        Raises
        ------
        Raises an IndexError if the necessary columns are missing.
        """
        num_rows = len(self.table)
        if num_rows == 0:
            return  # Nothing to do for an empty table

        if "psi_curve" not in self.table.colnames:
            raise IndexError("Missing column 'phi_curve'. Use add_psi_phi_data()")
        if "phi_curve" not in self.table.colnames:
            raise IndexError("Missing column 'phi_curve'. Use add_psi_phi_data()")

        num_times = len(self.table["phi_curve"][0])
        if "obs_valid" in self.table.colnames:
            phi_sum = (self.table["phi_curve"] * self.table["obs_valid"]).sum(axis=1)
            psi_sum = (self.table["psi_curve"] * self.table["obs_valid"]).sum(axis=1)
            num_obs = self.table["obs_valid"].sum(axis=1)
        else:
            phi_sum = self.table["phi_curve"].sum(axis=1)
            psi_sum = self.table["psi_curve"].sum(axis=1)
            num_obs = np.full(num_rows, num_times)

        non_zero = phi_sum != 0
        self.table["likelihood"] = np.zeros((num_rows))
        self.table["likelihood"][non_zero] = psi_sum[non_zero] / np.sqrt(phi_sum[non_zero])
        self.table["flux"] = np.zeros((num_rows))
        self.table["flux"][non_zero] = psi_sum[non_zero] / phi_sum[non_zero]
        self.table["obs_count"] = num_obs

    def add_psi_phi_data(self, psi_array, phi_array, obs_valid=None):
        """Append columns for the psi and phi data and use this to update the
        relevant trajectory information.

        Parameters
        ----------
        psi_array : `numpy.ndarray`
            An array of psi_curves with one for each row.
        phi_array : `numpy.ndarray`
            An array of psi_curves with one for each row.
        obs_valid : `numpy.ndarray`, optional
            An optional array of obs_valid arrays with one for each row.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.

        Raises
        ------
        Raises a ValueError if the input arrays are not the same size as the table
        or a given pair of rows in the arrays are not the same length.
        """
        if len(psi_array) != len(self.table):
            raise ValueError(
                f"Wrong number of psi curves provided. Expected {len(self.table)} rows."
                f" Found {len(psi_array)} rows."
            )
        if len(phi_array) != len(self.table):
            raise ValueError(
                f"Wrong number of phi curves provided. Expected {len(self.table)} rows."
                f" Found {len(phi_array)} rows."
            )
        self.table["psi_curve"] = np.asanyarray(psi_array, dtype=np.float32)
        self.table["phi_curve"] = np.asanyarray(phi_array, dtype=np.float32)

        if obs_valid is not None:
            self.update_obs_valid(
                obs_valid,
                reason=InvalidPixelReason.INVALID_UNKNOWN,
                drop_empty_rows=False,
            )

        # Update the track likelihoods given this new information.
        self._update_likelihood()

        return self

    def update_obs_valid(self, obs_valid, *, reason=-1, drop_empty_rows=True):
        """Updates (or appends) the 'obs_valid' column. This method can only
        be used to mark observations as invalid. Users cannot switch an observation
        back to valid.

        Parameters
        ----------
        obs_valid : `numpy.ndarray`
            An array with one row per results and one column per timestamp
            with Booleans indicating whether the corresponding observation
            is valid. If some observations have already been marked as invalid
            this will take the logical AND with the existing 'obs_valid' array.
        reason : `int`, `InvalidPixelReason`, or `numpy.ndarray`, optional
            The reason new values are marked as invalid. If a value is already
            marked as invalid, this reason will not overwrite the existing one.
        drop_empty_rows : `bool`
            Filter the rows without any valid observations.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.

        Raises
        ------
        Raises a ValueError if the input array is not the same size as the table
        or a given pair of rows in the arrays are not the same length.
        """
        # Normalize both Python enums and object arrays returned by Pybind11 to integers.
        if isinstance(reason, InvalidPixelReason):
            reason = int(reason.value)

        # Check the size of the input array against the table.
        if len(obs_valid) != len(self.table):
            raise ValueError(
                f"Wrong number of obs_valid arrays provided. Expected {len(self.table)} rows"
                f" Found {len(obs_valid)} rows"
            )

        # Flip the marking of newly invalid observations.
        if "obs_valid" in self.colnames:
            prev_obs_valid = np.array(self.table["obs_valid"], copy=True)
            self.table["obs_valid"] &= obs_valid
        else:
            prev_obs_valid = np.full_like(obs_valid, True, dtype=bool)
            self.table["obs_valid"] = obs_valid

        # If a reason is given, update the 'obs_invalid_reason' column for any entries that
        # have changed. But preserve existing reasons for entries that are already invalid.
        if "obs_invalid_reason" not in self.colnames:
            self.table["obs_invalid_reason"] = np.where(
                prev_obs_valid,
                int(InvalidPixelReason.VALID.value),
                int(InvalidPixelReason.INVALID_UNKNOWN.value),
            )

        if np.isscalar(reason):
            reason = np.full_like(obs_valid, int(reason), dtype=int)
        else:
            reason = np.asarray(reason)
            if reason.shape != obs_valid.shape:
                raise ValueError(
                    f"Wrong shape for reason array. Expected {obs_valid.shape}, got {reason.shape}"
                )
            if reason.dtype.kind == "O":
                reason = np.asarray(
                    [
                        int(value.value) if isinstance(value, InvalidPixelReason) else int(value)
                        for value in reason.flat
                    ],
                    dtype=int,
                ).reshape(reason.shape)
            else:
                reason = reason.astype(int, copy=False)

        new_reason = np.where(
            prev_obs_valid & ~obs_valid,
            reason,
            self.table["obs_invalid_reason"],
        )
        self.table["obs_invalid_reason"] = new_reason

        # Update the count of valid observations and filter any rows without valid observations.
        self.table["obs_count"] = self.table["obs_valid"].sum(axis=1)
        row_has_obs = self.table["obs_count"] > 0
        if drop_empty_rows and not np.all(row_has_obs):
            self.filter_rows(row_has_obs, "no valid observations")

        # Update the track likelihoods given this new information.
        if "psi_curve" in self.colnames and "phi_curve" in self.colnames:
            self._update_likelihood()
        return self

    def is_empty_value(self, colname):
        """Create a Boolean vector indicating whether the entry in each row
        is an 'empty' value (None or anything of length 0). Used to mark or
        filter missing values.

        Parameters
        ----------
        colname : str
            The name of the column to check.

        Returns
        -------
        result : `numpy.ndarray`
            An array of Boolean values indicating whether the result is
            one of the empty values.
        """
        if colname not in self.table.colnames:
            raise KeyError(f"Querying unknown column {colname}")

        # Skip numeric types (integers, floats, etc.)
        result = np.full(len(self.table), False)
        if np.issubdtype(self.table[colname].dtype, np.number):
            return result

        # Go through each entry and check whether it is None or something of length=0.
        for idx, val in enumerate(self.table[colname]):
            if val is None:
                result[idx] = True
            elif hasattr(val, "__len__") and len(val) == 0:
                result[idx] = True
        return result

    def filter_rows(self, rows, label=""):
        """Filter the rows in the `Results` to only include those indices
        that are provided in a list of row indices (integers) or marked
        ``True`` in a mask.

        Parameters
        ----------
        rows : `numpy.ndarray`
            Either a Boolean array of the same length as the table
            or list of integer row indices to keep.
        label : `str`
            The label of the filtering stage to use.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.
        """
        logger.info(f"Applying filter={label} to results of size {len(self.table)}.")
        if len(self.table) == 0 or len(rows) == 0:  # Nothing to filter
            self.filtered_stats[label] = self.filtered_stats.get(label, 0)
            return

        # Check if we are dealing with a mask of a list of indices.
        rows = np.asarray(rows)
        if rows.dtype == bool:
            if len(rows) != len(self.table):
                raise ValueError(
                    f"Mask length mismatch. Expected {len(self.table)} rows, but found {len(rows)}."
                )
            mask = rows
        else:
            mask = np.full((len(self.table),), False)
            mask[rows] = True

        # Track the data we have filtered.
        filtered_table = self.table[~mask]
        self.filtered_stats[label] = self.filtered_stats.get(label, 0) + len(filtered_table)
        logger.debug(f"Filter={label} removed {len(filtered_table)} entries.")

        if self.track_filtered:
            if label in self.filtered:
                self.filtered[label] = vstack([self.filtered[label], filtered_table])
            else:
                self.filtered[label] = filtered_table

        # Do the actual filtering.
        self.table = self.table[mask]

        # Return a reference to the current object to allow chaining.
        return self

    def get_filtered(self, label=None):
        """Get the results filtered at a given stage or all stages.

        Parameters
        ----------
        label : `str`
            The filtering stage to use. If no label is provided,
            return all filtered rows.

        Returns
        -------
        results : `astropy.table.Table` or ``None``
            A table with the filtered rows or ``None`` if there are no entries.
        """
        if not self.track_filtered:
            raise ValueError("ResultTable filter tracking not enabled.")

        result = None
        if label is not None:
            # Check if anything was filtered at this stage.
            if label in self.filtered:
                result = self.filtered[label]
        else:
            result = vstack([x for x in self.filtered.values()])

        return result

    def revert_filter(self, label=None, add_column=None):
        """Revert the filtering by re-adding filtered ResultRows.

        Notes
        -----
        Filtered rows are appended to the end of the list. Does not return
        the results to the original ordering.

        Parameters
        ----------
        label : `str`
            The filtering stage to use. If no label is provided,
            revert all filtered rows.
        add_column : `str`
            If not ``None``, add a tracking column with the given name
            that includes the original filtering reason.

        Returns
        -------
        self : `Results`
            Returns a reference to itself to allow chaining.

        Raises
        ------
        ValueError if filtering is not enabled.
        KeyError if label is unknown.
        """
        if not self.track_filtered:
            raise ValueError("ResultTable filter tracking not enabled.")

        # Make a list of labels to revert
        if label is not None:
            if label not in self.filtered:
                raise KeyError(f"Unknown filtered label {label}")
            to_revert = [label]
        else:
            to_revert = list(self.filtered.keys())

        # If we don't have the tracking column yet, add it.
        if add_column is not None and add_column not in self.table.colnames:
            self.table[add_column] = np.full(len(self.table), "", dtype=str)

        # Make a list of tables to merge.
        table_list = [self.table]
        for key in to_revert:
            logger.info(f"Reverting filter={key} with {self.filtered_stats[key]} entries.")

            filtered_table = self.filtered[key]
            if add_column is not None and len(filtered_table) > 0:
                filtered_table[add_column] = [key] * len(filtered_table)
            table_list.append(filtered_table)
            del self.filtered[key]
            del self.filtered_stats[key]
        self.table = vstack(table_list)

        return self

    def _detect_image_columns(self, image_columns=None, max_rows=10):
        """Detect image-like columns and their shapes.

        This method always auto-detects columns with 2D+ numpy arrays by scanning
        up to `max_rows` rows to find a representative non-empty entry for each
        column. Additionally, any columns explicitly listed in `image_columns`
        will be included even if they don't meet the 2D+ criteria (e.g., if they
        are already flattened from a parquet round-trip).

        Parameters
        ----------
        image_columns : `list` of `str`, optional
            Explicit list of column names that should be treated as image-like,
            in addition to any auto-detected columns. Useful for columns that
            may already be flattened from parquet serialization.
        max_rows : `int`
            Maximum number of rows to check for auto-detection.

        Returns
        -------
        image_col_shapes : `dict`
            Dictionary mapping column name to tuple of (original_shape).
        """
        image_col_shapes = {}

        if len(self.table) == 0:
            return image_col_shapes

        # Convert explicit image_columns to a set for fast lookup
        explicit_image_cols = set(image_columns) if image_columns is not None else set()

        max_rows = min(max_rows, len(self.table)) if max_rows is not None else len(self.table)

        # Always check all columns for auto-detection
        for colname in self.table.colnames:
            # Skip required trajectory columns
            if colname in self._required_col_names or colname == "uuid":
                continue

            is_explicit = colname in explicit_image_cols

            # Scan rows until we find a representative non-empty entry
            for idx in range(max_rows):
                entry = self.table[colname][idx]
                if not isinstance(entry, np.ndarray):
                    # Not a numpy array, skip this column
                    break

                # Check if this entry is "empty" (size 0) - if so, try next row
                if entry.size == 0:
                    continue

                # Found a representative entry
                if entry.ndim >= 2:
                    # This is an image-like column (auto-detected)
                    # Convert numpy int types to Python ints for pyarrow serialization
                    image_col_shapes[colname] = tuple(int(s) for s in entry.shape)
                    logger.debug(f"Detected image column '{colname}' with shape {entry.shape}")
                elif is_explicit:
                    # User explicitly specified this as image column
                    # Store shape even if 1D (may be already flattened from parquet)
                    # Convert numpy int types to Python ints for pyarrow serialization
                    image_col_shapes[colname] = tuple(int(s) for s in entry.shape)
                    logger.debug(f"User-specified image column '{colname}' with shape {entry.shape}")
                break  # Found representative entry, move to next column

        return image_col_shapes

    def write_table(
        self,
        filename,
        overwrite=True,
        extra_meta=None,
    ):
        """Write the unfiltered results to a single file.  The file format is automatically
        determined from the file name's suffix which must be one of ".ecsv", ".parquet",
        ".parq", or ".hdf5".  We recommend ".parquet".

        Parameters
        ----------
        filename : `str`
            The name of the result file.  Must have a suffix matching one of ".ecsv",
            ".parquet", ".parq", or ".hdf5".
        overwrite : `bool`
            Overwrite the file if it already exists. [default: True]
        extra_meta : `dict`, optional
            Any additional meta data to save with the table.
        """
        logger.info(f"Saving results to {filename}")

        # Check that we are using a valid file format.
        filepath = Path(filename)
        if filepath.suffix not in self._supported_formats:
            raise ValueError(
                f"Unsupported file type '{filepath.suffix}' " f"use one of {self._supported_formats}."
            )

        # Include optional arguments for hdf5 to avoid a warning.
        if filepath.suffix == ".hdf5":
            kwargs = {
                "path": "__astropy_table__",
                "serialize_meta": True,
            }
        else:
            kwargs = {}

        # Add global meta data that we can retrieve.
        if self.wcs is not None:
            logger.debug("Saving WCS to Results table meta data.")
            self.table.meta["wcs"] = serialize_wcs(self.wcs)
        if self.mjd_mid is not None:
            # Save different format time stamps.
            self.table.meta["mjd_mid"] = self.mjd_mid
            self.table.meta["mjd_utc_mid"] = self.mjd_mid
            self.table.meta["mjd_tai_mid"] = self.mjd_tai_mid

        # Detect and store image column metadata for parquet round-trip
        image_col_shapes = self._detect_image_columns()
        if image_col_shapes:
            self.table.meta["image_column_shapes"] = {
                col: list(shape) for col, shape in image_col_shapes.items()
            }
            logger.debug(f"Storing image column metadata: {list(image_col_shapes.keys())}")

        if extra_meta is not None:
            for key, val in extra_meta.items():
                logger.debug(f"Saving {key} to Results table meta data.")
                self.table.meta[key] = val

        # Write out the table.
        self.table.write(filename, overwrite=overwrite, **kwargs)

    def write_column(self, column, filename, overwrite=True, is_image=False):
        """Save a single column's data as its own data file. The file
        type is inferred from the filename suffix. Supported formats include
        numpy (.npy), ecsv (.ecsv), parquet (.parq or .parquet), or
        fits (.fits).

        Parameters
        ----------
        column : `astropy.table.column.Column` or `str`
           The column of data to save. If a string is provided, it should be the name of the column
            in the table.
        filename : `str` or `Path`
            The file name for the ouput file. Must have a suffix matching one of ".npy",
            ".ecsv", ".parquet", ".parq", or ".fits".
        overwrite : `bool`
            Overwrite the file if it already exists.
            Default: True
        is_image : `bool`
            Explicitly specify whether this column contains image-like data.
            Default: False

        Raises
        ------
        Raises a KeyError if the column is not in the data.
        """
        # Load the column if given a string.
        if isinstance(column, str):
            if column not in self.table.colnames:
                raise KeyError(f"Column {column} missing from data.")  # pragma: no cover
            column = self.table[column]
        if len(column) != len(self.table):
            raise ValueError(f"Column {column.name} length does not match table length.")  # pragma: no cover
        logger.info(f"Writing {column.name} column data to {filename}")

        # Check whether there is a file name collision.
        filename = Path(filename)
        if filename.exists() and not overwrite:
            raise FileExistsError(f"File {filename} arleady exists.")

        # Write the column differently depending on the file type.
        if filename.suffix == ".npy":
            # Extract and save the column.
            data = np.asarray(column.data)
            np.save(filename, data, allow_pickle=False)
        elif filename.suffix in [".ecsv", ".parq", ".parquet"]:
            # Create a table with just this column.
            single_table = Table({column.name: column.data})

            # Parquet might fail on some output types, so we
            # try to convert it into a string in that case.
            try:
                single_table.write(filename, overwrite=overwrite)
            except Exception as e:
                logger.debug(f"Failed to write {column.name}. Retrying as a string: {e}")
                data = [str(x) for x in column.data]
                single_table = Table({column.name: data})
                single_table.write(filename, overwrite=overwrite)
        elif filename.suffix == ".fits":
            # Create a HDU List and primary header with basic meta data.
            hdul = fits.HDUList()
            pri = fits.PrimaryHDU()
            pri.header["NUMRES"] = len(self.table)
            pri.header["ISIMG"] = is_image
            pri.header["COLNAME"] = column.name
            hdul.append(pri)

            if is_image:
                # Create a separate HDU for each entry.
                for idx in range(len(self.table)):
                    img_hdu = fits.CompImageHDU(
                        column[idx],
                        compression_type="RICE_1",
                        quantize_level=-0.01,
                    )

                    # If we have the UUID in the main table, save that to the meta data.
                    if "uuid" in self.table.colnames:
                        img_hdu.header["uuid"] = self.table["uuid"][idx]

                    img_hdu.name = f"IMG_{idx}"
                    hdul.append(img_hdu)
            else:
                # Create one bin table for the data.
                single_table = Table({column.name: column.data})
                data_hdu = fits.BinTableHDU(single_table)
                data_hdu.name = "DATA"
                hdul.append(data_hdu)

            hdul.writeto(filename, overwrite=overwrite)
        else:
            raise ValueError(f"Unsupported suffix {filename.suffix}")

    def load_column(self, filename, colname=None):
        """Read in a file containing a single column as its own data file.
        The file type is inferred from the filename suffix. Supported formats
        include numpy (.npy), ecsv (.ecsv), parquet (.parq or .parquet), or
        fits (.fits).

        Parameters
        ----------
        filename : `str` or `Path`
            The file name for the ouput file. Must have a suffix matching one of ".npy",
            ".ecsv", ".parquet", ".parq", or ".fits".
        colname : `str`
           The name of the column to save. If None this is automatically
           inferred from the data.

        Raises
        ------
        Raises a FileNotFoundError if the file does not exist.
        Raises a ValueError if column is of the wrong length.
        """
        logger.info(f"Loading column data from {filename} as {colname}")
        filename = Path(filename)
        if not filename.is_file():
            raise FileNotFoundError(f"{filename} not found for load.")

        if filename.suffix == ".npy":
            data = np.load(filename, allow_pickle=False)
        elif filename.suffix in [".ecsv", ".parq", ".parquet"]:
            # Create a table with just this column.
            single_table = Table.read(filename)

            if len(single_table.colnames) != 1:
                raise ValueError(f"Expected one column. Found: {single_table.colnames}")
            single_col = single_table.colnames[0]
            if colname is None:
                colname = single_col

            data = single_table[single_col].data
        elif filename.suffix == ".fits":
            with fits.open(filename) as hdul:
                num_rows = hdul[0].header["NUMRES"]
                is_img = hdul[0].header["ISIMG"]
                if colname is None:
                    colname = hdul[0].header["COLNAME"]

                if is_img:
                    # Extract each image from its own layer.
                    data = []
                    for idx in range(num_rows):
                        img_layer = hdul[f"IMG_{idx}"]
                        data.append(img_layer.data.astype(np.single))
                else:
                    # Extract the column from the data layer.
                    single_table = Table(hdul["DATA"].data)
                    data = single_table[hdul[0].header["COLNAME"]].data

        if len(data) != len(self.table):
            raise ValueError(
                f"Error loading {filename}: expected {len(self.table)} entries, but found {len(data)}."
            )

        self.table[colname] = data

    def write_filtered_stats(self, filename):
        """Write out the filtering statistics to a human readable CSV file.

        Parameters
        ----------
        filename : `str`
            The name of the file to write.
        """
        logger.info(f"Saving results filter statistics to {filename}.")
        with open(filename, "w") as f:
            writer = csv.writer(f)
            writer.writerow(["unfiltered", len(self.table)])
            for key, value in self.filtered_stats.items():
                writer.writerow([key, value])

    @classmethod
    def from_trajectory_file(cls, filename, track_filtered=False):
        """Load the results from a saved Trajectory file.

        Parameters
        ----------
        filename : `str`
            The file name for the input file.
        track_filtered : `bool`
            Whether to track (save) the filtered trajectories. This will use
            more memory and is recommended only for analysis.

        Raises
        ------
        Raises a FileNotFoundError if the file does not exist.
        """
        logger.info(f"Loading result trajectories from {filename}")
        if not Path(filename).is_file():
            raise FileNotFoundError(f"{filename} not found for load.")

        trj_list = Results.load_trajectory_file(filename)
        return cls.from_trajectories(trj_list, track_filtered)


class ResultsStreamWriter:
    """Write a results table to one parquet file a batch at a time.

    Each batch goes through ``write_results_to_files_destructive`` (so columns,
    types and table meta data match a single-shot write) into a temporary file,
    and is then appended to the output as its own row group. The output appears
    under its final name only when ``close`` succeeds.

    Parameters
    ----------
    filename : `str` or `Path`
        The parquet file to create.
    extra_meta : `dict`, optional
        Meta data to save with the table, as for ``write_results_to_files_destructive``.
    wcs : `astropy.wcs.WCS`, optional
        The global WCS to attach to each batch's table.
    mjd_utc_mid : `numpy.ndarray`, optional
        The midpoint times of the images in UTC MJD.
    table_meta : `dict`, optional
        Entries to set directly in each batch's table meta data.
    drop_columns : `list` of `str`, optional
        Columns to leave out of the output.
    overwrite : `bool`
        Overwrite an existing file. [default: True]
    temp_dir : `str` or `Path`, optional
        Where to write the temporary file each batch passes through. Defaults to the
        output file's directory, so that it is never on a memory-backed ``/tmp``.

    Notes
    -----
    Two temporary files are used, ``<filename>.partial`` (the output so far) and
    ``<stem>.partial-batch<suffix>`` (the batch being added). Their names are fixed,
    so a run that is killed leaves them behind and the next run writing the same
    ``filename`` removes them. Two runs must not stream to the same file at once.
    """

    def __init__(
        self,
        filename,
        extra_meta=None,
        wcs=None,
        mjd_utc_mid=None,
        table_meta=None,
        drop_columns=None,
        overwrite=True,
        temp_dir=None,
    ):
        self.filepath = Path(filename)
        if self.filepath.suffix not in (".parquet", ".parq"):
            raise ValueError(f"Streaming results require a parquet file. Got '{self.filepath.suffix}'.")
        if self.filepath.exists() and not overwrite:
            raise ValueError(f"File {self.filepath} already exists. Not overwriting.")
        self.extra_meta = {} if extra_meta is None else extra_meta
        self.wcs = wcs
        self.mjd_utc_mid = mjd_utc_mid
        self.table_meta = {} if table_meta is None else table_meta
        self.drop_columns = [] if drop_columns is None else list(drop_columns)
        self._empty_template = None
        self.num_rows = 0
        self.num_batches = 0
        self._partial = self.filepath.with_name(self.filepath.name + ".partial")
        batch_dir = self.filepath.parent if temp_dir is None else Path(temp_dir)
        self._batch_path = batch_dir / f"{self.filepath.stem}.partial-batch{self.filepath.suffix}"
        # An empty result file is written whole under this name and renamed. It stays beside the
        # output, because a rename cannot cross filesystems and temp_dir may be on another one.
        self._empty_path = self.filepath.with_name(
            f"{self.filepath.stem}.partial-empty{self.filepath.suffix}"
        )
        # Remove anything an earlier, killed run of the same output left behind.
        self._remove_temporaries()
        self._writer = None
        self._schema = None
        self._closed = False

    def _remove_temporaries(self):
        self._partial.unlink(missing_ok=True)
        self._batch_path.unlink(missing_ok=True)
        self._empty_path.unlink(missing_ok=True)

    def _as_extended(self, results):
        """Give a batch the column types it would have after ``Results.extend``.

        The in-memory path stacks every batch onto an empty `Results`, and that
        stack turns the columns the empty table lacks (the per-observation ones)
        into masked columns. The file records the column types, so do the same
        stack here.
        """
        results.table = vstack([Results().table, results.table])
        return results

    def _write_single(self, results, path):
        """Write one Results object with the standard writer and meta data.

        Every batch carries the WCS and meta data, so that each goes through the standard
        writer unchanged. A batch file is temporary and only the first one's meta data
        reaches the output, so this costs a few kilobytes per batch while it exists.
        """
        if self.wcs is not None:
            results.wcs = self.wcs
        for key, val in self.table_meta.items():
            results.table.meta[key] = val
        if self.mjd_utc_mid is not None:
            results.set_mjd_utc_mid(np.array(self.mjd_utc_mid))
        write_results_to_files_destructive(
            path,
            results,
            extra_meta=copy.deepcopy(self.extra_meta),
            separate_col_files=None,
            drop_columns=list(self.drop_columns),
            overwrite=True,
        )

    def write(self, results):
        """Append one batch of results to the output file.

        Parameters
        ----------
        results : `Results`
            The batch of results to append. It is modified in place and should
            be discarded afterwards.

        Raises
        ------
        Raises a ValueError if the writer is closed or if the batch's columns or
        types differ from those of the first batch.
        """
        import pyarrow.parquet as pq

        if self._closed:
            raise ValueError("ResultsStreamWriter is closed.")
        if len(results) == 0:
            # Keep the first empty batch: if every batch ends up empty, the output must
            # still have the columns and types of a filtered batch.
            if self._empty_template is None:
                self._empty_template = results
            return

        # Convert the batch into an arrow table exactly as the standard writer would store it.
        # The standard writer only writes files, so the batch is written to a temporary parquet
        # file, read back as an arrow table, and the temporary file is deleted. This gives the
        # batch the same columns, types and table meta data as a single-shot write.
        try:
            self._write_single(self._as_extended(results), self._batch_path)
            arrow_table = pq.read_table(self._batch_path)
        finally:
            self._batch_path.unlink(missing_ok=True)

        if self._writer is None:
            # The first batch opens the output file and fixes its schema, including the
            # table meta data stored with the schema.
            self._schema = arrow_table.schema
            self._writer = pq.ParquetWriter(self._partial, self._schema, version="2.4")
        else:
            # Later batches must match the first one. Only the first batch's meta data is kept.
            arrow_table = arrow_table.replace_schema_metadata(self._schema.metadata)
            if not arrow_table.schema.equals(self._schema):
                raise ValueError("Result batch columns or types changed while streaming results.")

        # Append this batch (and only this batch) to the open file as a new row group.
        self._writer.write_table(arrow_table)
        self.num_rows += arrow_table.num_rows
        self.num_batches += 1

    def close(self, empty_results=None):
        """Finish the file.

        If no rows were written an empty table is still produced: with the columns
        of a filtered batch when batches were seen but every row was filtered out,
        and otherwise ``empty_results`` as it is (no candidates at all).

        Parameters
        ----------
        empty_results : `Results`, optional
            The table to write if no batch was ever passed to ``write``. If None,
            an empty `Results` is written. Ignored when any batch was seen.
        """
        if self._closed:
            return
        self._closed = True
        try:
            if self._writer is not None:
                self._writer.close()
                os.replace(self._partial, self.filepath)
            else:
                if self._empty_template is not None:
                    empty_results = self._as_extended(self._empty_template)
                elif empty_results is None:
                    empty_results = Results()
                # Write under a temporary name and rename, so a partial file never has the final name.
                self._write_single(empty_results, self._empty_path)
                os.replace(self._empty_path, self.filepath)
        finally:
            # After a rename these are already gone; after a failure this drops what was written.
            self._remove_temporaries()
        logger.info(f"Streamed {self.num_rows} results in {self.num_batches} batches to {self.filepath}")

    def abort(self):
        """Drop a partially written file after a failure. Does nothing once closed."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._writer is not None:
                self._writer.close()
        finally:
            self._remove_temporaries()


def write_results_to_files_destructive(
    filename,
    results,
    extra_meta=None,
    separate_col_files=None,
    drop_columns=None,
    overwrite=True,
    image_columns=None,
):
    """Write the results to one or more files.

    Note
    ----
    This function modifies the `results` object in-place to drop columns
    as they are written out. This avoid creating unnecessary copies of the data, but
    destroys the original data.

    Parameters
    ----------
    filename : `str` or `Path`
        The name of the file to output the results to.
    results : `Results`
        The results to output. These results are modified in-place to drop
        columns as they are written out.
    extra_meta : `dict`, optional
        Any additional meta data to save with the table. This is saved in the
        table's meta data and can be retrieved later.
    separate_col_files : `list` of `str`, optional
        A list of column name regex patterns to write to separate files. If None, no separate files
        are written.
    drop_columns : `list` of `str`, optional
        A list of column names to skip when outputting results. If None, no columns are skipped.
    overwrite : `bool`, optional
        If True, overwrite existing files. If False, do not overwrite existing files.
        Defaults to True.
    image_columns : `list` of `str`, optional
        A list of column names that contain image-like data. These columns will be saved
        as FITS files when written separately. If None, auto-detection is used.
    """
    if drop_columns is None:
        drop_columns = []
    if extra_meta is None:
        extra_meta = {}

    # Check the file name is provided and valid.
    if not filename:
        raise ValueError("No filename provided for outputting results.")
    filepath = Path(filename)
    if filepath.exists() and not overwrite:
        raise ValueError(f"File {filepath} already exists. Not overwriting.")

    # Capture image column shapes BEFORE removing any columns.
    # This ensures the metadata is preserved even after columns are written to aux files.
    # Store the image column shapes in the extra metadata.
    image_col_shapes = results._detect_image_columns(image_columns)
    if image_col_shapes:
        extra_meta["image_column_shapes"] = {col: list(shape) for col, shape in image_col_shapes.items()}

    # Find the auxiliary files that we want to write separately, save them to a dictionary
    # (of column name -> column object) so we can easily write them out separately later.
    # Drop them from the table.
    all_separate_cols = {}
    if separate_col_files is not None:
        for pattern in separate_col_files:
            regex = re.compile(pattern)
            for col in results.colnames:
                if regex.fullmatch(col):
                    all_separate_cols[col] = results[col]
                    results.remove_column(col)
    extra_meta["separate_col_files"] = list(all_separate_cols.keys())

    # Drop any other columns specified. We do this after breaking out the separate columns to
    # ensure they are not accidentally removed from the main table.
    for col in drop_columns:
        if col not in results.colnames:
            logger.debug(f"Column {col} not found in results. Skipping.")
        else:
            results.remove_column(col)
    extra_meta["dropped_columns"] = drop_columns

    # Write the remaining data from the results to the main file. We do this BEFORE writing
    # out the auxiliary columns to guard against job pre-emption, ensuring the main table is
    # completed first.
    logger.info(f"Saving results table to {filepath}")
    results.write_table(filepath, overwrite=overwrite, extra_meta=extra_meta)

    # Write out the auxiliary columns to their own files after the main table has been saved.
    # Note these columns have already been removed from the main table.
    for col_name, col_data in all_separate_cols.items():
        is_image = col_name in image_col_shapes
        if is_image:
            col_file = filepath.with_name(filepath.stem + f"_{col_name}.fits")
        else:
            col_file = filepath.with_name(filepath.stem + f"_{col_name}" + filepath.suffix)

        logger.info(f"Saving column {col_name} to {col_file}")
        results.write_column(col_data, col_file, overwrite=overwrite, is_image=is_image)
