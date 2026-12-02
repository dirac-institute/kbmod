"""Write and read a dump of search candidates and their psi/phi curves.

The dump holds every candidate that survives the near-duplicate prefilter,
before sigma-G filtering, so that the CPU-only steps (sigma-G clipping, the
likelihood and observation count re-test, and writing the result table) can
run later in a separate job without a GPU.

A dump is two files:

* ``<name>.candidates.arrow`` - an uncompressed Arrow IPC file with one record
  batch per batch of candidates. It is written under a temporary name and
  renamed only when complete.
* ``<name>.candidates.yaml`` - written last, so its presence marks a complete
  dump. It records the row count, a CRC-32 of every column of every batch,
  the KBMOD version and git commit, the search configuration and the meta data
  the result table needs.
"""

import os
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
from astropy.io.misc import yaml as astropy_yaml

from kbmod.search import (
    extract_all_trajectory_flux,
    extract_all_trajectory_lh,
    extract_all_trajectory_obs_count,
    extract_all_trajectory_vx,
    extract_all_trajectory_vy,
    extract_all_trajectory_x,
    extract_all_trajectory_y,
)

DUMP_VERSION = 1
_SCALARS = (
    ("x", extract_all_trajectory_x, np.int32),
    ("y", extract_all_trajectory_y, np.int32),
    ("vx", extract_all_trajectory_vx, np.float32),
    ("vy", extract_all_trajectory_vy, np.float32),
    ("likelihood", extract_all_trajectory_lh, np.float32),
    ("flux", extract_all_trajectory_flux, np.float32),
    ("obs_count", extract_all_trajectory_obs_count, np.int32),
)
_CURVES = (("psi_curve", np.float32), ("phi_curve", np.float32), ("obs_invalid_reason", np.int8))


def kbmod_provenance():
    """The KBMOD build that is running: its version, and its git commit when the
    package is running from a git checkout (None otherwise)."""
    import kbmod

    package_dir = Path(kbmod.__file__).resolve().parent
    info = {
        "version": str(getattr(kbmod, "__version__", "unknown")),
        "package_dir": str(package_dir),
        "git_commit": None,
        "git_dirty": None,
    }
    try:
        git = ["git", "-C", str(package_dir)]
        commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
            status = subprocess.run(
                git + ["status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if status.returncode == 0:
                info["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def candidate_dump_paths(result_filename):
    """The dump's data and sidecar paths for a given ``result_filename``."""
    path = Path(result_filename)
    base = path.with_suffix("") if path.suffix else path
    return Path(str(base) + ".candidates.arrow"), Path(str(base) + ".candidates.yaml")


def _schema(num_times):
    fields = [pa.field(name, pa.from_numpy_dtype(dtype)) for name, _, dtype in _SCALARS]
    fields += [pa.field(name, pa.list_(pa.from_numpy_dtype(dtype), num_times)) for name, dtype in _CURVES]
    return pa.schema(fields)


def _crc(array):
    return zlib.crc32(memoryview(np.ascontiguousarray(array)).cast("B"))


class CandidateDumpWriter:
    """Writes batches of candidates and their curves to a dump.

    Parameters
    ----------
    result_filename : `str` or `Path`
        The result file the search was configured with. The dump is written
        beside it (see `candidate_dump_paths`).
    num_times : `int`
        The number of images in the search.
    """

    def __init__(self, result_filename, num_times):
        self.data_path, self.sidecar_path = candidate_dump_paths(result_filename)
        self.num_times = int(num_times)
        self.num_rows = 0
        self.batches = []
        self._partial = self.data_path.with_name(self.data_path.name + f".partial.{os.getpid()}")
        self._schema = _schema(self.num_times)
        self._closed = False
        # Recorded now, so it describes the code that ran the search.
        self.kbmod = kbmod_provenance()
        # A stale sidecar would mark an incomplete dump as complete.
        self.sidecar_path.unlink(missing_ok=True)
        self._sink = pa.OSFile(str(self._partial), "wb")
        self._writer = pa.ipc.new_file(self._sink, self._schema)

    def write(self, trajectories, psi_phi, invalid_reasons):
        """Append one batch.

        Parameters
        ----------
        trajectories : `list` of `Trajectory`
            The candidates.
        psi_phi : `numpy.ndarray`
            The (N, 2 * num_times) array from ``StackSearch.get_all_psi_phi_curves``.
        invalid_reasons : `numpy.ndarray`
            The (N, num_times) array from ``StackSearch.get_pixel_invalidity_reason``.
        """
        if self._closed:
            raise ValueError("CandidateDumpWriter is closed.")
        num = len(trajectories)
        if num == 0:
            return
        psi_phi = np.asarray(psi_phi)
        invalid_reasons = np.asarray(invalid_reasons)
        if psi_phi.shape != (num, 2 * self.num_times) or psi_phi.dtype != np.float32:
            raise ValueError(f"Unexpected psi/phi curves: {psi_phi.shape} {psi_phi.dtype}")
        if invalid_reasons.shape != (num, self.num_times):
            raise ValueError(f"Unexpected invalidity reasons: {invalid_reasons.shape}")
        reasons = invalid_reasons.astype(np.int8)
        if not np.array_equal(reasons, invalid_reasons):
            raise ValueError("Invalidity reasons do not fit in int8.")

        columns = {}
        for name, extract, dtype in _SCALARS:
            values = np.asarray(extract(trajectories))
            columns[name] = values.astype(dtype)
            if not np.array_equal(columns[name], values, equal_nan=values.dtype.kind == "f"):
                raise ValueError(f"Column {name} does not fit in {np.dtype(dtype)}.")
        columns["psi_curve"] = np.ascontiguousarray(psi_phi[:, : self.num_times])
        columns["phi_curve"] = np.ascontiguousarray(psi_phi[:, self.num_times :])
        columns["obs_invalid_reason"] = np.ascontiguousarray(reasons)

        arrays = []
        for field in self._schema:
            values = columns[field.name]
            if values.ndim == 2:
                arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), self.num_times))
            else:
                arrays.append(pa.array(values))
        self._writer.write_batch(pa.record_batch(arrays, schema=self._schema))
        self.batches.append({"rows": num, "crc32": {name: _crc(values) for name, values in columns.items()}})
        self.num_rows += num

    def close(self, config=None, meta=None, mjd_utc_mid=None, zeroed_times=None):
        """Finish the dump and write the sidecar that marks it complete."""
        if self._closed:
            return
        self._closed = True
        self._writer.close()
        self._sink.close()
        os.replace(self._partial, self.data_path)
        sidecar = {
            "version": DUMP_VERSION,
            "format": "arrow-ipc-file",
            "data_file": self.data_path.name,
            "data_bytes": self.data_path.stat().st_size,
            "num_rows": self.num_rows,
            "num_times": self.num_times,
            "columns": [field.name for field in self._schema],
            "stage": "after near-duplicate prefilter, before sigma-G filtering",
            "kbmod": self.kbmod,
            "batches": self.batches,
            "config": None if config is None else config.to_yaml(),
            "meta": {} if meta is None else dict(meta),
            "mjd_utc_mid": None if mjd_utc_mid is None else np.asarray(mjd_utc_mid, dtype=float).tolist(),
            "zeroed_times": None if zeroed_times is None else np.asarray(zeroed_times, dtype=float).tolist(),
        }
        partial = self.sidecar_path.with_name(self.sidecar_path.name + f".partial.{os.getpid()}")
        with open(partial, "w") as handle:
            handle.write(astropy_yaml.dump(sidecar))
        os.replace(partial, self.sidecar_path)

    def abort(self):
        """Drop a partially written dump after a failure."""
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.close()
            self._sink.close()
        finally:
            self._partial.unlink(missing_ok=True)


def read_candidate_dump_info(result_filename):
    """Read a dump's sidecar. Raises if the dump is missing or incomplete."""
    data_path, sidecar_path = candidate_dump_paths(result_filename)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"No complete candidate dump: {sidecar_path} is missing.")
    with open(sidecar_path) as handle:
        info = astropy_yaml.load(handle.read())
    if info.get("version") != DUMP_VERSION:
        raise ValueError(f"Unsupported candidate dump version: {info.get('version')}")
    if not data_path.is_file() or data_path.stat().st_size != info["data_bytes"]:
        raise ValueError(f"Candidate dump data file is missing or the wrong size: {data_path}")
    return info


def iter_candidate_dump(result_filename, verify=True):
    """Yield each batch of a dump as a `dict` of numpy arrays.

    Curve columns are (N, num_times) arrays. With ``verify`` every column is
    checked against the CRC-32 recorded when it was written.
    """
    info = read_candidate_dump_info(result_filename)
    data_path, _ = candidate_dump_paths(result_filename)
    num_times = info["num_times"]
    total = 0
    with pa.memory_map(str(data_path), "rb") as source:
        reader = pa.ipc.open_file(source)
        if reader.num_record_batches != len(info["batches"]):
            raise ValueError("Candidate dump batch count does not match its sidecar.")
        for idx, expected in enumerate(info["batches"]):
            batch = reader.get_batch(idx)
            out = {}
            for name in info["columns"]:
                column = batch.column(name)
                if pa.types.is_fixed_size_list(column.type):
                    out[name] = column.flatten().to_numpy(zero_copy_only=True).reshape(-1, num_times)
                else:
                    out[name] = column.to_numpy(zero_copy_only=True)
            if batch.num_rows != expected["rows"]:
                raise ValueError(f"Candidate dump batch {idx} has the wrong number of rows.")
            if verify:
                for name, values in out.items():
                    if _crc(values) != expected["crc32"][name]:
                        raise ValueError(f"Candidate dump batch {idx} column {name} failed its checksum.")
            total += batch.num_rows
            yield out
    if total != info["num_rows"]:
        raise ValueError("Candidate dump row count does not match its sidecar.")
