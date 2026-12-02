"""A data structure for online clustering of result trajectories."""

import numpy as np

from kbmod.search import (
    extract_all_trajectory_vx,
    extract_all_trajectory_vy,
    extract_all_trajectory_x,
    extract_all_trajectory_y,
)


class TrajectoryClusterGrid:
    """A spatial hash of trajectory results.

    Attributes
    ----------
    bin_width : `int`
        The width of each of the spatial bins (in pixels).
        Default is 10.
    max_time : `float`
        The maximum time difference between the first and last points in a trajectory.
        Default is 1.0.
    table : `dict`
        A dictionary mapping spatial bins to listthe best trajectory results
        that fell into that bin.
    count : `dict`
        A dictionary mapping spatial bins to the number of results that
        fell into that bin.
    total_count : `int`
        The total number of results that have been added to the table.
    """

    def __init__(self, bin_width=10, max_time=1.0):
        """Initialize the TrajectoryClusterTable.

        Parameters
        ----------
        bin_width : `int`, optional
            The width of each of the spatial bins (in pixels).
        """
        if bin_width < 1 or not np.isfinite(bin_width):
            raise ValueError(f"Bin width must be at least 1. Got {bin_width}.")
        self.bin_width = bin_width

        if max_time < 0 or not np.isfinite(max_time):
            raise ValueError(f"Max time must be >= 0. Got {max_time}.")
        self.max_time = max_time

        self.table = {}
        self.count = {}
        self.idx_table = {}
        self.total_count = 0

    def __len__(self):
        return len(self.table)

    def add_trajectory(self, trj, idx=None):
        """Add a result to the table.

        Parameters
        ----------
        trj : `Trajectory`
            The trajectory result to add.
        idx : `int`, optional
            The index of the result in the original list of results.
            Used for filtering.
        """
        if idx is None:
            idx = self.total_count

        # Compute the spatial bin.
        xs_bin = int(trj.x / self.bin_width)
        ys_bin = int(trj.y / self.bin_width)
        xe_bin = int((trj.x + self.max_time * trj.vx) / self.bin_width)
        ye_bin = int((trj.y + self.max_time * trj.vy) / self.bin_width)

        bin_key = (xs_bin, ys_bin, xe_bin, ye_bin)
        if bin_key not in self.table:
            # If this is the first time we have seen the bin, add the trajectory.
            self.table[bin_key] = trj
            self.count[bin_key] = 1
            self.idx_table[bin_key] = idx
        else:
            # Check if the new trajectory is better than the old one.
            old_result = self.table[bin_key]
            if trj.lh > old_result.lh:
                self.table[bin_key] = trj
                self.idx_table[bin_key] = idx
            self.count[bin_key] += 1

        self.total_count += 1

    def add_trajectory_list(self, trj_list):
        """Add a list of results to the table.

        Parameters
        ----------
        trj_list : `list` of `Trajectory`
            The trajectories to add.
        """
        # Extract the components for all results.
        x0 = np.asanyarray(extract_all_trajectory_x(trj_list))
        y0 = np.asanyarray(extract_all_trajectory_y(trj_list))
        vx = np.asanyarray(extract_all_trajectory_vx(trj_list))
        vy = np.asanyarray(extract_all_trajectory_vy(trj_list))

        # Compute the spatial bin (vectorized) for all results.
        xs_bin = (x0 / self.bin_width).astype(int)
        ys_bin = (y0 / self.bin_width).astype(int)
        xe_bin = ((x0 + self.max_time * vx) / self.bin_width).astype(int)
        ye_bin = ((y0 + self.max_time * vy) / self.bin_width).astype(int)

        # We need to insert the trajectories serially because we are modifying the table.
        for idx, trj in enumerate(trj_list):
            bin_key = (xs_bin[idx], ys_bin[idx], xe_bin[idx], ye_bin[idx])
            old_result = self.table.get(bin_key, None)

            if old_result is None:
                self.table[bin_key] = trj
                self.count[bin_key] = 1
                self.idx_table[bin_key] = idx
            elif trj.lh > old_result.lh:
                self.table[bin_key] = trj
                self.idx_table[bin_key] = idx
                self.count[bin_key] += 1
            else:
                self.count[bin_key] += 1

        self.total_count += len(trj_list)

    def check_nearby(self, trj, idx=None):
        """Check if a trajectory is near any existing trajectories in the table.

        Parameters
        ----------
        trj : `Trajectory`
            The trajectory result to check.
        idx : `int`, optional
            The index of the result in the original list of results.
            Used for filtering.

        Returns
        -------
        `bool`
            True if the trajectory is near any existing trajectories in the table, False otherwise.
        """
        if idx is None:
            idx = self.total_count

        # Compute the spatial bin.
        xs_bin = int(trj.x / self.bin_width)
        ys_bin = int(trj.y / self.bin_width)
        xe_bin = int((trj.x + self.max_time * trj.vx) / self.bin_width)
        ye_bin = int((trj.y + self.max_time * trj.vy) / self.bin_width)

        bin_key = (xs_bin, ys_bin, xe_bin, ye_bin)
        return bin_key in self.table

    def get_trajectories(self):
        """Get all of the best trajectories from each bin.

        Returns
        -------
        `list`
            A list of the best trajectory results from each bin.
        """
        return list(self.table.values())

    def get_indices(self):
        """Get the indices of the best trajectories from each bin.

        Returns
        -------
        `list`
            A list of the indices of the best trajectory results from each bin.
        """
        return list(self.idx_table.values())


def apply_trajectory_grid_filter(trajectories, bin_width, max_dt):
    """Use the TrajectoryClusterGrid to remove near duplicates.

    Parameters
    ----------
    trajectories : `list` of `Trajectory`
        The trajectories to filter.
    bin_width : `int`
        The width of the bins in TrajectoryClusterGrid.
    max_dt : `float`
        The maximum time to use.

    Returns
    -------
    results : `list` of `Trajectory`
        The unfiltered trajectories.
    indices : `list` of `int`
        The indices of the unfiltered trajectories.
    """
    grid_filter = TrajectoryClusterGrid(bin_width=bin_width, max_time=max_dt)
    for idx, trj in enumerate(trajectories):
        grid_filter.add_trajectory(trj, idx=idx)
    return grid_filter.get_trajectories(), grid_filter.get_indices()


def apply_trajectory_grid_filter_columns(
    x, y, vx, vy, lh, bin_width, max_dt, block_bins=16, slice_rows=8_000_000
):
    """Remove near duplicates from columns of trajectory data, one block of starting
    pixels at a time.

    Gives the same rows in the same order as ``apply_trajectory_grid_filter`` on the
    equivalent list of trajectories, but needs no per-trajectory Python object and
    holds working arrays for only one block at a time.

    This is exact, not approximate: a trajectory's bin includes the bin of its starting
    x pixel, so every member of a bin lies in the same block of starting x bins and
    blocks can be filtered independently. Within a bin the earliest row at the bin's
    highest likelihood is kept (a later row replaces the current one only if strictly
    better), and bins are returned in order of first appearance.

    Parameters
    ----------
    x, y : `numpy.ndarray`
        The integer starting pixels of each trajectory.
    vx, vy : `numpy.ndarray`
        The velocities of each trajectory (float32).
    lh : `numpy.ndarray`
        The likelihood of each trajectory.
    bin_width : `int`
        The width of the spatial bins (in pixels).
    max_dt : `float`
        The time between the first and last images.
    block_bins : `int`
        The number of starting x bins filtered together. Smaller uses less memory.
    slice_rows : `int`
        The number of rows examined at once when labelling blocks.

    Returns
    -------
    indices : `numpy.ndarray`
        The indices of the kept trajectories, in the order
        ``apply_trajectory_grid_filter`` returns them.
    """
    if bin_width < 1 or not np.isfinite(bin_width):
        raise ValueError(f"Bin width must be at least 1. Got {bin_width}.")
    if max_dt < 0 or not np.isfinite(max_dt):
        raise ValueError(f"Max time must be >= 0. Got {max_dt}.")
    if block_bins < 1:
        raise ValueError(f"block_bins must be at least 1. Got {block_bins}.")
    num = len(x)
    if num == 0:
        return np.zeros(0, dtype=np.int64)
    bw = float(bin_width)
    max_time = np.float64(max_dt)

    def _bins(pos, vel=None):
        # The same float64 arithmetic and truncation toward zero as TrajectoryClusterGrid:
        # int(x / bw) and int((x + max_time * vx) / bw) with vx widened from float32.
        pos = np.asarray(pos).astype(np.float64)
        if vel is not None:
            pos = pos + max_time * np.asarray(vel, dtype=np.float32).astype(np.float64)
        return (pos / bw).astype(np.int64)

    # Label each row with its block of starting x bins, a slice at a time.
    block = np.empty(num, dtype=np.int32)
    for start in range(0, num, slice_rows):
        stop = min(start + slice_rows, num)
        block[start:stop] = np.floor_divide(_bins(x[start:stop]), block_bins)

    kept_parts = []
    first_parts = []
    for label in range(int(block.min()), int(block.max()) + 1):
        rows = np.flatnonzero(block == label)  # ascending, so the original order is preserved
        if len(rows) == 0:
            continue
        xs = _bins(x[rows])
        ys = _bins(y[rows])
        xe = _bins(x[rows], vx[rows])
        ye = _bins(y[rows], vy[rows])

        # Group rows by bin. lexsort is stable, so rows of a bin stay in their original order.
        order = np.lexsort((ye, xe, ys, xs))
        xs, ys, xe, ye = xs[order], ys[order], xe[order], ye[order]
        new_bin = np.ones(len(rows), dtype=bool)
        new_bin[1:] = (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1]) | (xe[1:] != xe[:-1]) | (ye[1:] != ye[:-1])
        del xs, ys, xe, ye
        starts = np.flatnonzero(new_bin)
        group = np.cumsum(new_bin) - 1
        del new_bin

        lh_sorted = np.asarray(lh[rows], dtype=np.float32)[order]
        best_lh = np.fmax.reduceat(lh_sorted, starts)  # max ignoring NaN (NaN if the bin is all NaN)
        hits = np.flatnonzero(lh_sorted == best_lh[group])  # NaN never matches
        hit_groups, first_hit = np.unique(group[hits], return_index=True)
        best = starts.copy()
        best[hit_groups] = hits[first_hit]  # the earliest row at the bin's highest likelihood
        # A bin whose first row has a NaN likelihood keeps that row: nothing compares greater.
        nan_first = np.isnan(lh_sorted[starts])
        best[nan_first] = starts[nan_first]

        kept_parts.append(rows[order[best]])
        first_parts.append(rows[order[starts]])
        del rows, order, group, lh_sorted, hits

    kept = np.concatenate(kept_parts)
    first_seen = np.concatenate(first_parts)
    # Bins come out in the order their first member appeared.
    return kept[np.argsort(first_seen, kind="stable")].astype(np.int64)
