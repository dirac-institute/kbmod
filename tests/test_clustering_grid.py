import unittest

import numpy as np

from kbmod.filters.clustering_grid import (
    apply_trajectory_grid_filter,
    apply_trajectory_grid_filter_columns,
    TrajectoryClusterGrid,
)
from kbmod.search import Trajectory


class test_trajectory_cluster_grid(unittest.TestCase):
    def test_trajectory_cluster_grid_basic(self):
        """Tests the basic functionality of the TrajectoryClusterGrid."""
        table = TrajectoryClusterGrid(10, 1.0)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.total_count, 0)

        # Add a single trajectory.
        table.add_trajectory(Trajectory(0, 0, 0.0, 0.0, 1.0, 10.0, 10))
        self.assertEqual(len(table), 1)
        self.assertEqual(table.total_count, 1)
        self.assertIsNotNone(table.table.get((0, 0, 0, 0)))
        self.assertEqual(table.count.get((0, 0, 0, 0)), 1)
        self.assertEqual(table.get_indices(), [0])

        # Check that we find it (and some nearby points)
        assert table.check_nearby(Trajectory(0, 0, 0.0, 0.0, 1.0, 10.0, 10))
        assert table.check_nearby(Trajectory(0, 0, 0.0, 0.01, 1.0, 10.0, 10))
        assert table.check_nearby(Trajectory(0, 1, 0.0, 0.0, 1.0, 10.0, 10))
        assert table.check_nearby(Trajectory(1, 0, 0.0, 0.01, 1.0, 10.0, 10))
        assert table.check_nearby(Trajectory(1, 1, 0.0, 0.0, 1.0, 10.0, 10))

        # Check a few query trajectories that are not in the table yet. The first two are
        # new bins and the third overlaps the second. Then add them (we should only add 2).
        assert not table.check_nearby(Trajectory(21, 21, 10.0, 10.0, 1.0, 10.0, 10))
        assert not table.check_nearby(Trajectory(21, 21, 0.0, 0.0, 1.0, 10.0, 10))
        assert not table.check_nearby(Trajectory(21, 21, 0.0, 0.0, 1.0, 100.0, 9))
        table.add_trajectory(Trajectory(21, 21, 10.0, 10.0, 1.0, 10.0, 10))
        table.add_trajectory(Trajectory(21, 21, 0.0, 0.0, 1.0, 10.0, 10))
        table.add_trajectory(Trajectory(21, 21, 0.0, 0.0, 1.0, 100.0, 9))

        self.assertEqual(len(table), 3)
        self.assertEqual(table.total_count, 4)
        self.assertIsNotNone(table.table.get((0, 0, 0, 0)))
        self.assertIsNotNone(table.table.get((2, 2, 3, 3)))
        self.assertIsNotNone(table.table.get((2, 2, 2, 2)))
        self.assertEqual(table.count.get((0, 0, 0, 0)), 1)
        self.assertEqual(table.count.get((2, 2, 3, 3)), 1)
        self.assertEqual(table.count.get((2, 2, 2, 2)), 2)
        self.assertEqual(table.table[(2, 2, 2, 2)].obs_count, 9)

        self.assertEqual(set(table.get_indices()), set([0, 1, 3]))
        self.assertEqual(len(table.get_trajectories()), 3)

        # Add a worse trajectory to the (0, 0, 0, 0) bin.
        self.assertTrue(table.check_nearby(Trajectory(0, 0, 0.0, 0.0, 1.0, 5.0, 5)))
        table.add_trajectory(Trajectory(0, 0, 0.0, 0.0, 1.0, 5.0, 5))
        self.assertEqual(len(table), 3)
        self.assertEqual(table.count[(0, 0, 0, 0)], 2)
        self.assertEqual(table.table[(0, 0, 0, 0)].obs_count, 10)

        self.assertEqual(set(table.get_indices()), set([0, 1, 3]))
        self.assertEqual(len(table.get_trajectories()), 3)

        # Add a better trajectory to the (0, 0, 0, 0) bin.
        table.add_trajectory(Trajectory(0, 0, 0.0, 0.0, 1.0, 15.0, 15), idx=10)
        self.assertEqual(len(table), 3)
        self.assertEqual(table.count[(0, 0, 0, 0)], 3)
        self.assertEqual(table.table[(0, 0, 0, 0)].obs_count, 15)

        self.assertEqual(set(table.get_indices()), set([10, 1, 3]))
        self.assertEqual(len(table.get_trajectories()), 3)

    def test_trajectory_cluster_add_list(self):
        """Tests that we can add a list of Trajectories to the grid."""
        table = TrajectoryClusterGrid(10, 1.0)
        self.assertEqual(len(table), 0)
        self.assertEqual(table.total_count, 0)

        trj_list = [
            Trajectory(0, 0, 0.0, 0.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 10.0, 10.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 0.0, 0.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 0.0, 0.0, 1.0, 100.0, 9),
            Trajectory(0, 0, 0.0, 0.0, 1.0, 5.0, 5),
        ]
        table.add_trajectory_list(trj_list)

        self.assertEqual(len(table), 3)
        self.assertEqual(table.total_count, 5)
        self.assertIsNotNone(table.table.get((0, 0, 0, 0)))
        self.assertIsNotNone(table.table.get((2, 2, 3, 3)))
        self.assertIsNotNone(table.table.get((2, 2, 2, 2)))
        self.assertEqual(table.count.get((0, 0, 0, 0)), 2)
        self.assertEqual(table.count.get((2, 2, 3, 3)), 1)
        self.assertEqual(table.count.get((2, 2, 2, 2)), 2)
        self.assertEqual(table.table[(0, 0, 0, 0)].obs_count, 10)
        self.assertEqual(table.table[(2, 2, 2, 2)].obs_count, 9)

        self.assertEqual(set(table.get_indices()), set([0, 1, 3]))
        self.assertEqual(len(table.get_trajectories()), 3)

    def test_apply_trajectory_grid_filter(self):
        trjs = [
            Trajectory(0, 0, 0.0, 0.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 10.0, 10.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 0.0, 0.0, 1.0, 10.0, 10),
            Trajectory(21, 21, 0.0, 0.0, 1.0, 100.0, 9),
            Trajectory(0, 0, 0.0, 0.0, 1.0, 5.0, 5),
            Trajectory(0, 0, 0.0, 0.0, 1.0, 15.0, 15),
        ]

        results, indices = apply_trajectory_grid_filter(trjs, bin_width=10, max_dt=1.0)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(indices), 3)
        self.assertEqual(set(indices), set([5, 1, 3]))


class test_trajectory_grid_filter_columns(unittest.TestCase):
    def _compare(self, x, y, vx, vy, lh, bin_width, max_dt):
        trjs = [
            Trajectory(int(x[i]), int(y[i]), float(vx[i]), float(vy[i]), 1.0, float(lh[i]), 5)
            for i in range(len(x))
        ]
        _, expected = apply_trajectory_grid_filter(trjs, bin_width, max_dt)
        expected = [int(i) for i in expected]
        found = apply_trajectory_grid_filter_columns(x, y, vx, vy, lh, bin_width, max_dt)
        # The same rows are kept, and they come back in their original order.
        self.assertEqual(found.tolist(), sorted(expected))
        if np.all(lh[:-1] >= lh[1:]):
            # On rows sorted by falling likelihood, as a search leaves them, that is
            # also the order of the list-based filter.
            self.assertEqual(found.tolist(), expected)

    def test_matches_grid_filter(self):
        """The column filter keeps the same rows as the list-based one, and in the same
        order when the rows are sorted by likelihood."""
        rng = np.random.default_rng(101)
        num = 6000
        for bin_width, max_dt, sort_desc in [
            (10, 3.0, True),
            (3, 0.4, True),
            (7, 12.5, False),
            (1, 0.0, True),
        ]:
            # Negative and positive pixels exercise truncation toward zero across bin 0.
            x = rng.integers(-25, 140, num).astype(np.int32)
            y = rng.integers(-25, 90, num).astype(np.int32)
            vx = rng.uniform(-30.0, 30.0, num).astype(np.float32)
            vy = rng.uniform(-30.0, 30.0, num).astype(np.float32)
            # A few distinct likelihoods so that exact ties are common.
            lh = rng.choice(np.linspace(4.0, 9.0, 12), num).astype(np.float32)
            if sort_desc:
                order = np.argsort(-lh, kind="stable")
                x, y, vx, vy, lh = x[order], y[order], vx[order], vy[order], lh[order]
            self._compare(x, y, vx, vy, lh, bin_width, max_dt)

    def test_ties_keep_the_earliest_row(self):
        """Rows that share a bin's highest likelihood: the earliest is kept, wherever it sits."""
        x = np.array([5, 5, 5, 5, 40, 40, 40], dtype=np.int32)
        y = np.zeros(7, dtype=np.int32)
        vx = np.zeros(7, dtype=np.float32)
        vy = np.zeros(7, dtype=np.float32)
        lh = np.array([3.0, 9.0, 9.0, 9.0, 6.0, 2.0, 6.0], dtype=np.float32)
        found = apply_trajectory_grid_filter_columns(x, y, vx, vy, lh, 10, 1.0)
        self.assertEqual(found.tolist(), [1, 4])
        self._compare(x, y, vx, vy, lh, 10, 1.0)

    def test_nan_likelihoods_are_dropped(self):
        """A row with a NaN likelihood is never returned, even when it is alone in its bin."""
        x = np.array([5, 5, 5, 40, 40, 40, 80], dtype=np.int32)
        y = np.zeros(7, dtype=np.int32)
        vx = np.zeros(7, dtype=np.float32)
        vy = np.zeros(7, dtype=np.float32)
        lh = np.array([np.nan, 9.0, 3.0, 2.0, np.nan, 6.0, np.nan], dtype=np.float32)
        found = apply_trajectory_grid_filter_columns(x, y, vx, vy, lh, 10, 1.0)
        # The bin at x=5 keeps row 1, the bin at x=40 keeps row 5 and the bin at x=80 is empty.
        self.assertEqual(found.tolist(), [1, 5])

        # The rows that are left are filtered as if the NaN rows had never been there.
        rng = np.random.default_rng(55)
        num = 3000
        x = rng.integers(0, 100, num).astype(np.int32)
        y = rng.integers(0, 100, num).astype(np.int32)
        vx = rng.uniform(-10.0, 10.0, num).astype(np.float32)
        vy = rng.uniform(-10.0, 10.0, num).astype(np.float32)
        lh = rng.choice(np.linspace(4.0, 9.0, 12), num).astype(np.float32)
        lh[rng.random(num) < 0.2] = np.nan
        rows = np.flatnonzero(~np.isnan(lh))
        found = apply_trajectory_grid_filter_columns(x, y, vx, vy, lh, 10, 2.0)
        expected = apply_trajectory_grid_filter_columns(
            x[rows], y[rows], vx[rows], vy[rows], lh[rows], 10, 2.0
        )
        self.assertEqual(found.tolist(), rows[expected].tolist())
        self._compare(x[rows], y[rows], vx[rows], vy[rows], lh[rows], 10, 2.0)

        all_nan = np.full(7, np.nan, dtype=np.float32)
        self.assertEqual(
            len(apply_trajectory_grid_filter_columns(x[:7], y[:7], vx[:7], vy[:7], all_nan, 10, 1.0)), 0
        )

    def test_structured_view_columns(self):
        """Strided field views of a structured array (the result buffer layout) work."""
        rng = np.random.default_rng(7)
        dtype = np.dtype(
            [
                ("vx", "f4"),
                ("vy", "f4"),
                ("lh", "f4"),
                ("flux", "f4"),
                ("x", "i4"),
                ("y", "i4"),
                ("obs_count", "i4"),
            ]
        )
        rec = np.zeros(2000, dtype=dtype)
        rec["x"] = rng.integers(0, 100, 2000)
        rec["y"] = rng.integers(0, 100, 2000)
        rec["vx"] = rng.uniform(-5, 5, 2000)
        rec["vy"] = rng.uniform(-5, 5, 2000)
        rec["lh"] = np.sort(rng.uniform(4, 20, 2000))[::-1]
        self._compare(rec["x"], rec["y"], rec["vx"], rec["vy"], rec["lh"], 10, 2.0)

    def test_empty_and_invalid(self):
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        result = apply_trajectory_grid_filter_columns(empty_i, empty_i, empty_f, empty_f, empty_f, 10, 1.0)
        self.assertEqual(len(result), 0)
        with self.assertRaises(ValueError):
            apply_trajectory_grid_filter_columns(empty_i, empty_i, empty_f, empty_f, empty_f, 0, 1.0)
        with self.assertRaises(ValueError):
            apply_trajectory_grid_filter_columns(empty_i, empty_i, empty_f, empty_f, empty_f, 10, -1.0)


if __name__ == "__main__":
    unittest.main()
