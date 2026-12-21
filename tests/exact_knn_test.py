import numpy as np

from brinicle import _brinicle


class ExactKnnTests:
    """brute_knn_batch: right neighbours in a fixed order, whatever the shape
    of the input and the number of threads."""

    def _expected(self, X, Q, k):
        """All distances by l2_sqr, then sorted: equal ones by row."""
        d = np.array([[_brinicle.l2_sqr(q, x) for x in X] for q in Q], dtype=np.float32)
        order = np.argsort(d, axis=1, kind="stable")[:, :k]
        return order, np.take_along_axis(d, order, axis=1)

    def _check(self, X, Q, k):
        want_ids, want = self._expected(X, Q, k)
        first = None
        for n_jobs in (1, 2, 7, -1):
            ids, dist = _brinicle.brute_knn_batch(X, Q, k, n_jobs)
            np.testing.assert_allclose(dist, want, rtol=1e-4, atol=1e-5)
            if first is None:
                first = ids, dist
                got = np.array([[_brinicle.l2_sqr(q, X[i]) for i in row] for q, row in zip(Q, ids)])
                np.testing.assert_allclose(got, dist, rtol=1e-4, atol=1e-5)
                assert all(len(set(row)) == len(row) for row in ids.tolist()), "a row was returned twice"
            assert np.array_equal(ids, first[0]) and np.array_equal(dist, first[1]), "depends on the threads"
        return want_ids, first[0]

    def test_shapes(self):
        rng = np.random.default_rng(0)
        # Dimensions around the vector width, and query counts around the
        # groups of four and the batches of 256 the queries are taken in.
        for n, dim, nq, k in ((1, 1, 1, 1), (3, 5, 2, 3), (90, 8, 4, 5), (90, 15, 5, 5), (200, 16, 7, 10),
                              (300, 33, 3, 300), (400, 100, 1, 10), (60, 1027, 6, 3), (40, 3, 517, 4)):
            X = rng.normal(size=(n, dim)).astype(np.float32)
            Q = rng.normal(size=(nq, dim)).astype(np.float32)
            self._check(X, Q, k)
        print("[OK] shapes")

    def test_several_blocks(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(3000, 256)).astype(np.float32)  # 3 MB: more than one block
        self._check(X, X[[0, 1499, 2999]], 20)
        print("[OK] several blocks")

    def test_equal_distances_lower_row_first(self):
        rng = np.random.default_rng(2)
        few = rng.integers(0, 3, size=(30, 4)).astype(np.float32)
        X = np.tile(few, (40, 1))
        want, got = self._check(X, few[:9], 50)
        assert np.array_equal(want, got)
        print("[OK] equal distances")

    def test_k_larger_than_rows(self):
        X = np.eye(5, dtype=np.float32)
        ids, dist = _brinicle.brute_knn_batch(X, X[:2], 50)
        assert ids.shape == dist.shape == (2, 5)
        assert ids[0].tolist() == [0, 1, 2, 3, 4]
        print("[OK] k larger than the number of rows")

    def test_nan_row_comes_last(self):
        X = np.random.default_rng(3).normal(size=(50, 8)).astype(np.float32)
        X[7] = np.nan
        ids, dist = _brinicle.brute_knn_batch(X, X[:3], 50, 2)
        assert all(sorted(row) == list(range(50)) and row[-1] == 7 for row in ids.tolist())
        assert np.isinf(dist[:, -1]).all()
        print("[OK] NaN row last")

    def test_refuses_bad_input(self):
        X = np.zeros((4, 3), dtype=np.float32)
        for args in ((X, np.zeros((1, 2), dtype=np.float32), 1), (X, X, 0), (X, X[0], 1)):
            try:
                _brinicle.brute_knn_batch(*args)
            except RuntimeError:
                continue
            raise AssertionError("bad input was accepted")
        print("[OK] bad input refused")

    def run_all(self):
        for name in sorted(n for n in dir(self) if n.startswith("test_")):
            getattr(self, name)()
        return True


if __name__ == "__main__":
    ExactKnnTests().run_all()
