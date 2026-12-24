import shutil
import tempfile
from pathlib import Path

import numpy as np

import brinicle


class SearchAmongTests:
    """search_among: exact search among given ids, whatever the graph holds."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="search_among_test_"))

    def _vectors(self, n, dim, seed=0):
        return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)

    def _engine(self, name, dim, **options):
        return brinicle.VectorEngine(str(self.dir / name), dim, M=8, ef_construction=40, **options)

    def _add(self, engine, mode, vectors):
        engine.init(mode)
        for key, v in vectors.items():
            engine.ingest(key, v)
        engine.finalize()

    def _check(self, engine, vectors, ids, q, k):
        """Against every distance worked out here. ``vectors`` holds what is alive."""
        want = sorted((float(((vectors[i] - q) ** 2).sum()), i) for i in set(ids) if i in vectors)[:k]
        got = engine.search_among(q, ids, k)
        assert [i for i, _ in got] == [i for _, i in want]
        np.testing.assert_allclose([d for _, d in got], [d for d, _ in want], rtol=1e-4, atol=1e-5)

    def test_shards_updates_and_deletes(self):
        rng = np.random.default_rng(1)
        for n_shards in (1, 3):
            engine = self._engine(f"life{n_shards}", 24, n_shards=n_shards)
            vectors = {f"v{i}": v for i, v in enumerate(self._vectors(600, 24))}
            queries = self._vectors(5, 24, seed=2)

            def check():
                for q in queries:
                    for size, k in ((1, 5), (40, 7), (400, 10), (700, 1000)):
                        self._check(engine, vectors, [f"v{i}" for i in rng.integers(0, 720, size)], q, k)

            self._add(engine, "build", vectors)
            check()
            added = {f"v{600 + i}": v for i, v in enumerate(self._vectors(60, 24, seed=3))}
            self._add(engine, "insert", added)  # these are in the delta
            vectors.update(added)
            check()
            changed = {f"v{i * 7}": v for i, v in enumerate(self._vectors(50, 24, seed=4))}
            self._add(engine, "upsert", changed)  # the old version must not be found
            vectors.update(changed)
            check()
            gone = [f"v{i}" for i in range(0, 660, 11)]
            engine.delete_items(gone)
            for key in gone:
                del vectors[key]
            check()
            engine.rebuild_compact()
            check()
            engine.close()
            engine = self._engine(f"life{n_shards}", 24)
            check()
            engine.close()
        print("[OK] shards, updates and deletes")

    def test_complete_where_the_graph_is_not(self):
        # Fifty far-off vectors: a search of the graph with a small ef for
        # something near the others does not come across them.
        engine = self._engine("far", 16)
        vectors = {f"near{i}": v for i, v in enumerate(self._vectors(3000, 16))}
        vectors.update({f"far{i}": v + 100 for i, v in enumerate(self._vectors(50, 16, seed=5))})
        self._add(engine, "build", vectors)
        self._check(engine, vectors, [f"far{i}" for i in range(50)], vectors["near0"], 50)
        engine.close()
        print("[OK] complete where the graph is not")

    def test_edges(self):
        engine = self._engine("edges", 4)
        q = np.zeros(4, dtype=np.float32)
        assert engine.search_among(q, ["a"]) == []  # nothing built yet
        self._add(engine, "build", {c: np.full(4, i, dtype=np.float32) for i, c in enumerate("abcd")})
        assert engine.search_among(q, []) == []
        try:
            engine.search_among(q, ["a"], 0)
        except ValueError as e:
            assert "k must be at least 1" in str(e)
        else:
            raise AssertionError("k=0 was not refused")
        assert engine.search_among(q, ["x", "y"]) == []
        assert engine.search_among(q, ["b", "a", "b", "a"], 10) == [("a", 0.0), ("b", 4.0)]
        assert engine.search_among(q, list("dcba"), 10, threshold=16.0) == [("a", 0.0), ("b", 4.0)]
        try:
            engine.search_among(np.zeros(3, dtype=np.float32), ["a"])
        except RuntimeError:
            pass
        else:
            raise AssertionError("a query of another dimension was accepted")
        engine.close()
        print("[OK] edges")

    def test_items(self):
        """The item engine scores as its own search does, metadata included."""
        engine = brinicle.ItemSearchEngine(str(self.dir / "items"), dim=32, vector_dim=8, alpha=0.5)
        vectors = self._vectors(80, 8, seed=6)
        engine.init("build")
        for i, v in enumerate(vectors):
            engine.ingest(f"p{i}", f"wooden chair {i}", category=f"room {i % 4}", vector=v)
        engine.finalize()
        fields = dict(category="room 1", vector=vectors[9])
        every = engine.search_with_distance("wooden chair 9", k=80, efs=400, **fields)
        assert len(every) == 80
        some = {f"p{i}" for i in range(0, 80, 3)}
        got = engine.search_among("wooden chair 9", sorted(some), k=80, **fields)
        want = [(i, d) for i, d in every if i in some]
        np.testing.assert_allclose([d for _, d in got], [d for _, d in want], atol=1e-6)
        assert {i for i, _ in got} == some and got[0][0] == "p9"
        engine.close()
        print("[OK] items")

    def run_all(self):
        try:
            for name in sorted(n for n in dir(self) if n.startswith("test_")):
                getattr(self, name)()
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)


if __name__ == "__main__":
    SearchAmongTests().run_all()
