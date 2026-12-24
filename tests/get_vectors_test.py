import shutil
import tempfile
from pathlib import Path

import numpy as np

import brinicle


class GetVectorsTests:
    """get_vectors: the stored vectors of given ids, whatever the graph holds."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="get_vectors_test_"))

    def _vectors(self, n, dim, seed=0):
        return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)

    def _engine(self, name, dim, **options):
        return brinicle.VectorEngine(str(self.dir / name), dim, M=8, ef_construction=40, **options)

    def _add(self, engine, mode, vectors):
        engine.init(mode)
        for key, v in vectors.items():
            engine.ingest(key, v)
        engine.finalize()

    def _check(self, engine, vectors, ids):
        """Against what was given. ``vectors`` holds what is alive."""
        want = [i for i in dict.fromkeys(ids) if i in vectors]
        found, got = engine.get_vectors(ids)
        assert found == want, (found[:5], want[:5])
        assert got.dtype == np.float32 and got.shape == (len(want), engine.dim)
        if want:
            np.testing.assert_array_equal(got, np.array([vectors[i] for i in want]))

    def test_shards_updates_and_deletes(self):
        rng = np.random.default_rng(1)
        for n_shards in (1, 3):
            engine = self._engine(f"life{n_shards}", 24, n_shards=n_shards)
            vectors = {f"v{i}": v for i, v in enumerate(self._vectors(600, 24))}

            def check():
                for size in (1, 40, 400, 900):
                    self._check(engine, vectors, [f"v{i}" for i in rng.integers(0, 720, size)])

            self._add(engine, "build", vectors)
            check()
            added = {f"v{600 + i}": v for i, v in enumerate(self._vectors(60, 24, seed=3))}
            self._add(engine, "insert", added)  # these are in the delta
            vectors.update(added)
            check()
            changed = {f"v{i * 7}": v for i, v in enumerate(self._vectors(50, 24, seed=4))}
            self._add(engine, "upsert", changed)  # the old version must not come back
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

    def test_quantized_index_gives_the_float_vectors(self):
        engine = self._engine("sq8", 16, quantization="sq8")
        vectors = {f"q{i}": v for i, v in enumerate(self._vectors(300, 16, seed=7))}
        self._add(engine, "build", vectors)
        self._check(engine, vectors, sorted(vectors)[::7])
        engine.close()
        print("[OK] quantized index gives the float vectors")

    def test_edges(self):
        engine = self._engine("edges", 4)
        found, got = engine.get_vectors(["a"])  # nothing built yet
        assert found == [] and got.shape == (0, 4)
        vectors = {c: np.full(4, i, dtype=np.float32) for i, c in enumerate("abcd")}
        self._add(engine, "build", vectors)
        assert engine.get_vectors([])[0] == []
        assert engine.get_vectors(["x", "y"])[0] == []
        self._check(engine, vectors, ["b", "a", "b", "x", "a", "d"])
        try:
            engine.get_vectors("abc")
        except TypeError:
            pass
        else:
            raise AssertionError("one string was taken as a list of ids")
        engine.close()
        print("[OK] edges")

    def test_items(self):
        """The item engine gives back the vector part only, as given."""
        engine = brinicle.ItemSearchEngine(str(self.dir / "items"), dim=32, vector_dim=8, alpha=0.5)
        vectors = self._vectors(40, 8, seed=6)
        engine.init("build")
        for i, v in enumerate(vectors):
            engine.ingest(f"p{i}", f"wooden chair {i}", category=f"room {i % 4}", vector=v)
        engine.finalize()
        found, got = engine.get_vectors(["p3", "nope", "p0", "p3"])
        assert found == ["p3", "p0"] and got.shape == (2, 8)
        np.testing.assert_array_equal(got, vectors[[3, 0]])
        engine.close()
        print("[OK] items")

    def run_all(self):
        try:
            for name in sorted(n for n in dir(self) if n.startswith("test_")):
                getattr(self, name)()
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)


if __name__ == "__main__":
    GetVectorsTests().run_all()
