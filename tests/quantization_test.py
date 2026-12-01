"""quantization='sq8' + compress_search, and manifest round-trips.

    PYTHONPATH=. python tests/quantization_test.py
"""

import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

import brinicle

DIM = 32


def data(n, seed=0):
    return np.random.default_rng(seed).standard_normal((n, DIM)).astype(np.float32)


def build(path, X, ids, **kw):
    e = brinicle.VectorEngine(path, DIM, **kw)
    e.init("build")
    for i, x in zip(ids, X):
        e.ingest(i, x)
    e.finalize()
    return e


def recall(e, X, Q, ids, k=10, **kw):
    hits = 0
    for q in Q:
        gt = np.argsort(((X - q) ** 2).sum(1))[:k]
        got = set(e.search(q, k=k, efs=64, **kw))
        hits += len(got & {ids[g] for g in gt})
    return hits / (len(Q) * k)


class QuantizationTests:
    def setup(self):
        self.tmp = tempfile.mkdtemp(prefix="brinicle_quant_")

    def teardown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_compressed_search_recall_and_exact_distances(self):
        X = data(4000)
        ids = [f"v{i}" for i in range(len(X))]
        e = build(os.path.join(self.tmp, "q"), X, ids, quantization="sq8", n_shards=2)
        assert e.quantization == "sq8"
        Q = data(100, seed=1)
        r_float = recall(e, X, Q, ids)
        r_comp = recall(e, X, Q, ids, compress_search=True)
        assert r_comp >= r_float - 0.02, (r_float, r_comp)
        # returned distances are exact float l2 (rerank), not approximations
        for q in Q[:20]:
            for eid, dist in e.search_with_distance(q, k=5, compress_search=True):
                exact = float(((X[int(eid[1:])] - q) ** 2).sum())
                assert abs(dist - exact) <= 1e-3 * max(1.0, exact), (dist, exact)
        assert len(e.search_batch(Q[:7], k=3, compress_search=True)) == 7
        e.close()

    def test_insert_delete_rebuild_keep_quantization(self):
        X = data(3000)
        ids = [f"v{i}" for i in range(len(X))]
        path = os.path.join(self.tmp, "q")
        e = build(path, X[:2500], ids[:2500], quantization="sq8")

        e.init("insert")
        for i in range(2500, 3000):
            e.ingest(ids[i], X[i])
        e.finalize()  # goes to the delta segment
        assert e.search(X[2900], k=1, compress_search=True) == ["v2900"]

        e.delete_items(["v10", "v2900"])
        assert "v10" not in e.search(X[10], k=5, compress_search=True)
        assert "v2900" not in e.search(X[2900], k=5, compress_search=True)

        e.rebuild_compact()
        assert e.search(X[11], k=1, compress_search=True) == ["v11"]
        e.close()

        # Reopen: the manifest decides, whatever the constructor says.
        e2 = brinicle.VectorEngine(path, quantization="")
        assert e2.quantization == "sq8"
        assert e2.search(X[12], k=1, compress_search=True) == ["v12"]
        e2.close()

    def test_errors(self):
        X = data(500)
        ids = [f"v{i}" for i in range(len(X))]
        plain = build(os.path.join(self.tmp, "plain"), X, ids)
        assert plain.quantization == ""
        try:
            plain.search(X[0], k=1, compress_search=True)
            raise AssertionError("compress_search on an index without codes must fail")
        except RuntimeError as err:
            assert "quantization" in str(err)
        assert plain.search(X[0], k=1) == ["v0"]
        plain.close()

        for kw in ({"quantization": "sq8", "dist_func": "cosine_distance"},
                   {"quantization": "pq99"}):
            try:
                build(os.path.join(self.tmp, "bad"), X, ids, **kw)
                raise AssertionError(f"{kw} must be rejected")
            except (ValueError, RuntimeError):
                pass
            shutil.rmtree(self.tmp, ignore_errors=True)
            os.makedirs(self.tmp)

    def test_manifest_keeps_lexical_config_after_delete(self):
        # Every manifest writer must keep the full config; delete,
        # rebuild_compact and optimize_graph used to drop the lexical keys.
        cfg = brinicle.LexicalConfig()
        cfg.search_title_weight = 0.31
        X = data(300)
        ids = [f"v{i}" for i in range(len(X))]
        path = os.path.join(self.tmp, "m")
        e = build(path, X, ids, lexical_config=cfg)
        e.delete_items(["v1"])
        e.rebuild_compact()
        e.close()
        text = open(path + ".manifest").read()
        assert "lexical.search_title_weight=0.310000002" in text, text


def main():
    suite = QuantizationTests()
    names = [n for n in dir(suite) if n.startswith("test_")]
    passed = 0
    for name in names:
        suite.setup()
        try:
            getattr(suite, name)()
            print(f"[OK] {name} PASSED")
            passed += 1
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
        finally:
            suite.teardown()
    print(f"Results: {passed}/{len(names)} tests passed")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
