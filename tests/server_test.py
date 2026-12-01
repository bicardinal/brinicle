"""End-to-end tests for brinicle-server against the in-process library.

Starts the server binary on a temporary data directory, so restarts and
in-process access to the same files can be tested too.

    BRINICLE_SERVER_BIN=build-server/brinicle-server python tests/server_test.py
"""

import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

import brinicle
from brinicle import BrinicleError
from brinicle import Client

BIN = os.environ.get("BRINICLE_SERVER_BIN", "build-server/brinicle-server")
DIM = 32
PARAMS = dict(M=16, ef_construction=100, ef_search=64, build_n_threads=1, seed=0)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, data_dir, *extra_args):
        self.data_dir = data_dir
        self.extra_args = list(extra_args)
        self.port = free_port()
        self.proc = None
        self.log_path = os.path.join(os.path.dirname(data_dir), "server.log")

    def start(self):
        self.log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            [BIN, "--host", "127.0.0.1", "--port", str(self.port), "--data-dir", self.data_dir]
            + self.extra_args,
            stdout=subprocess.DEVNULL,
            stderr=self.log,
        )
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                Client(self.url).health()
                return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("server did not start")

    def stop(self):
        if self.proc:
            self.proc.terminate()
            rc = self.proc.wait(timeout=60)
            self.proc = None
            self.log.close()
            return rc

    def kill(self):
        self.proc.kill()
        self.proc.wait()
        self.proc = None
        self.log.close()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def expect_error(status, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except BrinicleError as e:
        assert e.status == status, f"expected HTTP {status}, got {e.status}: {e.message}"
        return e
    raise AssertionError(f"expected HTTP {status}, call succeeded")


class ServerTests:
    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.X = self.rng.standard_normal((3000, DIM)).astype(np.float32)
        self.Q = self.rng.standard_normal((50, DIM)).astype(np.float32)
        self.ids = [f"doc-{i}" for i in range(len(self.X))]

    def setup(self):
        self.tmp = tempfile.mkdtemp(prefix="brinicle_server_test_")
        self.data = os.path.join(self.tmp, "data")
        os.makedirs(self.data)
        self.server = Server(self.data).start()
        self.c = Client(self.server.url)

    def teardown(self):
        self.c.close()
        self.server.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def inproc(self, name, n_shards=1):
        e = brinicle.VectorEngine(
            os.path.join(self.tmp, name), DIM, n_shards=n_shards, **PARAMS
        )
        e.init("build")
        for i, v in zip(self.ids, self.X):
            e.ingest(i, v)
        e.finalize()
        return e

    # ------------------------------------------------------------ tests

    def test_health_and_listing(self):
        h = self.c.health()
        assert h["status"] == "ok" and h["indexes"] == 0
        info = self.c.create_index("a", DIM, **PARAMS)
        assert info["dim"] == DIM and info["has_index"] is False
        assert [i["name"] for i in self.c.list_indexes()] == ["a"]
        expect_error(409, self.c.create_index, "a", DIM)
        expect_error(400, self.c.create_index, "bad.name", DIM)
        expect_error(400, self.c.create_index, "b", 0)
        expect_error(400, self.c.create_index, "b", DIM, dist_func="nope")
        expect_error(404, self.c.info, "missing")
        expect_error(404, self.c.search, "missing", self.Q[0])

    def test_matches_in_process(self):
        for n_shards in (1, 3):
            name = f"parity{n_shards}"
            self.c.create_index(name, DIM, n_shards=n_shards, **PARAMS)
            r = self.c.ingest(name, self.ids, self.X, mode="build")
            assert r["ingested"] == len(self.X)
            local = self.inproc(f"local{n_shards}", n_shards)
            for q in self.Q:
                remote = self.c.search_with_distance(name, q, k=10)
                mine = local.search_with_distance(q, k=10)
                assert [i for i, _ in remote] == [i for i, _ in mine]
                assert np.allclose([d for _, d in remote], [d for _, d in mine], rtol=1e-6)
            batch = self.c.search_batch(name, self.Q, k=10)
            assert batch == [self.c.search(name, q, k=10) for q in self.Q]
            assert batch == local.search_batch(self.Q, k=10)
            local.close()

    def test_insert_upsert_delete(self):
        self.c.create_index("w", DIM, **PARAMS)
        self.c.ingest("w", self.ids[:2000], self.X[:2000], mode="build")

        r = self.c.ingest("w", self.ids[2000:], self.X[2000:], mode="insert", optimize=False)
        assert r["state"] == "done" and r["ingested"] == 1000
        assert r["delta_size"] == 1000 and r["rebuilt"] is False
        assert self.c.search("w", self.X[2500], k=1) == ["doc-2500"]

        # upsert moves doc-5 onto a new vector
        target = self.X[1234] + 1e-3
        self.c.ingest("w", ["doc-5"], target, mode="upsert")
        assert set(self.c.search("w", target, k=2)) == {"doc-5", "doc-1234"}

        deleted, not_found = self.c.delete_items("w", ["doc-5", "doc-2500", "nope"])
        assert deleted == 2 and not_found == ["nope"]
        assert "doc-2500" not in self.c.search("w", self.X[2500], k=10)

        job = self.c.rebuild_compact("w")
        assert job["kind"] == "rebuild" and job["rebuilt"] is True
        assert job["delta_size"] == 0 and job["main_size"] == len(self.X) - 2
        assert self.c.search("w", self.X[42], k=1) == ["doc-42"]
        assert "rebuilt" in self.c.optimize_graph("w")

    def test_rejected_ingest_leaves_index_intact(self):
        self.c.create_index("r", DIM, **PARAMS)
        self.c.ingest("r", self.ids[:500], self.X[:500], mode="build")
        before = self.c.search("r", self.Q[0], k=10)

        # truncated body: one full row plus half of the next
        row = struct.pack("<H", 3) + b"new" + self.X[600].tobytes()
        body = row + row[: len(row) // 2]
        expect_error(400, self.c._request, "POST", "/indexes/r/ingest",
                     params={"mode": "insert"}, body=body,
                     content_type="application/octet-stream")
        # NaN in a vector
        bad = self.X[600:602].copy()
        bad[1, 3] = np.nan
        expect_error(400, self.c.ingest, "r", ["x1", "x2"], bad, mode="insert")
        # empty body, unknown mode
        expect_error(400, self.c._request, "POST", "/indexes/r/ingest",
                     params={"mode": "insert"}, body=b"",
                     content_type="application/octet-stream")
        expect_error(400, self.c.ingest, "r", ["x"], self.X[0], mode="merge")

        assert self.c.search("r", self.Q[0], k=10) == before
        assert self.c.info("r")["main_size"] == 500
        leftovers = [f for f in os.listdir(self.data) if ".ingest.tmp" in f]
        assert leftovers == [], leftovers
        # the index still takes writes
        self.c.ingest("r", ["late"], self.X[700], mode="insert")
        assert self.c.search("r", self.X[700], k=1) == ["late"]

    def test_bad_search_requests(self):
        self.c.create_index("s", DIM, **PARAMS)
        self.c.ingest("s", self.ids[:100], self.X[:100], mode="build")
        expect_error(400, self.c.search, "s", np.zeros(DIM + 1, np.float32))
        expect_error(400, self.c.search, "s", self.Q[0], k=0)
        expect_error(400, self.c._request, "POST", "/indexes/s/search",
                     params={"k": "ten"}, body=self.Q[0].tobytes())
        expect_error(400, self.c._request, "POST", "/indexes/s/search",
                     body=self.Q[:2].tobytes())

    def test_quantization_compress_search(self):
        info = self.c.create_index("qz", DIM, n_shards=2, quantization="sq8", **PARAMS)
        assert info["quantization"] == "sq8"
        self.c.ingest("qz", self.ids, self.X, mode="build")
        # same results as the in-process engine with the same option
        e = brinicle.VectorEngine(os.path.join(self.tmp, "qlocal"), DIM, n_shards=2,
                                  quantization="sq8", **PARAMS)
        e.init("build")
        for i, v in zip(self.ids, self.X):
            e.ingest(i, v)
        e.finalize()
        for q in self.Q:
            remote = self.c.search_with_distance("qz", q, k=10, compress_search=True)
            mine = e.search_with_distance(q, k=10, compress_search=True)
            assert [i for i, _ in remote] == [i for i, _ in mine]
        assert (self.c.search_batch("qz", self.Q, k=5, compress_search=True)
                == e.search_batch(self.Q, k=5, compress_search=True))
        e.close()
        # errors are 400s
        self.c.create_index("plain", DIM, **PARAMS)
        self.c.ingest("plain", self.ids[:50], self.X[:50], mode="build")
        assert self.c.info("plain")["quantization"] is None
        expect_error(400, self.c.search, "plain", self.Q[0], compress_search=True)
        expect_error(400, self.c.create_index, "qbad", DIM, quantization="pq99")
        expect_error(400, self.c.create_index, "qbad", DIM, quantization="sq8",
                     dist_func="cosine_distance")

    def test_restart_and_in_process_access(self):
        self.c.create_index("p", DIM, n_shards=2, **PARAMS)
        self.c.ingest("p", self.ids, self.X, mode="build")
        expected = [self.c.search("p", q, k=10) for q in self.Q]

        assert self.server.stop() == 0  # clean shutdown on SIGTERM
        self.server.start()
        self.c.close()
        assert [i["name"] for i in self.c.list_indexes()] == ["p"]
        assert [self.c.search("p", q, k=10) for q in self.Q] == expected

        # the server's files open in-process, and in-process writes show up
        # in the server without a restart
        local = brinicle.VectorEngine(os.path.join(self.data, "p"))
        assert [local.search(q, k=10, efs=64) for q in self.Q] == expected
        local.delete_items(["doc-0"])
        local.close()
        assert "doc-0" not in self.c.search("p", self.X[0], k=10)

    def test_searches_during_ingest(self):
        self.c.create_index("c", DIM, **PARAMS)
        self.c.ingest("c", self.ids[:1500], self.X[:1500], mode="build")
        errors, stop = [], threading.Event()

        def searcher():
            with Client(self.server.url) as c:
                while not stop.is_set():
                    try:
                        r = c.search("c", self.Q[0], k=5)
                        assert len(r) == 5
                    except Exception as e:  # noqa: BLE001
                        errors.append(repr(e))
                        return

        threads = [threading.Thread(target=searcher) for _ in range(4)]
        for t in threads:
            t.start()
        for lo in range(1500, 3000, 300):
            self.c.ingest("c", self.ids[lo:lo + 300], self.X[lo:lo + 300], mode="insert")
        stop.set()
        for t in threads:
            t.join()
        assert errors == [], errors[:3]
        assert self.c.search("c", self.X[2999], k=1) == ["doc-2999"]

    def test_optimize_keeps_delta_bounded(self):
        self.c.create_index("o", DIM, delta_ratio=0.1, **PARAMS)
        self.c.ingest("o", self.ids[:2000], self.X[:2000], mode="build")
        merged = False
        for lo in range(2000, 3000, 100):  # default optimize=True
            j = self.c.ingest("o", self.ids[lo:lo + 100], self.X[lo:lo + 100], mode="insert")
            assert j["delta_size"] <= 0.1 * j["main_size"], j
            merged |= j["rebuilt"] or j["delta_size"] == 0
        assert merged, "the delta never merged into main"
        assert self.c.search("o", self.X[2950], k=1) == ["doc-2950"]

        # deletes past delta_ratio are compacted by the next ingest
        self.c.delete_items("o", self.ids[:400])
        j = self.c.ingest("o", ["extra"], self.X[0] + 1e-3, mode="insert")
        assert j["rebuilt"] is True, j
        info = self.c.info("o")
        assert info["main_size"] + info["delta_size"] == 3000 - 400 + 1

    def test_builds_run_as_jobs(self):
        X = self.rng.standard_normal((30000, DIM)).astype(np.float32)
        ids = [f"big-{i}" for i in range(len(X))]
        self.c.create_index("j", DIM, ef_construction=200, build_n_threads=1, seed=0)
        job = self.c.ingest("j", ids, X, mode="build", wait=False)
        assert job["state"] == "running" and job["ingested"] == len(X), job
        info = self.c.info("j")
        assert info["busy"] is True and info["running_job"] == job["id"]

        # another write while the build runs: 423 at the HTTP level...
        e = expect_error(423, self.c._json, "POST", "/indexes/j/delete", {"ids": ["big-1"]})
        assert job["id"] in e.message
        # ...while searches keep working during the build
        t = time.time()
        self.c.search("j", self.Q[0], k=5)
        assert self.c.info("j")["busy"], "build finished too early for this test"
        assert time.time() - t < 1.0, f"search blocked {time.time() - t:.1f}s behind the build"
        # ...and the client's own call waits for the build, then runs
        deleted, _ = self.c.delete_items("j", ["big-1"])
        assert deleted == 1

        done = self.c.job(job["id"])
        assert done["state"] == "done" and done["main_size"] == len(X)
        assert self.c.wait_job(job)["state"] == "done"
        expect_error(404, self.c.job, "nope-1")

        small = self.c.ingest("j", ["big-2"], X[2], mode="upsert", wait=False)
        assert self.c.wait_job(small)["state"] == "done"

    def test_killed_build_is_cleaned_up(self):
        X = self.rng.standard_normal((30000, DIM)).astype(np.float32)
        self.c.create_index("k", DIM, ef_construction=200, build_n_threads=1, seed=0)
        self.c.ingest("k", self.ids[:500], self.X[:500], mode="build")
        job = self.c.ingest("k", [f"n{i}" for i in range(len(X))], X, mode="insert",
                            optimize=False, wait=False)
        time.sleep(0.5)
        temps = [f for f in os.listdir(self.data) if ".tmp" in f or ".new" in f]
        assert temps, "expected build temp files while the build runs"
        self.server.kill()  # SIGKILL mid-build

        self.server.start()
        self.c.close()
        try:
            self.c.wait_job(job)
            raise AssertionError("a job from before the restart should be gone")
        except BrinicleError as e:
            assert e.status == 404 and "restarted" in e.message
        # the startup cleanup job runs, then the index is idle and intact
        self.c._wait_idle("k", 30)
        left = [f for f in os.listdir(self.data) if ".tmp" in f or ".new" in f]
        assert left == [], left
        assert self.c.info("k")["main_size"] == 500
        assert self.c.search("k", self.X[7], k=1) == ["doc-7"]

    def test_body_limit(self):
        self.server.stop()
        self.server = Server(self.data, "--max-body-mb", "1").start()
        self.c = Client(self.server.url)
        self.c.create_index("b", DIM, **PARAMS)
        X = self.rng.standard_normal((20000, DIM)).astype(np.float32)  # ~2.6 MB of rows
        self.c.ingest("b", [f"b{i}" for i in range(len(X))], X, mode="build")  # ingest: no cap
        big = np.zeros((10000, DIM), np.float32)  # 1.28 MB > 1 MB
        expect_error(413, self.c.search_batch, "b", big)
        expect_error(413, self.c.delete_items, "b", [f"{'x' * 200}{i}" for i in range(6000)])
        assert len(self.c.search_batch("b", big[:100])) == 100
        # a chunked body is refused outside /ingest
        expect_error(411, self.c._request, "POST", "/indexes/b/search",
                     body=iter([self.Q[0].tobytes()]), streaming=True)

    def test_drop_index(self):
        self.c.create_index("d", DIM, **PARAMS)
        self.c.ingest("d", self.ids[:100], self.X[:100], mode="build")
        self.c.drop_index("d")
        assert self.c.list_indexes() == []
        assert [f for f in os.listdir(self.data) if f.startswith("d.")] == []
        self.c.create_index("d", DIM, **PARAMS)  # name is free again


def main():
    if not os.path.exists(BIN):
        print(f"server binary not found: {BIN} (set BRINICLE_SERVER_BIN)")
        return 1
    suite = ServerTests()
    names = [n for n in dir(suite) if n.startswith("test_")]
    if len(sys.argv) > 1:
        names = [n for n in names if any(a in n for a in sys.argv[1:])]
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
